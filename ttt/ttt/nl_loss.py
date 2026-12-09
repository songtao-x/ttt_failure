"""Negative-language-modeling loss.

L_NL = -sum_i w_i sum_t m_{i,t} log(1 - p_theta(y_{i,t} | x, y_{i,<t}))

We minimize this nonnegative objective to push p down on masked tokens.

Numerical care:
    log(1 - p) is unstable when p is close to 1 (the usual "confident-wrong"
    token case).  We use log1p(-softmax(logits)[y]) after subtracting the max
    logit for softmax stability, and clip p to [eps, 1-eps] defensively.

Memory care:
    log_softmax over (B, T, V) is the dominant peak (~2.5 GB at T=8192,
    V=152K, bf16; +matching gradient ~5 GB transient). We chunk T and wrap
    each chunk in torch.utils.checkpoint so per-chunk activations are
    recomputed in backward instead of retained — peak drops to
    chunk_size × V × 2 bytes (~300 MB at chunk=1024).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _checkpoint


def nl_loss(
    logits: torch.Tensor,       # (B, T, V)
    labels: torch.Tensor,       # (B, T)  -- the same y tokens
    mask: torch.Tensor,         # (B, T)  -- 1.0 on post-t* positions else 0
    weights: torch.Tensor,      # (B,)    -- per-rollout w_i
    prob_clip: float = 1e-6,
    chunk_size: int = 1024,
) -> tuple[torch.Tensor, dict]:
    """Return (L_NL, info_dict), with L_NL minimized.

    Shifting convention: the model predicts token t from positions <t, so we
    align logits[:, :-1] with labels[:, 1:]. Callers should pass logits, labels,
    and mask already shifted OR aligned — we assume caller has aligned them so
    that logits[b,t] predicts labels[b,t].

    chunk_size: number of T positions processed per checkpointed chunk.
    Lower → less peak memory, slightly more compute on backward recompute.
    """
    B, T, V = logits.shape

    ul_sum = torch.zeros(B, dtype=torch.float32, device=logits.device)
    p_y_sum = torch.zeros(B, dtype=torch.float32, device=logits.device)

    def _chunk_step(logits_chunk, labels_chunk, mask_chunk):
        # log_softmax for p_y and log(1-p_y); peak is one chunk-worth.
        log_probs = F.log_softmax(logits_chunk, dim=-1)
        log_p_y = log_probs.gather(-1, labels_chunk.unsqueeze(-1)).squeeze(-1).float()
        p_y = log_p_y.exp().clamp(min=prob_clip, max=1.0 - prob_clip)
        log_1m_p = torch.log1p(-p_y)
        ul_per_pos = -log_1m_p * mask_chunk            # >= 0
        return ul_per_pos.sum(dim=1).float(), (p_y * mask_chunk).sum(dim=1).float()

    for start in range(0, T, chunk_size):
        end = min(start + chunk_size, T)
        ul_chunk, p_chunk = _checkpoint(
            _chunk_step,
            logits[:, start:end, :],
            labels[:, start:end],
            mask[:, start:end],
            use_reentrant=False,
        )
        ul_sum = ul_sum + ul_chunk
        p_y_sum = p_y_sum + p_chunk

    num_masked = mask.sum(dim=1).clamp(min=1.0)            # (B,)
    per_rollout_mean = ul_sum / num_masked                 # (B,)
    loss = (weights * per_rollout_mean).sum() / weights.sum().clamp(min=1e-8)

    info = {
        "p_y_mean_masked": float((p_y_sum.sum() / mask.sum().clamp(min=1.0)).item()),
        "ul_mean_masked": float(loss.item()),
        "num_masked_tokens": int(mask.sum().item()),
    }
    return loss, info


def nl_smo_loss(
    logits: torch.Tensor,       # (B, T, V)
    labels: torch.Tensor,       # (B, T)
    mask: torch.Tensor,         # (B, T)
    weights: torch.Tensor,      # (B,)
    alpha: float = 0.5,
    prob_clip: float = 1e-6,
    chunk_size: int = 1024,
) -> tuple[torch.Tensor, dict]:
    """Power unlikelihood loss: L_ULsmooth = -log(1 - p_y^alpha), alpha > 0.

    Same shape/contract as `nl_loss`. Away from clipping, the selected-logit
    gradient is alpha*p_y**alpha*(1-p_y)/(1-p_y**alpha). For alpha < 1 it
    increases the relative emphasis on lower-probability sampled tokens;
    alpha > 1 decreases it. For every alpha > 0 this gradient approaches 1
    as p_y approaches 1, so SMO does not eliminate confident-token penalties.
    With alpha=1 this reduces exactly to nl_loss.

    Numerical care: compute p_y^alpha as exp(alpha * log p_y) so we never
    materialize p_y near 1.0 before the power; clip into [eps, 1-eps]
    afterwards to keep log1p(-x) finite.
    """
    B, T, V = logits.shape
    assert alpha > 0.0, f"nl_smo_loss expects alpha > 0, got {alpha}"

    ul_sum = torch.zeros(B, dtype=torch.float32, device=logits.device)
    p_y_sum = torch.zeros(B, dtype=torch.float32, device=logits.device)
    p_y_alpha_sum = torch.zeros(B, dtype=torch.float32, device=logits.device)

    def _chunk_step(logits_chunk, labels_chunk, mask_chunk):
        log_probs = F.log_softmax(logits_chunk, dim=-1)
        log_p_y = log_probs.gather(-1, labels_chunk.unsqueeze(-1)).squeeze(-1).float()
        p_y = log_p_y.exp().clamp(min=prob_clip, max=1.0 - prob_clip)
        p_y_alpha = (alpha * log_p_y).exp().clamp(min=prob_clip, max=1.0 - prob_clip)
        log_1m_p_alpha = torch.log1p(-p_y_alpha)
        ul_per_pos = -log_1m_p_alpha * mask_chunk
        return (
            ul_per_pos.sum(dim=1).float(),
            (p_y * mask_chunk).sum(dim=1).float(),
            (p_y_alpha * mask_chunk).sum(dim=1).float(),
        )

    for start in range(0, T, chunk_size):
        end = min(start + chunk_size, T)
        ul_chunk, p_chunk, p_alpha_chunk = _checkpoint(
            _chunk_step,
            logits[:, start:end, :],
            labels[:, start:end],
            mask[:, start:end],
            use_reentrant=False,
        )
        ul_sum = ul_sum + ul_chunk
        p_y_sum = p_y_sum + p_chunk
        p_y_alpha_sum = p_y_alpha_sum + p_alpha_chunk

    num_masked = mask.sum(dim=1).clamp(min=1.0)
    per_rollout_mean = ul_sum / num_masked
    loss = (weights * per_rollout_mean).sum() / weights.sum().clamp(min=1e-8)

    info = {
        "alpha": float(alpha),
        "p_y_mean_masked": float((p_y_sum.sum() / mask.sum().clamp(min=1.0)).item()),
        "p_y_alpha_mean_masked": float(
            (p_y_alpha_sum.sum() / mask.sum().clamp(min=1.0)).item()
        ),
        "ul_mean_masked": float(loss.item()),
        "num_masked_tokens": int(mask.sum().item()),
    }
    return loss, info


def nl_flatten_loss(
    logits: torch.Tensor,       # (B, T, V)
    labels: torch.Tensor,       # (B, T)
    mask: torch.Tensor,         # (B, T)
    weights: torch.Tensor,      # (B,)
    alpha: float = 0.3,
    beta: float = 0.3,
    nl_alpha: float = 0.5,
    prob_clip: float = 1e-6,
    chunk_size: int = 1024,
    detach_target: bool = False,
) -> tuple[torch.Tensor, dict]:
    """Smoothed-NL plus a soft cross-entropy term that pulls pi toward a
    flattened target q.

    `detach_target` selects which of two materially different objectives this
    is; it is NOT a numerical detail.

    detach_target=False (default, and what every run before 2026-08-17 used):
        q is differentiated. The escort branch then contributes a term
            -(1-alpha)^2 * q(j) * (log p(j) - E_q[log p])
        to the logit gradient, which RAISES logits whose log-prob is above the
        escort average. Net effect on a peaked p is sharpening for alpha below
        ~0.4 and flattening above it, i.e. the update moves p AWAY from its own
        target q at small alpha. Kept as the default so existing run
        directories keep their meaning.

    detach_target=True:
        q is a fixed per-step teacher, so the logit gradient is exactly the
        transport beta * (p(j) - q(j)): monotone flattening toward q at every
        alpha, and identically zero at alpha=0 (where q == p). This is the
        objective the flatten/adaptive-alpha designs assume, and it is what
        makes "alpha = flattening strength" true.

    Per masked position t (full vocab V as the support set):

        L_t = -log(1 - p_y^{nl_alpha})
              + beta * ( -sum_v q_t(v) * log p_t(v) )

        q_t(v) = (1 - alpha) * softmax((1 - alpha) * log p_t)_v
                 + alpha / |V|

    Equivalent to the reference `L_simple` formula with:
        - the per-token w_{i,t} weight dropped (uniform over masked tokens),
        - the picture's 0.7 replaced by (1 - alpha) (default alpha = 0.3),
        - the picture's beta replaced by the requested 0.3,
        - sqrt(pi) kept via nl_alpha = 0.5 (same as `nl_smo_loss`).

    Numerical care: the tempered q is computed as softmax((1-alpha) * log p),
    which equals p^{1-alpha} / Z without ever materialising p^{1-alpha}
    near 1.0; the uniform branch is rolled into the closed-form CE
        CE = -(1-alpha) * sum_v q_temp(v) * log p(v)
             - (alpha / |V|) * sum_v log p(v)
    so we avoid storing q explicitly.

    Memory: an extra (B, t, V) softmax is materialised inside the
    checkpointed chunk; peak is ~2x nl_loss/nl_smo_loss but still bounded
    by chunk_size.
    """
    B, T, V = logits.shape
    if detach_target:
        # alpha=0 is well defined here: q == p, so the CE gradient (p - q) is
        # identically zero and the loss reduces exactly to SMO. This is the
        # "flattening off" control point.
        assert 0.0 <= alpha < 1.0, (
            f"nl_flatten_loss expects 0 <= alpha < 1 when detach_target, got {alpha}"
        )
    else:
        # Without detaching, alpha=0 makes the CE term a differentiated H(p),
        # i.e. entropy MINIMIZATION, not a no-op. Forbid it.
        assert 0.0 < alpha < 1.0, f"nl_flatten_loss expects 0 < alpha < 1, got {alpha}"
    assert 0.0 < nl_alpha <= 1.0, f"nl_flatten_loss expects 0 < nl_alpha <= 1, got {nl_alpha}"

    nl_sum = torch.zeros(B, dtype=torch.float32, device=logits.device)
    ce_sum = torch.zeros(B, dtype=torch.float32, device=logits.device)
    p_y_sum = torch.zeros(B, dtype=torch.float32, device=logits.device)

    one_minus_a = 1.0 - alpha
    inv_V = 1.0 / float(V)

    def _chunk_step(logits_chunk, labels_chunk, mask_chunk):
        log_p = F.log_softmax(logits_chunk, dim=-1)

        # Smoothed-NL on the sampled token (sqrt(pi) when nl_alpha = 0.5).
        log_p_y = log_p.gather(-1, labels_chunk.unsqueeze(-1)).squeeze(-1).float()
        p_y = log_p_y.exp().clamp(min=prob_clip, max=1.0 - prob_clip)
        p_y_pow = (nl_alpha * log_p_y).exp().clamp(min=prob_clip, max=1.0 - prob_clip)
        nl_per_pos = -torch.log1p(-p_y_pow) * mask_chunk

        # Soft CE against q = (1-alpha) * softmax((1-alpha) log p) + alpha/|V|.
        # The uniform branch carries no target gradient either way, so only the
        # escort branch is affected by detach_target.
        q_temp = F.softmax(one_minus_a * log_p, dim=-1)
        if detach_target:
            q_temp = q_temp.detach()
        ce_temp = -(q_temp * log_p).sum(dim=-1).float()      # H(q_temp, p)
        ce_unif = -log_p.sum(dim=-1).float() * inv_V         # uniform CE
        ce_per_pos = (one_minus_a * ce_temp + alpha * ce_unif) * mask_chunk

        return (
            nl_per_pos.sum(dim=1).float(),
            ce_per_pos.sum(dim=1).float(),
            (p_y * mask_chunk).sum(dim=1).float(),
        )

    for start in range(0, T, chunk_size):
        end = min(start + chunk_size, T)
        nl_chunk, ce_chunk, p_chunk = _checkpoint(
            _chunk_step,
            logits[:, start:end, :],
            labels[:, start:end],
            mask[:, start:end],
            use_reentrant=False,
        )
        nl_sum = nl_sum + nl_chunk
        ce_sum = ce_sum + ce_chunk
        p_y_sum = p_y_sum + p_chunk

    num_masked = mask.sum(dim=1).clamp(min=1.0)
    nl_per_rollout = nl_sum / num_masked
    ce_per_rollout = ce_sum / num_masked
    combined_per_rollout = nl_per_rollout + beta * ce_per_rollout

    w_norm = weights.sum().clamp(min=1e-8)
    loss = (weights * combined_per_rollout).sum() / w_norm
    nl_mean = (weights * nl_per_rollout).sum() / w_norm
    ce_mean = (weights * ce_per_rollout).sum() / w_norm

    info = {
        "alpha": float(alpha),
        "beta": float(beta),
        "nl_alpha": float(nl_alpha),
        "detach_target": bool(detach_target),
        "p_y_mean_masked": float((p_y_sum.sum() / mask.sum().clamp(min=1.0)).item()),
        "nl_mean": float(nl_mean.item()),
        "ce_mean": float(ce_mean.item()),
        "loss_mean": float(loss.item()),
        "num_masked_tokens": int(mask.sum().item()),
    }
    return loss, info


def same_context_entropy_delta(
    policy_logits: torch.Tensor,
    reference_logits: torch.Tensor,
    mask: torch.Tensor,
    *,
    chunk_size: int = 1024,
) -> torch.Tensor:
    """Return mean ``H(policy) - H(base)`` per rollout on shared contexts.

    The statistic is diagnostic/controller input only: all work is detached,
    sequence positions are chunked to bound full-vocabulary peak memory, and
    per-rollout reductions are accumulated in float32.
    """
    if policy_logits.ndim != 3:
        raise ValueError("policy logits must have shape (B, T, V)")
    if policy_logits.shape != reference_logits.shape:
        raise ValueError("policy and reference logits must have identical shapes")
    if mask.shape != policy_logits.shape[:2]:
        raise ValueError("mask must have shape (B, T)")
    if policy_logits.device != reference_logits.device or mask.device != policy_logits.device:
        raise ValueError("policy logits, reference logits, and mask must share a device")
    if not policy_logits.is_floating_point() or not reference_logits.is_floating_point():
        raise ValueError("policy and reference logits must be floating-point tensors")
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer")

    batch_size, sequence_length, _ = policy_logits.shape
    entropy_delta_sum = torch.zeros(
        batch_size, dtype=torch.float32, device=policy_logits.device,
    )
    mask_float = mask.detach().float()

    with torch.no_grad():
        for start in range(0, sequence_length, chunk_size):
            end = min(start + chunk_size, sequence_length)
            policy_chunk = policy_logits[:, start:end, :].detach()
            reference_chunk = reference_logits[:, start:end, :].detach()
            mask_chunk = mask_float[:, start:end]

            policy_log_probs = F.log_softmax(policy_chunk, dim=-1)
            reference_log_probs = F.log_softmax(reference_chunk, dim=-1)
            policy_entropy = -(
                policy_log_probs.exp() * policy_log_probs
            ).sum(dim=-1).float()
            reference_entropy = -(
                reference_log_probs.exp() * reference_log_probs
            ).sum(dim=-1).float()
            entropy_delta_sum.add_(
                ((policy_entropy - reference_entropy) * mask_chunk).sum(dim=1)
            )

        masked_tokens = mask_float.sum(dim=1).clamp(min=1.0)
        return entropy_delta_sum / masked_tokens


def adaptive_redistribution_loss(
    logits: torch.Tensor,            # (B, T, V), policy, requires grad
    reference_logits: torch.Tensor,  # (B, T, V), base policy, detached
    labels: torch.Tensor,            # (B, T), rejected sampled tokens
    mask: torch.Tensor,              # (B, T), positions to update
    weights: torch.Tensor,           # (B,), rollout weights
    *,
    variant: str,
    tau: float,
    delta: float = 0.1,
    pool_mass: float = 0.95,
    pool_min_tokens: int = 16,
    pool_max_tokens: int = 64,
    chunk_size: int = 1024,
) -> tuple[torch.Tensor, dict]:
    """Redistribute rejected-token gradient over plausible alternatives.

    At every masked position, the candidate pool is the deduplicated union of
    adaptive top-probability prefixes from the current and reference policies.
    Each prefix contains at least ``pool_min_tokens`` and at most
    ``pool_max_tokens`` while trying to cover ``pool_mass`` probability.

    The detached destination is an escort distribution over that pool,
    ``r_tau(v) proportional to p(v) ** (1 / tau)``. The gradient-equivalent
    surrogate at one position is

        m * (log p(y) - E_{v~r_tau}[log p(v)]).

    ``adaptive_flatten`` uses ``m = delta * p(y)`` and therefore corresponds
    to a valid mass-transfer target. ``adaptive_nsr`` uses ``m = 1 - p(y)``,
    preserving the rejected-token logit-gradient magnitude of NSR while
    redirecting its compensating gradient to the candidate pool.

    Pool membership, destination weights, and transfer magnitude are all
    stop-gradient quantities. Gradients flow only through the two log-policy
    terms in the surrogate.
    """
    if variant not in ("adaptive_flatten", "adaptive_nsr"):
        raise ValueError(f"unknown adaptive redistribution variant: {variant!r}")
    if not tau >= 1.0:
        raise ValueError(f"tau must be >= 1, got {tau}")
    if not 0.0 <= delta <= 1.0:
        raise ValueError(f"delta must be in [0, 1], got {delta}")
    if not 0.0 < pool_mass <= 1.0:
        raise ValueError(f"pool_mass must be in (0, 1], got {pool_mass}")
    if pool_min_tokens < 1:
        raise ValueError("pool_min_tokens must be >= 1")
    if pool_max_tokens < 2:
        raise ValueError("pool_max_tokens must be >= 2 for rejected-token fallback")
    if pool_min_tokens > pool_max_tokens:
        raise ValueError("pool_min_tokens must be <= pool_max_tokens")
    if logits.shape != reference_logits.shape:
        raise ValueError("policy and reference logits must have identical shapes")

    B, T, V = logits.shape
    if V < 2:
        raise ValueError("adaptive redistribution requires a vocabulary of size >= 2")
    top_k = min(int(pool_max_tokens), V)
    min_k = min(int(pool_min_tokens), top_k)

    surrogate_sum = torch.zeros(B, dtype=torch.float32, device=logits.device)
    p_y_sum = torch.zeros(B, dtype=torch.float32, device=logits.device)
    mass_sum = torch.zeros(B, dtype=torch.float32, device=logits.device)
    pool_size_sum = torch.zeros(B, dtype=torch.float32, device=logits.device)
    destination_entropy_sum = torch.zeros(B, dtype=torch.float32, device=logits.device)

    def _chunk_step(logits_chunk, ref_chunk, labels_chunk, mask_chunk):
        with torch.no_grad():
            policy_logits = logits_chunk.detach()
            reference_logits_chunk = ref_chunk.detach()
            policy_log_normalizer = torch.logsumexp(
                policy_logits, dim=-1, keepdim=True,
            )
            reference_log_normalizer = torch.logsumexp(
                reference_logits_chunk, dim=-1, keepdim=True,
            )
            p_top_logits, p_idx = torch.topk(
                policy_logits, k=top_k, dim=-1, sorted=True,
            )
            ref_top_logits, ref_idx = torch.topk(
                reference_logits_chunk, k=top_k, dim=-1, sorted=True,
            )
            p_top = (p_top_logits - policy_log_normalizer).exp()
            ref_top = (ref_top_logits - reference_log_normalizer).exp()

            ranks = torch.arange(top_k, device=logits.device)
            rank_shape = [1] * (p_top.ndim - 1) + [top_k]
            ranks = ranks.view(*rank_shape)

            def _adaptive_prefix(top_probs):
                prefix_before = top_probs.cumsum(dim=-1) - top_probs
                return (prefix_before < pool_mass) | (ranks < min_k)

            p_valid = _adaptive_prefix(p_top)
            ref_valid = _adaptive_prefix(ref_top)
            combined_idx = torch.cat((p_idx, ref_idx), dim=-1)
            combined_valid = torch.cat((p_valid, ref_valid), dim=-1)

            # Sorting makes the at-most-two copies of each token adjacent.
            # Keep the first copy and OR its validity with the second copy.
            sorted_idx, order = combined_idx.sort(dim=-1)
            sorted_valid = combined_valid.gather(-1, order)
            same_as_next = sorted_idx[..., :-1] == sorted_idx[..., 1:]
            merged_valid = sorted_valid.clone()
            merged_valid[..., :-1] = (
                merged_valid[..., :-1]
                | (same_as_next & sorted_valid[..., 1:])
            )
            duplicate = torch.zeros_like(merged_valid)
            duplicate[..., 1:] = sorted_idx[..., 1:] == sorted_idx[..., :-1]
            candidate_valid = merged_valid & ~duplicate
            candidate_valid &= sorted_idx != labels_chunk.unsqueeze(-1)

            # A highly peaked top-1 prefix can contain only y. Fall back to
            # the best current-policy token other than y. top_k >= 2 here.
            has_candidate = candidate_valid.any(dim=-1)
            fallback = torch.where(
                p_idx[..., 0] != labels_chunk,
                p_idx[..., 0],
                p_idx[..., 1],
            )
            sorted_idx = sorted_idx.clone()
            candidate_valid = candidate_valid.clone()
            sorted_idx[..., 0] = torch.where(
                has_candidate, sorted_idx[..., 0], fallback,
            )
            candidate_valid[..., 0] |= ~has_candidate

            candidate_policy_logits = policy_logits.gather(-1, sorted_idx)
            destination_logits = (
                candidate_policy_logits / float(tau)
            ).masked_fill(
                ~candidate_valid, float("-inf"),
            )
            destination = F.softmax(destination_logits, dim=-1)
            destination_entropy = -(
                destination
                * destination.clamp_min(torch.finfo(destination.dtype).tiny).log()
            ).sum(dim=-1)

            label_policy_logits = policy_logits.gather(
                -1, labels_chunk.unsqueeze(-1),
            ).squeeze(-1)
            p_y = (
                label_policy_logits - policy_log_normalizer.squeeze(-1)
            ).exp()
            if variant == "adaptive_flatten":
                transfer_mass = float(delta) * p_y
            else:
                transfer_mass = 1.0 - p_y

        label_logits_live = logits_chunk.gather(
            -1, labels_chunk.unsqueeze(-1),
        ).squeeze(-1)
        candidate_logits_live = logits_chunk.gather(-1, sorted_idx)
        destination_logit = (destination * candidate_logits_live).sum(dim=-1)
        surrogate = transfer_mass * (label_logits_live - destination_logit)

        return (
            (surrogate * mask_chunk).sum(dim=1).float(),
            (p_y * mask_chunk).sum(dim=1).float(),
            (transfer_mass * mask_chunk).sum(dim=1).float(),
            (candidate_valid.sum(dim=-1).float() * mask_chunk).sum(dim=1),
            (destination_entropy.float() * mask_chunk).sum(dim=1),
        )

    for start in range(0, T, chunk_size):
        end = min(start + chunk_size, T)
        chunk_values = _checkpoint(
            _chunk_step,
            logits[:, start:end, :],
            reference_logits[:, start:end, :],
            labels[:, start:end],
            mask[:, start:end],
            use_reentrant=False,
        )
        surrogate_sum = surrogate_sum + chunk_values[0]
        p_y_sum = p_y_sum + chunk_values[1]
        mass_sum = mass_sum + chunk_values[2]
        pool_size_sum = pool_size_sum + chunk_values[3]
        destination_entropy_sum = destination_entropy_sum + chunk_values[4]

    num_masked = mask.sum(dim=1).clamp(min=1.0)
    per_rollout = surrogate_sum / num_masked
    w_norm = weights.sum().clamp(min=1e-8)
    loss = (weights * per_rollout).sum() / w_norm
    masked_total = mask.sum().clamp(min=1.0)
    info = {
        "variant": variant,
        "tau": float(tau),
        "delta": float(delta),
        "p_y_mean_masked": float((p_y_sum.sum() / masked_total).item()),
        "mass_mean_masked": float((mass_sum.sum() / masked_total).item()),
        "pool_size_mean": float((pool_size_sum.sum() / masked_total).item()),
        "destination_entropy_mean": float(
            (destination_entropy_sum.sum() / masked_total).item()
        ),
        "surrogate_mean": float(loss.item()),
        "num_masked_tokens": int(mask.sum().item()),
    }
    return loss, info


def nsr_loss(
    logits: torch.Tensor,       # (B, T, V)
    labels: torch.Tensor,       # (B, T)
    mask: torch.Tensor,         # (B, T)
    weights: torch.Tensor,      # (B,)
    chunk_size: int = 1024,
) -> tuple[torch.Tensor, dict]:
    """Negative-sample REINFORCE loss with per-token reward r = -1.

    Standard REINFORCE objective for maximization:
        J = E[R * sum_t log pi(a_t | s_t)]
    written as a loss to minimize: L = -R * sum_t log pi(a_t).
    With R = -1 on every masked position (i.e. every generated token of a
    failed rollout):
        L = + sum_t m_t * log pi_theta(y_t | x, y_{<t})
    Minimizing this drives down log pi on the failed sequence — same
    direction as unlikelihood/NL but with a CONSTANT gradient in log-space
    (d L / d log p_y = 1), so it does NOT explode near p_y -> 1 or vanish
    near p_y -> 0 the way -log(1 - p_y) does. This is also why nsr_loss
    has no lower bound and MUST be paired with a KL anchor against the
    base policy to bound the divergence.

    Per-rollout normalization: mean over masked tokens, then weighted mean
    across rollouts (same convention as nl_loss). Reported loss is negative
    when policy unconfidence is high (good direction = more negative).
    """
    B, T, V = logits.shape

    log_p_sum = torch.zeros(B, dtype=torch.float32, device=logits.device)
    p_y_sum = torch.zeros(B, dtype=torch.float32, device=logits.device)

    def _chunk_step(logits_chunk, labels_chunk, mask_chunk):
        log_probs = F.log_softmax(logits_chunk, dim=-1)
        log_p_y = log_probs.gather(-1, labels_chunk.unsqueeze(-1)).squeeze(-1).float()
        return (
            (log_p_y * mask_chunk).sum(dim=1).float(),
            (log_p_y.exp() * mask_chunk).sum(dim=1).float(),
        )

    for start in range(0, T, chunk_size):
        end = min(start + chunk_size, T)
        log_p_chunk, p_chunk = _checkpoint(
            _chunk_step,
            logits[:, start:end, :],
            labels[:, start:end],
            mask[:, start:end],
            use_reentrant=False,
        )
        log_p_sum = log_p_sum + log_p_chunk
        p_y_sum = p_y_sum + p_chunk

    num_masked = mask.sum(dim=1).clamp(min=1.0)
    per_rollout_mean = log_p_sum / num_masked
    loss = (weights * per_rollout_mean).sum() / weights.sum().clamp(min=1e-8)

    info = {
        "log_p_y_mean_masked": float(loss.item()),
        "p_y_mean_masked": float(
            (p_y_sum.sum() / mask.sum().clamp(min=1.0)).item()
        ),
        "num_masked_tokens": int(mask.sum().item()),
    }
    return loss, info


def entropy_min_loss(
    logits: torch.Tensor,       # (B, T, V) -- policy logits, requires grad
    mask: torch.Tensor,         # (B, T)    -- 1.0 on generated positions
    weights: torch.Tensor,      # (B,)      -- per-rollout w_i
    chunk_size: int = 1024,
) -> tuple[torch.Tensor, dict]:
    """Predictive-entropy-minimization loss (one-shot EM, arXiv:2505.20282).

    H_t = -sum_v p_theta(v | x, y_<t) log p_theta(v | x, y_<t))

    L_EM = mean over masked positions of H_t, mean over rollouts (weighted).
    This is minimized directly by ordinary gradient descent (no reward-sign
    trick needed, unlike nsr_loss): lower loss == lower entropy == sharper
    output distribution. Does not use the sampled token identity at all
    (label-free, unlike nl_loss/nsr_loss), so the same masked positions used
    for NL/NSR (the generated tokens of a rollout) are reused here purely as
    "which positions to score", not as a target.

    No lower bound: since only the full-vocab distribution is entropy-scored
    (not tied to any label), collapsing every masked position to a one-hot
    spike drives L_EM to exactly 0 with no anchor pulling back. The original
    paper reports this is stable in practice at their few-step budget; the
    until-correct loop here can run far more iterations per problem, so
    pass a kl_weight > 0 (see run_ttt_uc_entropy_min.py) if collapse is a
    concern -- the degradation early-stop in the training loop is the other
    safety net.
    """
    B, T, V = logits.shape

    H_sum = torch.zeros(B, dtype=torch.float32, device=logits.device)

    def _chunk_step(logits_chunk, mask_chunk):
        log_p = F.log_softmax(logits_chunk, dim=-1)
        p = log_p.exp()
        H_per_pos = -(p * log_p).sum(dim=-1).float()   # (B, t) >= 0
        return (H_per_pos * mask_chunk).sum(dim=1).float()

    for start in range(0, T, chunk_size):
        end = min(start + chunk_size, T)
        H_chunk = _checkpoint(
            _chunk_step,
            logits[:, start:end, :],
            mask[:, start:end],
            use_reentrant=False,
        )
        H_sum = H_sum + H_chunk

    num_masked = mask.sum(dim=1).clamp(min=1.0)
    per_rollout_mean = H_sum / num_masked
    loss = (weights * per_rollout_mean).sum() / weights.sum().clamp(min=1e-8)

    info = {
        "H_mean_masked": float(loss.item()),
        "num_masked_tokens": int(mask.sum().item()),
    }
    return loss, info


def sft_ce_loss(
    logits: torch.Tensor,       # (B, T, V) -- policy logits, requires grad
    labels: torch.Tensor,       # (B, T)    -- target token ids (already shifted)
    mask: torch.Tensor,         # (B, T)    -- 1.0 on supervised positions
    weights: torch.Tensor,      # (B,)      -- per-example w_i
    chunk_size: int = 1024,
) -> tuple[torch.Tensor, dict]:
    """Plain next-token cross-entropy on masked positions (positive SFT).

        L = -mean_t log p_theta(y_t | x, y_<t)

    This is the ordinary supervised objective, i.e. the exact opposite sign of
    nl_loss (which pushes probability DOWN on the given tokens). Used by
    run_ttt_uc_quest.py to fit self-generated auxiliary problem-solution pairs.

    `mask` selects which positions are supervised -- for QueST that is the
    SOLUTION tokens only, never the auxiliary problem statement, so the model
    is trained to solve rather than to recite problems.

    Same chunked-checkpoint memory treatment as the other losses here: the
    (B, T, V) log_softmax is the peak, so T is chunked and each chunk is
    recomputed in backward instead of retained.
    """
    B, T, V = logits.shape
    nll_sum = torch.zeros(B, dtype=torch.float32, device=logits.device)

    def _chunk_step(logits_chunk, labels_chunk, mask_chunk):
        log_p = F.log_softmax(logits_chunk, dim=-1)
        tok_lp = log_p.gather(-1, labels_chunk.unsqueeze(-1)).squeeze(-1)
        return (-(tok_lp) * mask_chunk).sum(dim=1).float()

    for start in range(0, T, chunk_size):
        end = min(start + chunk_size, T)
        nll_chunk = _checkpoint(
            _chunk_step,
            logits[:, start:end, :],
            labels[:, start:end],
            mask[:, start:end],
            use_reentrant=False,
        )
        nll_sum = nll_sum + nll_chunk

    num_masked = mask.sum(dim=1).clamp(min=1.0)
    per_example = nll_sum / num_masked
    loss = (weights * per_example).sum() / weights.sum().clamp(min=1e-8)

    info = {
        "ce_mean_masked": float(loss.item()),
        "num_masked_tokens": int(mask.sum().item()),
    }
    return loss, info


def ts_opsd_loss(
    logits: torch.Tensor,       # (B, T, V) -- policy logits, requires grad
    mask: torch.Tensor,         # (B, T)    -- 1.0 on generated positions
    weights: torch.Tensor,      # (B,)      -- per-rollout w_i
    teacher_temp: float = 1.2,
    direction: str = "fkl",
    chunk_size: int = 1024,
) -> tuple[torch.Tensor, dict]:
    """Temperature-Scaled On-Policy Self-Distillation (TS-OPSD, arXiv:2606.00755).

    The "teacher" is a stop-gradient, temperature-scaled copy of the student's
    OWN logits at this very position:

        p_T(v) = softmax(z_theta(v) / T),   T = teacher_temp > 1

    and the student minimizes a full-vocabulary divergence between that
    self-teacher and its current distribution p_theta = softmax(z_theta):

        direction="fkl" (paper's PR-FKL, default):  KL(p_T || p_theta)
        direction="rkl" (paper's PR-RKL):           KL(p_theta || p_T)

    The paper reports PR-FKL consistently outperforms PR-RKL, hence the
    default. No external model, no privileged context, no labels, no rewards,
    and no extra forward pass are required -- the teacher is a free closed-form
    transform of logits we already computed. That makes this the cheapest
    possible on-policy self-distillation baseline.

    Because p_T ∝ p_theta^(1/T) is a monotone power transform of the student,
    teacher and student share the same support and the same token *ranking*;
    they differ only in sharpness. Minimizing the divergence therefore performs
    support-preserving probability redistribution -- it flattens (reheats) the
    distribution without reordering preferences. This is what makes TS-OPSD a
    content-free control for this project: it applies the same distributional
    move as the TTT objectives (entropy broadening) while injecting zero
    problem-specific information.

    Note T is applied to the *logits*, so gradients flow only through the
    student branch (teacher is detached), and the loss is 0 exactly when
    T == 1.0.
    """
    if teacher_temp <= 0.0:
        raise ValueError(f"teacher_temp must be > 0, got {teacher_temp}")
    if direction not in ("fkl", "rkl"):
        raise ValueError(f"direction must be 'fkl' or 'rkl', got {direction!r}")

    B, T, V = logits.shape
    div_sum = torch.zeros(B, dtype=torch.float32, device=logits.device)

    def _chunk_step(logits_chunk, mask_chunk):
        log_p = F.log_softmax(logits_chunk, dim=-1)                    # student
        log_t = F.log_softmax(logits_chunk.detach() / teacher_temp, dim=-1)
        if direction == "fkl":
            # KL(teacher || student): weight by teacher mass (no grad on p_T)
            t = log_t.exp()
            d_per_pos = (t * (log_t - log_p)).sum(dim=-1).float()
        else:
            # KL(student || teacher): weight by student mass
            p = log_p.exp()
            d_per_pos = (p * (log_p - log_t)).sum(dim=-1).float()
        return (d_per_pos * mask_chunk).sum(dim=1).float()

    for start in range(0, T, chunk_size):
        end = min(start + chunk_size, T)
        div_chunk = _checkpoint(
            _chunk_step,
            logits[:, start:end, :],
            mask[:, start:end],
            use_reentrant=False,
        )
        div_sum = div_sum + div_chunk

    num_masked = mask.sum(dim=1).clamp(min=1.0)
    per_rollout = div_sum / num_masked
    loss = (weights * per_rollout).sum() / weights.sum().clamp(min=1e-8)

    info = {
        "ts_opsd_mean_masked": float(loss.item()),
        "teacher_temp": float(teacher_temp),
        "direction": direction,
        "num_masked_tokens": int(mask.sum().item()),
    }
    return loss, info


def opsd_distill_loss(
    policy_logits: torch.Tensor,    # (B, C, V) — student, requires grad
    teacher_logits: torch.Tensor,   # (B, C, V) — privileged teacher, no grad
    mask: torch.Tensor,             # (B, C)
    weights: torch.Tensor,          # (B,)
    divergence: str = "jsd",
    chunk_size: int = 1024,
) -> tuple[torch.Tensor, dict]:
    """Privileged-context on-policy self-distillation (OPSD, arXiv:2607.05184).

        L_OPSD = sum_t D( pi_T(. | x, c, y_<t) , pi_S(. | x, y_<t) )

    where `c` is teacher-only privileged context (here: the gold final answer
    for math, or example test cases + tags for code) and the rollout y is
    sampled on-policy from the *student*, which never sees `c`. Vanilla
    on-policy distillation is the c = {} special case.

    IMPORTANT -- the caller is responsible for alignment. The teacher and
    student prompts have different lengths, so `policy_logits` and
    `teacher_logits` must already be sliced to the SAME completion positions
    (that is what the (B, C, V) shape means: C = completion length, not full
    sequence length). See run_ttt_uc_opsd_priv.py::_build_aligned_batches.

    `divergence` follows the paper's generic D:
        "jsd" (default, their main setup): 0.5*KL(T||M) + 0.5*KL(S||M),
              M = 0.5*(T + S). Symmetric and bounded, which is why they
              prefer it -- an unbounded FKL blows up wherever the privileged
              teacher is confident and the student is not, which is exactly
              at the forking positions this method is known to disturb.
        "fkl": KL(teacher || student)
        "rkl": KL(student || teacher)

    Gradient flows only through the student; teacher logits must be detached
    by the caller (they come from a no-grad forward under disable_adapter()).
    """
    if divergence not in ("jsd", "fkl", "rkl"):
        raise ValueError(
            f"divergence must be 'jsd'|'fkl'|'rkl', got {divergence!r}"
        )
    if policy_logits.shape != teacher_logits.shape:
        raise ValueError(
            f"policy/teacher logits must be aligned to the same completion "
            f"positions, got {tuple(policy_logits.shape)} vs "
            f"{tuple(teacher_logits.shape)}"
        )

    B, C, V = policy_logits.shape
    div_sum = torch.zeros(B, dtype=torch.float32, device=policy_logits.device)

    def _chunk_step(p_logits_chunk, t_logits_chunk, mask_chunk):
        log_p = F.log_softmax(p_logits_chunk, dim=-1)          # student
        log_t = F.log_softmax(t_logits_chunk, dim=-1)          # teacher
        if divergence == "fkl":
            t = log_t.exp()
            d = (t * (log_t - log_p)).sum(dim=-1).float()
        elif divergence == "rkl":
            p = log_p.exp()
            d = (p * (log_p - log_t)).sum(dim=-1).float()
        else:
            p = log_p.exp()
            t = log_t.exp()
            # log M = log(0.5 * (p + t)), computed in log space for stability
            log_m = torch.logaddexp(log_p, log_t) - torch.log(
                torch.tensor(2.0, device=log_p.device, dtype=log_p.dtype)
            )
            d = 0.5 * (
                (t * (log_t - log_m)).sum(dim=-1)
                + (p * (log_p - log_m)).sum(dim=-1)
            ).float()
        return (d * mask_chunk).sum(dim=1).float()

    for start in range(0, C, chunk_size):
        end = min(start + chunk_size, C)
        div_chunk = _checkpoint(
            _chunk_step,
            policy_logits[:, start:end, :],
            teacher_logits[:, start:end, :],
            mask[:, start:end],
            use_reentrant=False,
        )
        div_sum = div_sum + div_chunk

    num_masked = mask.sum(dim=1).clamp(min=1.0)
    per_rollout = div_sum / num_masked
    loss = (weights * per_rollout).sum() / weights.sum().clamp(min=1e-8)

    info = {
        "opsd_mean_masked": float(loss.item()),
        "divergence": divergence,
        "num_masked_tokens": int(mask.sum().item()),
    }
    return loss, info


def sdpo_loss(
    policy_logits: torch.Tensor,    # (B, C, V) — student, no feedback, grad
    teacher_logits: torch.Tensor,   # (B, C, V) — self-teacher, +feedback, no grad
    mask: torch.Tensor,             # (B, C)
    weights: torch.Tensor,          # (B,)
    divergence: str = "rkl",
    chunk_size: int = 1024,
) -> tuple[torch.Tensor, dict]:
    """Self-Distillation Policy Optimization (SDPO, arXiv:2601.20802).

        L_SDPO = sum_t KL( pi_theta(. | x, y_<t) || stopgrad(pi_theta(. | x, f, y_<t)) )

    The self-teacher is the SAME policy pi_theta -- same weights, same LoRA --
    conditioned additionally on the environment's rich feedback `f` about the
    rollout y (for code: the judge verdict, failing test, stderr; see
    ttt/ttt/code_feedback.py). The paper's stopgrad "blocks gradients from
    flowing through the teacher, and thus prevents it from regressing towards
    the student and ignoring f"; the caller must therefore pass detached
    teacher logits from a no-grad forward.

    Note the KL orientation: the STUDENT is the first argument, i.e. this is
    reverse KL with respect to the teacher, which `opsd_distill_loss` already
    implements as divergence="rkl". This wrapper exists so the paper's loss has
    a name of its own at the call site; "fkl"/"jsd" are available as ablations
    but are NOT the published objective.

    Two departures from the paper's equation, both shared with every other loss
    in this file so that one learning rate transfers across baselines:
      * the sum over t is a MEAN over unmasked positions,
      * per-rollout values are combined by the `weights` vector.

    ALIGNMENT is the caller's job: the teacher prompt (x + f) is longer than
    the student prompt (x), and f differs per rollout, so both tensors must
    already be sliced to the same completion positions -- see
    run_ttt_uc_sdpo.py::_build_aligned_batches.
    """
    loss, info = opsd_distill_loss(
        policy_logits, teacher_logits, mask, weights,
        divergence=divergence, chunk_size=chunk_size,
    )
    return loss, {
        "sdpo_mean_masked": info["opsd_mean_masked"],
        "divergence": info["divergence"],
        "num_masked_tokens": info["num_masked_tokens"],
    }


def kl_loss(
    policy_logits: torch.Tensor,    # (B, T, V) — adapter ON, requires grad
    ref_logits: torch.Tensor,       # (B, T, V) — adapter OFF, no grad
    mask: torch.Tensor,             # (B, T)
    weights: torch.Tensor,          # (B,)
    chunk_size: int = 1024,
) -> tuple[torch.Tensor, dict]:
    """Token-level KL(policy || ref) averaged over masked positions.

    Used as an anchor against the base/RL reference policy to keep the
    LoRA-adapted policy from drifting / degenerating during NL updates.

    KL_t = sum_v p_pol(v) * (log p_pol(v) - log p_ref(v))    >= 0

    Returned scalar is per-rollout-mean weighted by `weights`, ready to
    be added (with a coefficient β) to the NL loss.
    """
    B, T, V = policy_logits.shape
    kl_sum = torch.zeros(B, dtype=torch.float32, device=policy_logits.device)

    def _chunk_step(p_logits_chunk, r_logits_chunk, mask_chunk):
        log_p = F.log_softmax(p_logits_chunk, dim=-1)
        log_q = F.log_softmax(r_logits_chunk, dim=-1)
        p = log_p.exp()
        kl_per_pos = (p * (log_p - log_q)).sum(dim=-1).float()  # (B, t)
        return (kl_per_pos * mask_chunk).sum(dim=1).float()

    for start in range(0, T, chunk_size):
        end = min(start + chunk_size, T)
        kl_chunk = _checkpoint(
            _chunk_step,
            policy_logits[:, start:end, :],
            ref_logits[:, start:end, :],
            mask[:, start:end],
            use_reentrant=False,
        )
        kl_sum = kl_sum + kl_chunk

    num_masked = mask.sum(dim=1).clamp(min=1.0)
    per_rollout = kl_sum / num_masked
    loss = (weights * per_rollout).sum() / weights.sum().clamp(min=1e-8)

    info = {
        "kl_mean_masked": float(loss.item()),
        "num_masked_tokens": int(mask.sum().item()),
    }
    return loss, info


def conditioned_flatten_loss(
    logits: torch.Tensor,       # (B, T, V)
    labels: torch.Tensor,       # (B, T)   unused; kept for signature parity
    mask: torch.Tensor,         # (B, T)
    weights: torch.Tensor,      # (B,)
    usage_idx: torch.Tensor,    # (B, T, U) int64  token ids observed at each context
    usage_val: torch.Tensor,    # (B, T, U) float  matching phat values (0 = pad)
    eta: float = 1.0,
    alpha: float = 0.0,
    chunk_size: int = 1024,
) -> tuple[torch.Tensor, dict]:
    """Cross-entropy to the failure-conditioned, uniform-mixed target.

    Per masked position, with p the current next-token distribution and
    phat the batch's empirical usage at this context:

        q_cond(v) = p(v) * (1 - eta * phat(v)) / Z,  Z = 1 - eta * M,
                    M = sum_v p(v) * phat(v)
        q_a(v)    = (1 - alpha) * q_cond(v) + alpha / |V|
        loss      = H(sg[q_a], p) = -sum_v sg[q_a(v)] log p(v)

    The target is detached, so the logit gradient is the pure transport
    p(v) - q_a(v), which sums to zero over the vocabulary and vanishes
    identically at eta = 0.

    Special cases:
      eta=1, alpha=0, n(c)=1  ->  gradient is exactly the NL gradient, and
                                  KL(q_a || p) = -log(1 - p_y).
      alpha=1                 ->  uniform target.
      eta=0                   ->  q_a = p, no update.

    Implementation: q_a is never materialised over the vocabulary. Writing
    A = sum_v p(v) log p(v) and B = sum_v p(v) phat(v) log p(v) (the latter
    sparse, U <= K terms),

        loss = -(1-alpha)/Z * (A - eta*B) - (alpha/|V|) * sum_v log p(v),

    with p detached everywhere it appears as a coefficient. The A term has
    zero gradient by construction (it is H(sg[p], p)); it is retained so the
    logged loss is the true cross-entropy.
    """
    B_, T, V = logits.shape
    assert 0.0 <= eta <= 1.0, f"conditioned_flatten_loss expects 0 <= eta <= 1, got {eta}"
    assert 0.0 <= alpha <= 1.0, f"conditioned_flatten_loss expects 0 <= alpha <= 1, got {alpha}"
    assert usage_idx.shape[:2] == (B_, T), "usage_idx must be (B, T, U)"
    assert usage_idx.shape == usage_val.shape, "usage_idx/usage_val shape mismatch"

    ce_sum = torch.zeros(B_, dtype=torch.float32, device=logits.device)
    z_sum = torch.zeros(B_, dtype=torch.float32, device=logits.device)
    inv_V = 1.0 / float(V)

    def _chunk_step(logits_chunk, mask_chunk, uidx_chunk, uval_chunk):
        log_p = F.log_softmax(logits_chunk, dim=-1)
        log_p_d = log_p.detach()
        p_d = log_p_d.exp()

        # sparse gathers over the <= U observed continuations
        p_used = p_d.gather(-1, uidx_chunk)                      # (B, t, U)
        logp_used = log_p.gather(-1, uidx_chunk)                 # carries grad
        M = (p_used * uval_chunk).sum(dim=-1).float()            # (B, t)
        Z = (1.0 - eta * M).clamp(min=1e-6)

        A = (p_d * log_p).sum(dim=-1).float()                    # zero-gradient term
        Bs = (p_used * uval_chunk * logp_used).sum(dim=-1).float()
        C = log_p.sum(dim=-1).float()

        ce = -((1.0 - alpha) / Z) * (A - eta * Bs) - alpha * inv_V * C
        return (ce * mask_chunk).sum(dim=1).float(), (Z * mask_chunk).sum(dim=1).float()

    for start in range(0, T, chunk_size):
        end = min(start + chunk_size, T)
        ce_chunk, z_chunk = _checkpoint(
            _chunk_step,
            logits[:, start:end, :],
            mask[:, start:end],
            usage_idx[:, start:end, :],
            usage_val[:, start:end, :],
            use_reentrant=False,
        )
        ce_sum = ce_sum + ce_chunk
        z_sum = z_sum + z_chunk

    num_masked = mask.sum(dim=1).clamp(min=1.0)
    per_rollout = ce_sum / num_masked
    w_norm = weights.sum().clamp(min=1e-8)
    loss = (weights * per_rollout).sum() / w_norm

    info = {
        "eta": float(eta),
        "alpha": float(alpha),
        "ce_mean": float(loss.item()),
        # mean renormaliser; 1 - Z is the removed mass at each position
        "Z_mean_masked": float((z_sum.sum() / mask.sum().clamp(min=1.0)).item()),
        "removed_mass_mean": float(
            1.0 - (z_sum.sum() / mask.sum().clamp(min=1.0)).item()
        ),
        "num_masked_tokens": int(mask.sum().item()),
    }
    return loss, info
