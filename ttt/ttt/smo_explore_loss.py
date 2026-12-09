"""Entropy-gated SMO sampled gradients with inverse alternative redistribution.

This is a per-step frozen surrogate, not an undetached global potential. For
sampled token y and detached alternative pool C, the negative output gradients
are c_alpha(p_y) at y, -c_alpha(p_y) softmax_C(-kappa*z) on C, and zero elsewhere.
The supplied gate and original generated-token/rollout normalization multiply
these derivatives. A separate reference KL, when enabled, adds its own gradient.
"""

from __future__ import annotations

from collections.abc import Mapping
import math

import torch
from torch.utils.checkpoint import checkpoint

from .selective_loss import (
    _finite_number,
    _integer,
    _rollout_mean,
    _selection_info,
    _validate_inputs,
    _validate_mask,
    _work_dtype,
    parse_selective_settings,
)


def parse_smo_explore_settings(nl_cfg: Mapping) -> dict:
    """Validate every active knob; default to the existing top-20% gate."""
    if not isinstance(nl_cfg, Mapping):
        raise ValueError("smo_explore settings must be a mapping")
    allowed = {
        "variant", "alpha", "kappa", "chunk_size", "gate", "mask",
        "weight_scheme", "pool_mass", "pool_min_tokens", "pool_max_tokens",
    }
    unknown = set(nl_cfg) - allowed
    if unknown:
        raise ValueError(f"unknown smo_explore settings: {sorted(unknown, key=str)}")
    if nl_cfg.get("variant", "smo_explore") != "smo_explore":
        raise ValueError("variant must be smo_explore")
    selective = {
        key: value for key, value in nl_cfg.items()
        if key in {"alpha", "chunk_size", "gate", "mask", "weight_scheme"}
    }
    selective["variant"] = "selective_smo"
    gate = selective.get("gate", {})
    if isinstance(gate, Mapping):
        # Partial gate configs retain this method's percentile default rather
        # than inheriting the legacy selective runner's absolute-H default.
        selective["gate"] = {"mode": "entropy_percentile", **gate}
    else:
        selective["gate"] = gate  # Delegate the useful validation message.
    normalized = parse_selective_settings(selective)
    normalized.pop("prob_clip")  # c_alpha has a finite, analytic p -> 1 limit.
    normalized["variant"] = "smo_explore"
    kappa = _finite_number(nl_cfg.get("kappa", 1.0), "kappa")
    if kappa < 0:
        raise ValueError("kappa must be >= 0")
    pool_mass = _finite_number(nl_cfg.get("pool_mass", 0.95), "pool_mass")
    if not 0 < pool_mass <= 1:
        raise ValueError("pool_mass must be in (0, 1]")
    pool_min = _integer(nl_cfg.get("pool_min_tokens", 16), "pool_min_tokens", 1)
    pool_max = _integer(nl_cfg.get("pool_max_tokens", 64), "pool_max_tokens", 2)
    if pool_min > pool_max:
        raise ValueError("pool_min_tokens must be <= pool_max_tokens")
    normalized.update(kappa=kappa, pool_mass=pool_mass,
                      pool_min_tokens=pool_min, pool_max_tokens=pool_max)
    return normalized


def smo_explore_gate_settings(settings: Mapping) -> dict:
    """Adapt new settings for the unchanged ``build_selective_gate`` helper."""
    settings = parse_smo_explore_settings(settings)
    return parse_selective_settings({
        "variant": "selective_smo", "alpha": settings["alpha"],
        "chunk_size": settings["chunk_size"], "gate": settings["gate"],
    })


@torch.no_grad()
def _candidate_pool(policy_logits, reference_logits, labels, settings):
    """Match adaptive NSR's detached current/reference prefix-union support.

    Inputs contain only selected positions. Per-source prefixes include the
    token that crosses pool_mass and are bounded by min/max token counts. The
    sampled label is excluded after deduplication. A current-policy alternative
    is retained if both prefixes contain only that label.
    """
    top_k = min(settings["pool_max_tokens"], policy_logits.shape[-1])
    min_k = min(settings["pool_min_tokens"], top_k)
    p_values, p_indices = policy_logits.topk(top_k, dim=-1, sorted=True)
    r_values, r_indices = reference_logits.topk(top_k, dim=-1, sorted=True)
    p_top = (p_values - policy_logits.logsumexp(dim=-1, keepdim=True)).exp()
    r_top = (r_values - reference_logits.logsumexp(dim=-1, keepdim=True)).exp()
    ranks = torch.arange(top_k, device=policy_logits.device)

    def prefix(probabilities):
        before = probabilities.cumsum(-1) - probabilities
        return (before < settings["pool_mass"]) | (ranks < min_k)

    indices = torch.cat((p_indices, r_indices), dim=-1)
    valid = torch.cat((prefix(p_top), prefix(r_top)), dim=-1)
    indices, order = indices.sort(dim=-1)
    valid = valid.gather(-1, order)
    same_as_next = indices[:, :-1] == indices[:, 1:]
    merged = valid.clone()
    merged[:, :-1] |= same_as_next & valid[:, 1:]
    duplicate = torch.zeros_like(valid)
    duplicate[:, 1:] = indices[:, 1:] == indices[:, :-1]
    valid = merged & ~duplicate & (indices != labels[:, None])
    has_candidate = valid.any(dim=-1)
    fallback = torch.where(p_indices[:, 0] != labels, p_indices[:, 0], p_indices[:, 1])
    indices = indices.clone()
    indices[:, 0] = torch.where(has_candidate, indices[:, 0], fallback)
    valid[:, 0] |= ~has_candidate
    return indices, valid


@torch.no_grad()
def _sampled_scale(log_probability, alpha):
    """Stable unclipped SMO sampled derivative, including its p -> 1 limit."""
    log_probability = log_probability.clamp_max(0)
    probability = log_probability.exp()
    if alpha == 0.5:
        # exp(log p / 2) retains sqrt(p) even if exp(log p) underflows.
        return 0.5 * ((0.5 * log_probability).exp() + probability)
    if alpha == 1.0:
        return probability
    scaled_log = alpha * log_probability
    denominator = -torch.expm1(scaled_log)
    numerator = alpha * scaled_log.exp() * -torch.expm1(log_probability)
    safe_denominator = torch.where(denominator > 0, denominator, torch.ones_like(denominator))
    return torch.where(denominator > 0, numerator / safe_denominator, torch.ones_like(numerator))


def _inverse_margin(label_logits, candidate_logits, valid, kappa):
    """Return z_y + logmeanexp(-kappa*z_C)/kappa without a prior term.

    Centering protects translation invariance for large logits. A log1p/expm1
    branch preserves the uniform limit for positive kappa near zero. Invalid
    padded candidate entries participate in neither value nor derivative.
    """
    count = valid.sum(dim=-1).to(candidate_logits.dtype)
    center = candidate_logits.detach().masked_fill(~valid, math.inf).amin(dim=-1)
    centered = (candidate_logits - center[:, None]).masked_fill(~valid, 0)
    if kappa == 0:
        return label_logits - center - centered.sum(dim=-1) / count
    scaled = -kappa * centered
    log_count = count.log()
    usual = scaled.masked_fill(~valid, -math.inf).logsumexp(dim=-1) - log_count
    # For the unused large-spread branch, clamping keeps log1p away from -1;
    # on the chosen small-spread branch this does not change any valid input.
    close = torch.log1p(torch.expm1(scaled.clamp_min(-0.5)).sum(dim=-1) / count)
    small_spread = scaled.detach().amin(dim=-1) >= -0.5
    log_mean = torch.where(small_spread, close, usual)
    return label_logits - center + log_mean / kappa


def smo_explore_negative_loss(
    logits, reference_logits, labels, mask, weights, settings, *, gate,
    collect_stats=True,
):
    """Apply the exact gated-SMO/inverse gradient and original-token mean.

    ``gate`` must be a frozen binary selection made before the update (normally
    by ``build_selective_gate`` with ``smo_explore_gate_settings``). Coefficients
    and candidate membership are recomputed from current logits on each call,
    then detached. Candidate computation is limited to selected positions.

    Chunks use a shared SplitBackward, avoiding a full logits-gradient scatter
    for each independent slice. FP16/BF16 inputs use FP32 loss arithmetic; FP64
    policy inputs retain FP64 for analytic gradient verification.
    """
    settings = parse_smo_explore_settings(settings)
    if not isinstance(collect_stats, bool):
        raise ValueError("collect_stats must be bool")
    _validate_inputs(logits, mask, labels=labels, weights=weights)
    if not isinstance(reference_logits, torch.Tensor) or reference_logits.shape != logits.shape:
        raise ValueError("reference_logits must have the same shape as logits")
    if reference_logits.device != logits.device or not reference_logits.is_floating_point():
        raise ValueError("reference_logits must be floating-point on the logits device")
    _validate_mask(gate, tuple(mask.shape), logits.device, "gate")
    if bool((gate.bool() & ~mask.bool()).any()):
        raise ValueError("gate must not select positions outside the generated mask")
    gate = gate.detach().bool()
    reference_logits = reference_logits.detach()
    dtype = _work_dtype(logits)
    info = _selection_info(mask, gate, settings["gate"]["mode"])
    batch = logits.shape[0]
    sums = (logits.sum(dim=(1, 2), dtype=dtype) if logits.shape[1] == 0
            else logits.new_zeros((batch,), dtype=dtype))
    statistics = logits.new_zeros((4,), dtype=dtype)

    def chunk_loss(logits_chunk, reference_chunk, labels_chunk, gate_chunk):
        # This conditional also avoids empty reductions in a protected chunk.
        if not bool(gate_chunk.any()):
            zero = logits_chunk[..., 0].to(dtype).sum(dim=1) * 0
            return zero, logits_chunk.new_zeros((4,), dtype=dtype)
        live = logits_chunk[gate_chunk].to(dtype)
        sampled_labels = labels_chunk[gate_chunk]
        with torch.no_grad():
            policy = live.detach()
            reference = reference_chunk[gate_chunk].to(dtype)
            if not bool(torch.isfinite(policy).all() & torch.isfinite(reference).all()):
                raise ValueError("selected logits must be finite")
            indices, valid = _candidate_pool(policy, reference, sampled_labels, settings)
            log_y = policy.gather(-1, sampled_labels[:, None]).squeeze(-1) - policy.logsumexp(-1)
            scale = _sampled_scale(log_y, settings["alpha"])
            rows = gate_chunk.nonzero(as_tuple=True)[0]
        sampled_live = live.gather(-1, sampled_labels[:, None]).squeeze(-1)
        candidates_live = live.gather(-1, indices)
        margin = _inverse_margin(sampled_live, candidates_live, valid, settings["kappa"])
        token_loss = scale * margin
        per_rollout = live.new_zeros((batch,)).index_add(0, rows, token_loss)
        with torch.no_grad():
            if collect_stats:
                centered = candidates_live.detach() - candidates_live.detach().masked_fill(~valid, math.inf).amin(-1, keepdim=True)
                inverse_logits = (-settings["kappa"] * centered).masked_fill(~valid, -math.inf)
                destination = inverse_logits.softmax(-1)
                entropy = -torch.special.xlogy(destination, destination).sum(-1)
                stats = torch.stack((log_y.exp().sum(), scale.sum(), valid.sum().to(dtype), entropy.sum()))
            else:
                stats = live.new_zeros((4,))
        return per_rollout, stats

    if logits.shape[1]:
        chunks = zip(
            logits.split(settings["chunk_size"], dim=1),
            reference_logits.split(settings["chunk_size"], dim=1),
            labels.split(settings["chunk_size"], dim=1),
            gate.split(settings["chunk_size"], dim=1),
        )
        for logits_chunk, reference_chunk, labels_chunk, gate_chunk in chunks:
            chunk_sum, chunk_statistics = checkpoint(
                chunk_loss, logits_chunk, reference_chunk, labels_chunk,
                gate_chunk, use_reentrant=False,
            )
            sums = sums + chunk_sum
            statistics = statistics + chunk_statistics
    loss = _rollout_mean(sums, mask, weights)
    if not bool(torch.isfinite(loss.detach())):
        raise ValueError("logits must define a finite smo_explore loss")
    info.update(loss=float(loss.detach()), ul_mean_masked=float(loss.detach()),
                variant="smo_explore", alpha=settings["alpha"], kappa=settings["kappa"],
                pool_mass=settings["pool_mass"], pool_min_tokens=settings["pool_min_tokens"],
                pool_max_tokens=settings["pool_max_tokens"])
    if collect_stats:
        means = statistics / max(info["num_selected_tokens"], 1)
        info.update(p_y_mean_selected=float(means[0]), sampled_scale_mean_selected=float(means[1]),
                    pool_size_mean=float(means[2]), destination_entropy_mean=float(means[3]))
    return loss, info
