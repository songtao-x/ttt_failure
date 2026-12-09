"""Frozen token selection and bounded negative-only training objectives.

Inputs are already prediction/label aligned. Entropy is measured in nats over
the entire raw (temperature-one) vocabulary distribution. Selection is a
detached decision; every rollout retains its original generated-token divisor.
"""

from __future__ import annotations

from collections.abc import Mapping
from decimal import Decimal
import math
from numbers import Integral, Real

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def _finite_number(value, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite number")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return value


def _integer(value, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def parse_selective_settings(nl_cfg: Mapping) -> dict:
    """Validate selective loss settings, rejecting misspelled/unused knobs.

    ``mask`` and ``weight_scheme`` belong to the caller. Only all-generated
    masks and uniform rollout weighting are supported by the selective runner.
    """
    if not isinstance(nl_cfg, Mapping):
        raise ValueError("selective settings must be a mapping")
    allowed = {"variant", "alpha", "chunk_size", "prob_clip", "gate", "mask", "weight_scheme", "delta_temperature"}
    unknown = set(nl_cfg) - allowed
    if unknown:
        raise ValueError(f"unknown selective settings: {sorted(unknown, key=str)}")
    if "mask" in nl_cfg and nl_cfg["mask"] != "all_gen":
        raise ValueError("selective settings require mask='all_gen'")
    if "weight_scheme" in nl_cfg and nl_cfg["weight_scheme"] != "uniform":
        raise ValueError("selective settings require weight_scheme='uniform'")
    variant = nl_cfg.get("variant", "selective_bounded")
    if variant not in ("selective_bounded", "selective_smo", "query_delta_smo"):
        raise ValueError("variant must be selective_bounded, selective_smo, or query_delta_smo")
    alpha = _finite_number(nl_cfg.get("alpha", 0.5), "alpha")
    if alpha <= 0:
        raise ValueError("alpha must be > 0")
    chunk_size = _integer(nl_cfg.get("chunk_size", 128), "chunk_size", 1)
    prob_clip = _finite_number(nl_cfg.get("prob_clip", 1e-6), "prob_clip")
    if not 0 < prob_clip < 0.5:
        raise ValueError("prob_clip must be in (0, 0.5)")
    gate = nl_cfg.get("gate", {})
    if not isinstance(gate, Mapping):
        raise ValueError("gate must be a mapping")
    unknown_gate = set(gate) - {"mode", "entropy_threshold", "max_token_prob", "seed", "top_fraction"}
    if unknown_gate:
        raise ValueError(f"unknown gate settings: {sorted(unknown_gate, key=str)}")
    mode = gate.get("mode", "entropy")
    percentile_modes = ("entropy_percentile", "low_probability_percentile", "query_attribution_percentile")
    if mode not in ("entropy", "confidence", "all", "random_matched", "query_attribution", *percentile_modes):
        raise ValueError("unsupported gate.mode: " + str(mode))
    entropy_threshold = _finite_number(gate.get("entropy_threshold", 1.0), "gate.entropy_threshold")
    if entropy_threshold < 0:
        raise ValueError("gate.entropy_threshold must be >= 0")
    default_cap = 1.0 if mode.startswith("query_attribution") or mode == "low_probability_percentile" else 0.95
    max_token_prob = _finite_number(gate.get("max_token_prob", default_cap), "gate.max_token_prob")
    if not 0 <= max_token_prob <= 1:
        raise ValueError("gate.max_token_prob must be in [0, 1]")
    if mode == "low_probability_percentile" and max_token_prob != 1.0:
        raise ValueError("low_probability_percentile requires gate.max_token_prob=1")
    if mode == "query_attribution" and max_token_prob != 1.0:
        raise ValueError("query_attribution selects all positive tokens and requires gate.max_token_prob=1")
    normalized_gate = {
        "mode": mode,
        "entropy_threshold": entropy_threshold,
        "max_token_prob": max_token_prob,
        "seed": _integer(gate.get("seed", 1000), "gate.seed", 0),
    }
    if mode in percentile_modes:
        top_fraction = _finite_number(gate.get("top_fraction", 0.20), "gate.top_fraction")
        if not 0 < top_fraction <= 1:
            raise ValueError("gate.top_fraction must be in (0, 1]")
        # A mode switch can retain an old entropy_threshold in the input
        # config, but percentile selection has no absolute entropy floor.
        normalized_gate.pop("entropy_threshold")
        normalized_gate["top_fraction"] = top_fraction
    elif "top_fraction" in gate:
        raise ValueError("gate.top_fraction is only used by entropy_percentile, "
                         "low_probability_percentile, or query_attribution_percentile")
    if mode == "query_attribution":
        normalized_gate.pop("entropy_threshold")
    result = {
        "variant": variant,
        "alpha": alpha,
        "chunk_size": chunk_size,
        "prob_clip": prob_clip,
        "gate": normalized_gate,
    }
    if variant == "query_delta_smo":
        if not mode.startswith("query_attribution"):
            raise ValueError("query_delta_smo requires a query_attribution gate")
        temperature = _finite_number(nl_cfg.get("delta_temperature", 1.0), "delta_temperature")
        if temperature <= 0:
            raise ValueError("delta_temperature must be > 0")
        result["delta_temperature"] = temperature
    elif "delta_temperature" in nl_cfg:
        raise ValueError("delta_temperature is only used by query_delta_smo")
    return result


def _work_dtype(logits: torch.Tensor) -> torch.dtype:
    return torch.float64 if logits.dtype == torch.float64 else torch.float32


def _validate_mask(mask: torch.Tensor, shape: tuple, device: torch.device, name: str) -> None:
    if not isinstance(mask, torch.Tensor) or tuple(mask.shape) != shape:
        raise ValueError(f"{name} must have shape {shape}")
    if mask.device != device:
        raise ValueError(f"{name} must be on the logits device")
    if mask.is_complex() or not bool(((mask == 0) | (mask == 1)).all()):
        raise ValueError(f"{name} must contain only binary 0/1 values")


def _validate_inputs(logits, mask, labels=None, weights=None) -> None:
    if not isinstance(logits, torch.Tensor) or logits.ndim != 3 or not logits.is_floating_point():
        raise ValueError("logits must be a floating-point (B, T, V) tensor")
    batch, length, vocab = logits.shape
    if batch < 1 or vocab < 2:
        raise ValueError("logits require B >= 1 and V >= 2")
    _validate_mask(mask, (batch, length), logits.device, "mask")
    if labels is not None:
        if not isinstance(labels, torch.Tensor) or tuple(labels.shape) != (batch, length):
            raise ValueError("labels must have shape (B, T)")
        if labels.dtype != torch.long or labels.device != logits.device:
            raise ValueError("labels must be int64 on the logits device")
        if labels.numel() and not bool(((labels >= 0) & (labels < vocab)).all()):
            raise ValueError("labels must be valid vocabulary indices, including masked positions")
    if weights is not None:
        if not isinstance(weights, torch.Tensor) or tuple(weights.shape) != (batch,):
            raise ValueError("weights must have shape (B,)")
        if weights.device != logits.device or weights.is_complex():
            raise ValueError("weights must be real and on the logits device")
        if not bool((torch.isfinite(weights) & (weights >= 0)).all()):
            raise ValueError("weights must be finite and nonnegative")


@torch.no_grad()
def _token_statistics(logits, labels, chunk_size):
    dtype = _work_dtype(logits)
    probabilities = torch.empty(logits.shape[:2], device=logits.device, dtype=dtype)
    entropies = torch.empty_like(probabilities)
    for start in range(0, logits.shape[1], chunk_size):
        end = start + chunk_size
        log_p = F.log_softmax(logits[:, start:end].to(dtype), dim=-1)
        p = log_p.exp()
        probabilities[:, start:end] = p.gather(-1, labels[:, start:end, None]).squeeze(-1)
        # xlogy makes the 0*log(0) convention exact even after underflow.
        entropies[:, start:end] = -torch.special.xlogy(p, p).sum(dim=-1)
    if not bool(torch.isfinite(probabilities).all() & torch.isfinite(entropies).all()):
        raise ValueError("logits must define finite probability distributions")
    return probabilities, entropies


@torch.no_grad()
def selected_token_log_probs(logits, labels, *, chunk_size=128):
    """Detached raw sampled-token log probabilities without exp/log underflow."""
    chunk_size = _integer(chunk_size, "chunk_size", 1)
    _validate_inputs(logits, torch.ones_like(labels), labels=labels)
    result = torch.empty(logits.shape[:2], device=logits.device, dtype=_work_dtype(logits))
    for start in range(0, logits.shape[1], chunk_size):
        log_p = F.log_softmax(logits[:, start:start + chunk_size].to(result.dtype), dim=-1)
        result[:, start:start + chunk_size] = log_p.gather(
            -1, labels[:, start:start + chunk_size, None],
        ).squeeze(-1)
    if not bool(torch.isfinite(result).all()):
        raise ValueError("logits must define finite sampled-token log probabilities")
    return result


def _validate_scores(scores, mask, name):
    if not isinstance(scores, torch.Tensor) or scores.shape != mask.shape:
        raise ValueError(f"{name} must have shape {tuple(mask.shape)}")
    if scores.device != mask.device or not scores.is_floating_point():
        raise ValueError(f"{name} must be floating-point on the logits device")
    if not bool(torch.isfinite(scores).all()):
        raise ValueError(f"{name} must be finite, including masked positions")


@torch.no_grad()
def _selection_info(mask, gate, mode):
    generated = mask.bool()
    selected = gate.bool() & generated
    protected = generated & ~selected
    counts = {"generated": int(generated.sum()), "selected": int(selected.sum()), "protected": int(protected.sum())}
    return {
        "gate_mode": mode,
        "num_generated_tokens": counts["generated"],
        "num_selected_tokens": counts["selected"],
        "num_protected_tokens": counts["protected"],
        "selected_fraction": counts["selected"] / max(counts["generated"], 1),
    }


@torch.no_grad()
def _gate_info(probabilities, entropies, mask, gate, mode):
    generated = mask.bool()
    selected = gate.bool() & generated
    protected = generated & ~selected
    info = _selection_info(mask, gate, mode)
    for name, subset in (("generated", generated), ("selected", selected), ("protected", protected)):
        divisor = max(info[f"num_{name}_tokens"], 1)
        info[f"p_y_mean_{name}"] = float((probabilities * subset).sum() / divisor)
        info[f"entropy_mean_{name}"] = float((entropies * subset).sum() / divisor)
    return info


@torch.no_grad()
def _percentile_info(probabilities, entropies, mask, gate, cfg):
    eligible = mask.bool() & (probabilities <= cfg["max_token_prob"])
    cutoffs = [entropies[row][gate[row].bool()].min()
               for row in range(gate.shape[0]) if bool(gate[row].any())]
    eligible_count = int(eligible.sum())
    info = {
        "top_fraction": cfg["top_fraction"],
        "num_eligible_tokens": eligible_count,
        "eligible_fraction": eligible_count / max(int(mask.sum()), 1),
        "num_rollouts_with_selection": len(cutoffs),
        "entropy_cutoff_mean": 0.0,
        "entropy_cutoff_min": 0.0,
        "entropy_cutoff_max": 0.0,
    }
    if cutoffs:
        values = torch.stack(cutoffs)
        info.update(entropy_cutoff_mean=float(values.mean()),
                    entropy_cutoff_min=float(values.min()),
                    entropy_cutoff_max=float(values.max()))
    return info


@torch.no_grad()
def build_selective_gate(logits, labels, mask, settings, *, seed=None, query_delta=None):
    """Return a frozen binary gate and full-vocabulary entropy diagnostics.

    Random control gates draw uniformly from generated positions and match the
    entropy+confidence gate's exact selected count separately for each rollout.
    A dedicated generator leaves the global CPU/CUDA RNG states unchanged.

    ``entropy_percentile`` selects at most floor(top_fraction * N_generated)
    tokens per rollout from p_y <= max_token_prob, ranking full-vocabulary
    entropy descending. There is no entropy floor or forced minimum. Exact
    entropy ties prefer earlier positions; this mode does not use randomness.
    Its cutoff diagnostics describe the lowest selected entropy per nonempty
    rollout; ties mean that a scalar cutoff alone does not reproduce the gate.

    ``low_probability_percentile`` ranks sampled-token log probability ascending,
    with no probability cap. ``query_attribution`` selects every strictly
    positive frozen with-query minus null-query log probability; its percentile
    counterpart takes at most floor(top_fraction * N_generated) positive scores.
    No zero/negative score fills a query-attribution budget. Exact ties prefer
    earlier generated positions in every percentile mode.
    """
    settings = parse_selective_settings(settings)
    _validate_inputs(logits, mask, labels=labels)
    cfg = settings["gate"]
    probabilities, entropies = _token_statistics(logits, labels, settings["chunk_size"])
    generated = mask.bool()
    confidence = probabilities <= cfg["max_token_prob"]
    query_gate = cfg["mode"].startswith("query_attribution")
    if query_gate:
        _validate_scores(query_delta, mask, "query_delta")
        query_delta = query_delta.detach()
    elif query_delta is not None:
        raise ValueError("query_delta is only used by query_attribution gates")
    if cfg["mode"] == "entropy":
        selected = generated & confidence & (entropies >= cfg["entropy_threshold"])
    elif cfg["mode"] in ("entropy_percentile", "low_probability_percentile", "query_attribution_percentile"):
        selected = torch.zeros_like(generated)
        ranking = (query_delta if query_gate else
                   -selected_token_log_probs(logits, labels, chunk_size=settings["chunk_size"])
                   if cfg["mode"] == "low_probability_percentile" else entropies)
        eligible = generated & confidence
        if query_gate:
            eligible = eligible & (query_delta > 0)
        # Decimal arithmetic respects the configured decimal fraction at
        # integral boundaries (e.g. 0.58 * 50 must give 29, not 28).
        fraction = Decimal(str(cfg["top_fraction"]))
        for row in range(logits.shape[0]):
            positions = eligible[row].nonzero(as_tuple=True)[0]
            budget = int(fraction * int(generated[row].sum()))
            count = min(budget, positions.numel())
            if count:
                # nonzero positions are ascending; stable sorting retains
                # that position order when ranking scores are exactly tied.
                order = torch.argsort(ranking[row, positions], descending=True, stable=True)
                selected[row, positions[order[:count]]] = True
    elif cfg["mode"] == "query_attribution":
        selected = generated & (query_delta > 0)
    elif cfg["mode"] == "confidence":
        selected = generated & confidence
    elif cfg["mode"] == "all":
        selected = generated
    else:
        entropy_selection = generated & confidence & (entropies >= cfg["entropy_threshold"])
        selected = torch.zeros_like(generated)
        actual_seed = cfg["seed"] if seed is None else _integer(seed, "seed", 0)
        generator = torch.Generator(device=logits.device)
        generator.manual_seed(actual_seed % (2**64))
        for row in range(logits.shape[0]):
            positions = generated[row].nonzero(as_tuple=True)[0]
            count = int(entropy_selection[row].sum())
            if count:
                order = torch.randperm(positions.numel(), generator=generator, device=logits.device)
                selected[row, positions[order[:count]]] = True
    if seed is not None:
        _integer(seed, "seed", 0)
    gate = selected.to(_work_dtype(logits)).detach()
    info = _gate_info(probabilities, entropies, mask, gate, cfg["mode"])
    if cfg["mode"] == "entropy_percentile":
        info.update(_percentile_info(probabilities, entropies, mask, gate, cfg))
    if query_gate:
        info["num_positive_attribution_tokens"] = int((generated & (query_delta > 0)).sum())
        for group, subset in (("generated", generated), ("selected", selected),
                              ("protected", generated & ~selected)):
            info[f"query_delta_mean_{group}"] = float(
                query_delta[subset].sum() / max(int(subset.sum()), 1)
            )
    return gate, info


def _rollout_mean(per_rollout_sum, mask, weights):
    dtype = per_rollout_sum.dtype
    divisor = mask.detach().to(dtype).sum(dim=1).clamp(min=1)
    weights = weights.detach().to(dtype)
    weight_sum = weights.sum()
    # Preserve scale invariance for small positive weights and allow all zero.
    denominator = torch.where(weight_sum > 0, weight_sum, torch.ones_like(weight_sum))
    return (per_rollout_sum / divisor * weights).sum() / denominator


def selective_negative_loss(
    logits, labels, mask, weights, settings, *, gate=None, seed=None,
    collect_gate_stats=True, query_delta=None, null_log_probs=None,
):
    """Minimize frozen-gate p**alpha, SMO, or normalized query-delta SMO.

    query_delta_smo uses r=sigmoid((logp_theta-logp_old_null)/temperature),
    then -log(1-r**alpha). This is a normalized ratio objective, not direct
    delta substitution, and is not a categorical teacher distribution.
    At temperature=1, r=p_theta/(p_theta+p_old_null). Its derivative with
    respect to delta logp stays finite at zero, unlike SMO on a direct
    probability difference when alpha<1. The score is 0.5 at zero delta;
    the separate frozen positive gate controls eligibility.

    The bounded objective has selected-logit derivative
    ``alpha * p**alpha * (1-p)`` before gate/rollout weighting. Supplied gates
    are detached and validated, so callers can reuse pre-update gates.
    With a supplied gate, ``collect_gate_stats=False`` skips the additional
    vocabulary pass and omits p/entropy means; counts are always returned.
    """
    settings = parse_selective_settings(settings)
    delta_variant = settings["variant"] == "query_delta_smo"
    if delta_variant:
        _validate_scores(null_log_probs, mask, "null_log_probs")
        if bool((null_log_probs > 0).any()):
            raise ValueError("null_log_probs must be nonpositive")
        null_log_probs = null_log_probs.detach()
    elif null_log_probs is not None:
        raise ValueError("null_log_probs is only used by query_delta_smo")
    if not isinstance(collect_gate_stats, bool):
        raise ValueError("collect_gate_stats must be bool")
    if seed is not None:
        _integer(seed, "seed", 0)
    _validate_inputs(logits, mask, labels=labels, weights=weights)
    if gate is None:
        gate, info = build_selective_gate(logits, labels, mask, settings, seed=seed,
                                          query_delta=query_delta)
    else:
        _validate_mask(gate, tuple(mask.shape), logits.device, "gate")
        if bool((gate.bool() & ~mask.bool()).any()):
            raise ValueError("gate must not select positions outside the generated mask")
        gate = gate.detach().to(_work_dtype(logits))
        if collect_gate_stats:
            probabilities, entropies = _token_statistics(logits, labels, settings["chunk_size"])
            info = _gate_info(probabilities, entropies, mask, gate, settings["gate"]["mode"])
            if settings["gate"]["mode"] == "entropy_percentile":
                info.update(_percentile_info(probabilities, entropies, mask, gate, settings["gate"]))
        else:
            info = _selection_info(mask, gate, settings["gate"]["mode"])
    dtype = _work_dtype(logits)
    # Nonempty chunks supply the gradient connection, including zero gates.
    # Avoid a zero-size slice of the full tensor: its backward would still
    # scatter an unnecessary full-size zero logits gradient.
    sums = (logits.sum(dim=(1, 2), dtype=dtype) if logits.shape[1] == 0
            else logits.new_zeros((logits.shape[0],), dtype=dtype))
    effective_clip = max(settings["prob_clip"], torch.finfo(dtype).tiny)

    def chunk_loss(logits_chunk, labels_chunk, gate_chunk, null_chunk):
        log_p = F.log_softmax(logits_chunk.to(dtype), dim=-1)
        log_y = log_p.gather(-1, labels_chunk.unsqueeze(-1)).squeeze(-1)
        scaled_log_y = settings["alpha"] * log_y
        if settings["variant"] == "selective_bounded":
            per_token = scaled_log_y.exp()
        elif delta_variant:
            # exp(delta) exceeds one on the selected tokens, so direct SMO
            # substitution is undefined. Map the likelihood ratio to a binary
            # attribution probability r=sigmoid(delta / temperature), then
            # apply exactly -log(1-r**alpha). The null branch stays frozen.
            x = (log_y - null_chunk.to(dtype)) / settings["delta_temperature"]
            # Work in log z, z=alpha*softplus(-x), to avoid cancellation and
            # underflow when x is large. Asymptotes differ by < 5e-18 past 40
            # and preserve the limiting 1/temperature positive-d gradient.
            log_softplus = torch.where(
                x > 40, -x, F.softplus(-x.clamp(max=40)).log(),
            )
            log_z = math.log(settings["alpha"]) + log_softplus
            exact = -torch.log(-torch.expm1(-log_z.clamp(-40, 40).exp()))
            per_token = torch.where(log_z < -40, -log_z, exact)
        else:
            # Clip in log space: unlike 1-eps in FP32, log1p(-eps) remains
            # negative even for a user-requested eps below machine epsilon.
            clipped = scaled_log_y.clamp(
                min=math.log(effective_clip),
                max=math.log1p(-effective_clip),
            )
            per_token = -torch.log(-torch.expm1(clipped))
        return (per_token * gate_chunk).sum(dim=1)

    if logits.shape[1]:
        # One shared SplitBackward combines chunk gradients. Independent
        # slices would scatter a full (B, T, V) gradient for every chunk.
        chunks = zip(
            logits.split(settings["chunk_size"], dim=1),
            labels.split(settings["chunk_size"], dim=1),
            gate.split(settings["chunk_size"], dim=1),
            (null_log_probs if delta_variant else torch.zeros_like(mask)).split(
                settings["chunk_size"], dim=1),
        )
        for logits_chunk, labels_chunk, gate_chunk, null_chunk in chunks:
            sums = sums + checkpoint(
                chunk_loss, logits_chunk, labels_chunk, gate_chunk, null_chunk,
                use_reentrant=False,
            )
    loss = _rollout_mean(sums, mask, weights)
    if not bool(torch.isfinite(loss.detach())):
        raise ValueError("logits must define a finite selective loss")
    info.update({"loss": float(loss.detach()), "ul_mean_masked": float(loss.detach()),
                 "alpha": settings["alpha"], "variant": settings["variant"]})
    return loss, info


def selective_kl_loss(policy_logits, reference_logits, mask, weights, *, chunk_size=128):
    """KL(policy || reference), averaged over original generated positions.

    The reference is detached. FP16/BF16 distributions are computed in FP32;
    double inputs retain double precision for numerical/analytic checks.
    """
    chunk_size = _integer(chunk_size, "chunk_size", 1)
    _validate_inputs(policy_logits, mask, weights=weights)
    if not isinstance(reference_logits, torch.Tensor) or reference_logits.shape != policy_logits.shape:
        raise ValueError("reference_logits must have the same shape as policy_logits")
    if reference_logits.device != policy_logits.device or not reference_logits.is_floating_point():
        raise ValueError("reference_logits must be floating-point on the policy device")
    dtype = torch.float64 if torch.float64 in (policy_logits.dtype, reference_logits.dtype) else torch.float32
    sums = (policy_logits.sum(dim=(1, 2), dtype=dtype) if policy_logits.shape[1] == 0
            else policy_logits.new_zeros((policy_logits.shape[0],), dtype=dtype))
    reference_logits = reference_logits.detach()

    def chunk_kl(policy_chunk, reference_chunk, mask_chunk):
        log_p = F.log_softmax(policy_chunk.to(dtype), dim=-1)
        log_q = F.log_softmax(reference_chunk.to(dtype), dim=-1)
        per_token = (log_p.exp() * (log_p - log_q)).sum(dim=-1)
        return (per_token * mask_chunk).sum(dim=1)

    if policy_logits.shape[1]:
        chunks = zip(
            policy_logits.split(chunk_size, dim=1),
            reference_logits.split(chunk_size, dim=1),
            mask.detach().to(dtype).split(chunk_size, dim=1),
        )
        for policy_chunk, reference_chunk, mask_chunk in chunks:
            sums = sums + checkpoint(
                chunk_kl, policy_chunk, reference_chunk, mask_chunk,
                use_reentrant=False,
            )
    loss = _rollout_mean(sums, mask, weights)
    if not bool(torch.isfinite(loss.detach())):
        raise ValueError("KL logits must define finite distributions and divergence")
    return loss, {"kl_mean_masked": float(loss.detach()), "num_generated_tokens": int(mask.sum())}
