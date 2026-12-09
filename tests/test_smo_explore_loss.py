"""Analytic and behavioral checks; execute on a Slurm allocation, not login."""

import math

import pytest
import torch

from ttt.ttt.selective_loss import build_selective_gate, selective_negative_loss
from ttt.ttt.smo_explore_loss import (
    _candidate_pool,
    _inverse_margin,
    parse_smo_explore_settings,
    smo_explore_gate_settings,
    smo_explore_negative_loss,
)


def _settings(**overrides):
    return parse_smo_explore_settings(overrides)


def _loss(logits, reference=None, labels=None, mask=None, weights=None, gate=None, **settings):
    batch, length, _ = logits.shape
    reference = logits.detach() if reference is None else reference
    labels = torch.zeros(batch, length, dtype=torch.long, device=logits.device) if labels is None else labels
    mask = torch.ones(batch, length, device=logits.device) if mask is None else mask
    weights = torch.ones(batch, device=logits.device) if weights is None else weights
    gate = mask.clone() if gate is None else gate
    return smo_explore_negative_loss(logits, reference, labels, mask, weights, _settings(**settings), gate=gate)


def _oracle_pool(policy, reference, label, settings):
    # A scalar definition independent of the production vectorized dedup logic.
    pool = set()
    for source in (policy, reference):
        probabilities = source.softmax(-1).tolist()
        ordered = sorted(range(len(probabilities)), key=probabilities.__getitem__, reverse=True)
        mass = 0.0
        for rank, token in enumerate(ordered[:settings["pool_max_tokens"]]):
            if rank < settings["pool_min_tokens"] or mass < settings["pool_mass"]:
                pool.add(token)
            mass += probabilities[token]
    pool.discard(label)
    if not pool:
        pool.add(max((j for j in range(len(policy)) if j != label), key=lambda j: float(policy[j])))
    return sorted(pool)


@pytest.mark.parametrize("alpha", [0.2, 0.5, 1.0, 2.0, 7.0])
@pytest.mark.parametrize("kappa", [0.0, 1e-9, 0.5, 1.0, 3.0])
@pytest.mark.parametrize("restricted", [False, True])
def test_exact_sampled_inverse_and_outside_pool_gradients(alpha, kappa, restricted):
    logits = torch.tensor([[[0.8, 1.7, -0.5, -2.8, -3.9, -5.1]]], dtype=torch.float64, requires_grad=True)
    reference = torch.tensor([[[0.7, -1.2, 1.8, -2.7, -4.0, -5.0]]], dtype=torch.float64, requires_grad=True)
    cfg = _settings(alpha=alpha, kappa=kappa, pool_min_tokens=1 if restricted else 6,
                    pool_max_tokens=3 if restricted else 6, pool_mass=0.75)
    loss, info = smo_explore_negative_loss(logits, reference, torch.tensor([[0]]), torch.ones(1, 1),
                                          torch.ones(1), cfg, gate=torch.ones(1, 1))
    loss.backward()
    pool = _oracle_pool(logits.detach()[0, 0], reference.detach()[0, 0], 0, cfg)
    p = float(logits.detach().softmax(-1)[0, 0, 0])
    coefficient = alpha * p**alpha * (1 - p) / (1 - p**alpha)
    expected = torch.zeros(6, dtype=torch.float64)
    expected[0] = coefficient
    expected[pool] = -coefficient * (-kappa * logits.detach()[0, 0, pool]).softmax(-1)
    assert torch.allclose(logits.grad[0, 0], expected, atol=1e-12, rtol=1e-10)
    assert abs(float(logits.grad.sum())) < 1e-12
    assert reference.grad is None
    assert info["pool_size_mean"] == len(pool)
    if restricted:
        assert len(pool) < 5
        assert torch.count_nonzero(logits.grad[0, 0, list(set(range(6)) - set(pool) - {0})]) == 0


def test_example_reverses_alternative_preference_and_preserves_smo_sampled_gradient():
    probabilities = torch.tensor([[[0.01, 0.90, 0.09]]], dtype=torch.float64)
    explore = probabilities.log().requires_grad_()
    loss, _ = _loss(explore)
    loss.backward()
    assert torch.allclose(explore.grad[0, 0], torch.tensor([0.055, -0.005, -0.05], dtype=torch.float64), atol=1e-12)
    smo = probabilities.log().requires_grad_()
    baseline, _ = selective_negative_loss(smo, torch.tensor([[0]]), torch.ones(1, 1), torch.ones(1),
                                           smo_explore_gate_settings(_settings()), gate=torch.ones(1, 1))
    baseline.backward()
    assert explore.grad[0, 0, 0] == pytest.approx(float(smo.grad[0, 0, 0]))
    assert torch.allclose(smo.grad[0, 0], torch.tensor([0.055, -0.05, -0.005], dtype=torch.float64), atol=1e-12)


@pytest.mark.parametrize("alpha", [0.5, 1.0, 2.0])
@pytest.mark.parametrize("kappa", [0.0, 0.5, 1.0])
def test_gradient_matches_independent_smo_plus_full_unsampled_prior_cancellation(alpha, kappa):
    raw = torch.tensor([0.4, 2.1, 1.2, -0.8, -2.3], dtype=torch.float64)
    direct = raw.reshape(1, 1, -1).clone().requires_grad_()
    cfg = _settings(alpha=alpha, kappa=kappa, pool_min_tokens=1, pool_max_tokens=2, pool_mass=0.1)
    direct_loss, _ = smo_explore_negative_loss(
        direct, direct.detach(), torch.tensor([[0]]), torch.ones(1, 1),
        torch.ones(1), cfg, gate=torch.ones(1, 1),
    )
    direct_loss.backward()
    corrected = raw.clone().requires_grad_()
    p = corrected.softmax(-1)[0]
    coefficient = (alpha * p**alpha * (1-p) / (1-p**alpha)).detach()
    pool = _oracle_pool(raw, raw, 0, cfg)
    # Normalize over ALL unsampled logits; pool-only normalization is wrong.
    log_s = corrected[pool] - corrected[1:].logsumexp(0)
    correction = (-math.log(len(pool)) - log_s.mean()) if kappa == 0 else (
        torch.logsumexp(-kappa * log_s, 0) - (1+kappa) * math.log(len(pool))) / kappa
    equivalent = -torch.log1p(-p**alpha) + coefficient * correction
    equivalent.backward()
    assert torch.allclose(direct.grad.flatten(), corrected.grad, atol=1e-12, rtol=1e-10)


@pytest.mark.parametrize("kappa", [0.0, 1e-9, 1.0, 3.0])
def test_frozen_potential_passes_finite_difference_gradcheck(kappa):
    # Full loss gradcheck would differentiate the recomputed detached c(p),
    # which is intentionally not part of this per-step surrogate derivative.
    labels = torch.tensor([0.3, 0.7], dtype=torch.float64, requires_grad=True)
    candidates = torch.tensor([[0.2, 1.4, -0.7], [-0.1, 2.0, -1.5]], dtype=torch.float64, requires_grad=True)
    valid = torch.tensor([[True, True, False], [True, True, True]])
    coefficient = torch.tensor([0.25, 0.18], dtype=torch.float64)
    assert torch.autograd.gradcheck(lambda y, c: coefficient * _inverse_margin(y, c, valid, kappa),
                                    (labels, candidates), eps=1e-6, atol=2e-8, rtol=2e-6)


def test_reference_union_deduplicates_and_rescues_base_alternatives():
    policy = torch.tensor([[4.0, 3.0, 2.0, -1.0, -2.0]], dtype=torch.float64)
    reference = torch.tensor([[4.0, -2.0, 2.0, 3.0, -1.0]], dtype=torch.float64)
    cfg = _settings(pool_min_tokens=3, pool_max_tokens=3)
    indices, valid = _candidate_pool(policy, reference, torch.tensor([0]), cfg)
    assert sorted(indices[valid].tolist()) == [1, 2, 3]
    assert indices[valid].unique().numel() == int(valid.sum())


def test_pool_fallback_keeps_best_alternative_when_both_prefixes_are_only_sampled():
    logits = torch.tensor([[[10.0, 1.0, -2.0]]], dtype=torch.float64, requires_grad=True)
    loss, info = _loss(logits, pool_mass=0.1, pool_min_tokens=1, pool_max_tokens=2)
    loss.backward()
    assert info["pool_size_mean"] == 1
    assert logits.grad[0, 0, 1] == -logits.grad[0, 0, 0]
    assert logits.grad[0, 0, 2] == 0


def test_original_rollout_token_divisors_and_detached_weights_gate():
    base = torch.tensor([[[0.25, 0.75]] * 3, [[0.81, 0.19]] * 3], dtype=torch.float64)
    logits = base.log().requires_grad_()
    mask = torch.tensor([[1.0, 1.0, 1.0], [1.0, 1.0, 0.0]])
    gate = torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], requires_grad=True)
    weights = torch.tensor([1.0, 3.0], requires_grad=True)
    loss, info = _loss(logits, mask=mask, gate=gate, weights=weights)
    expected = (0.375 * math.log(0.25/0.75)/3 + 3 * 0.855 * math.log(0.81/0.19)/2) / 4
    assert float(loss.detach()) == pytest.approx(expected)
    loss.backward()
    assert logits.grad[0, 0, 0] == pytest.approx(0.375/3/4)
    assert logits.grad[1, 0, 0] == pytest.approx(3*0.855/2/4)
    assert torch.count_nonzero(logits.grad[gate == 0]) == 0
    assert gate.grad is None and weights.grad is None
    assert info["selected_fraction"] == pytest.approx(2/5)


@pytest.mark.parametrize("empty_kind", ["gate", "mask", "weights", "sequence"])
def test_empty_selection_returns_connected_finite_zero(empty_kind):
    length = 0 if empty_kind == "sequence" else 3
    logits = torch.zeros(2, length, 4, dtype=torch.float64, requires_grad=True)
    mask = torch.zeros(2, length) if empty_kind == "mask" else torch.ones(2, length)
    gate = torch.zeros(2, length) if empty_kind in ("mask", "gate") else mask.clone()
    weights = torch.zeros(2) if empty_kind == "weights" else torch.ones(2)
    loss, info = _loss(logits, gate=gate, mask=mask, weights=weights, chunk_size=2)
    loss.backward()
    assert float(loss) == 0
    assert torch.count_nonzero(logits.grad) == 0
    assert all(math.isfinite(x) for x in info.values() if isinstance(x, (int, float)))


def test_top20_gate_selects_only_highest_entropy_and_vetoes_high_confidence():
    probabilities = torch.tensor([[[.99, .005, .005], [.4, .3, .3], [.8, .1, .1],
                                    [.7, .2, .1], [.9, .08, .02]]], dtype=torch.float64)
    logits = probabilities.log().requires_grad_()
    labels = torch.zeros(1, 5, dtype=torch.long)
    settings = _settings()
    gate, _ = build_selective_gate(logits, labels, torch.ones(1, 5), smo_explore_gate_settings(settings))
    assert gate.tolist() == [[0, 1, 0, 0, 0]]
    loss, _ = _loss(logits, gate=gate)
    loss.backward()
    assert torch.count_nonzero(logits.grad[gate == 0]) == 0
    assert logits.grad[0, 1, 0] == pytest.approx((math.sqrt(.4)+.4)/2/5)


def test_checkpoint_chunk_sizes_preserve_loss_gradient_and_statistics():
    raw = torch.arange(2*7*9, dtype=torch.float64).reshape(2, 7, 9).sin()
    ref = (raw * 1.7).cos()
    gate = torch.tensor([[1, 0, 0, 1, 0, 0, 0], [0, 1, 0, 1, 0, 1, 0]])
    results = []
    for chunk_size in (1, 3, 20):
        logits = raw.clone().requires_grad_()
        loss, info = _loss(logits, reference=ref, gate=gate, chunk_size=chunk_size,
                           pool_min_tokens=2, pool_max_tokens=4, weights=torch.tensor([1., 2.]))
        loss.backward()
        results.append((float(loss), logits.grad, info))
    for loss, grad, info in results[1:]:
        assert loss == pytest.approx(results[0][0], abs=1e-12)
        assert torch.allclose(grad, results[0][1], atol=1e-12, rtol=1e-10)
        for field in ("pool_size_mean", "destination_entropy_mean", "sampled_scale_mean_selected"):
            assert info[field] == pytest.approx(results[0][2][field], abs=1e-12)


def test_disabling_statistics_does_not_change_gradient():
    logits = torch.tensor([[[0., 1., 2.], [2., 1., 0.]]], dtype=torch.float64, requires_grad=True)
    args = (logits, logits.detach(), torch.zeros(1, 2, dtype=torch.long), torch.ones(1, 2), torch.ones(1), _settings())
    expected, _ = smo_explore_negative_loss(*args, gate=torch.ones(1, 2))
    gradient = torch.autograd.grad(expected, logits)[0]
    actual, info = smo_explore_negative_loss(*args, gate=torch.ones(1, 2), collect_stats=False)
    assert float(actual) == pytest.approx(float(expected))
    assert torch.allclose(torch.autograd.grad(actual, logits)[0], gradient)
    assert "pool_size_mean" not in info


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
@pytest.mark.parametrize("alpha", [0.5, 1.0, 2.0])
def test_extreme_logits_have_finite_unclipped_sampled_gradient(dtype, alpha):
    logits = torch.tensor([[[10000., -10000., 0.], [-10000., 10000., 0.]]], dtype=dtype, requires_grad=True)
    loss, _ = _loss(logits, alpha=alpha)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(logits.grad).all()
    assert logits.grad[0, 0, 0] == 0.5  # c(p -> 1)=1, divided by original N=2.
    assert logits.grad[0, 1, 0] == 0


def test_scale_is_recomputed_from_current_policy_each_evaluation():
    observed = []
    for sampled_p in (.01, .25):
        logits = torch.tensor([[[sampled_p, (1-sampled_p)*.7, (1-sampled_p)*.3]]], dtype=torch.float64).log().requires_grad_()
        loss, _ = _loss(logits)
        observed.append(float(torch.autograd.grad(loss, logits)[0][0, 0, 0]))
    assert observed == pytest.approx([.055, .375])


@pytest.mark.parametrize("shift", [-1e5, 1e5])
@pytest.mark.parametrize("kappa", [0.0, 1e-9, 1.0])
def test_translation_invariance(shift, kappa):
    raw = torch.tensor([[[.4, 2., -.9, -1.3]]], dtype=torch.float64)
    outcomes = []
    for offset in (0., shift):
        logits = (raw+offset).requires_grad_()
        loss, _ = _loss(logits, kappa=kappa)
        outcomes.append((float(loss), torch.autograd.grad(loss, logits)[0]))
    assert outcomes[1][0] == pytest.approx(outcomes[0][0], abs=1e-10)
    assert torch.allclose(outcomes[1][1], outcomes[0][1], atol=1e-10, rtol=1e-10)


def test_parser_defaults_round_trip_and_gate_bridge():
    parsed = _settings()
    assert parsed == parse_smo_explore_settings(parsed)
    assert parsed["variant"] == "smo_explore" and parsed["alpha"] == .5 and parsed["kappa"] == 1.
    assert parsed["gate"] == {"mode": "entropy_percentile", "max_token_prob": .95, "seed": 1000, "top_fraction": .2}
    assert "prob_clip" not in parsed
    assert smo_explore_gate_settings(parsed)["gate"] == parsed["gate"]
    assert _settings(gate={}) == parsed


@pytest.mark.parametrize("overrides", [
    {"variant": "selective_smo"}, {"alpha": 0}, {"alpha": float("nan")},
    {"kappa": -1}, {"kappa": True}, {"kappa": float("inf")},
    {"pool_mass": 0}, {"pool_mass": 1.01}, {"pool_min_tokens": 0},
    {"pool_min_tokens": 5, "pool_max_tokens": 4}, {"pool_max_tokens": 1},
    {"pool_max_tokens": 3.5}, {"prob_clip": 1e-6}, {"unknown": 1},
    {"chunk_size": 0}, {"mask": "answer"}, {"weight_scheme": "length"},
    {"gate": {"mode": "entropy_percentile", "top_fraction": 0}},
])
def test_parser_rejects_invalid_or_unused_settings(overrides):
    with pytest.raises(ValueError):
        _settings(**overrides)


def test_reference_shape_and_gate_outside_mask_are_rejected():
    logits = torch.zeros(1, 2, 3, requires_grad=True)
    with pytest.raises(ValueError, match="same shape"):
        _loss(logits, reference=torch.zeros(1, 1, 3))
    with pytest.raises(ValueError, match="outside"):
        _loss(logits, mask=torch.tensor([[1., 0.]]), gate=torch.ones(1, 2))
    with pytest.raises(ValueError, match="binary"):
        _loss(logits, gate=torch.tensor([[.5, 0.]]))


@pytest.mark.parametrize("which", ["policy", "reference"])
def test_nonfinite_selected_logits_fail_clearly(which):
    logits = torch.zeros(1, 2, 3, requires_grad=True)
    reference = torch.zeros_like(logits)
    with torch.no_grad():
        (logits if which == "policy" else reference)[0, 0, 1] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        _loss(logits, reference=reference)
