import math

import pytest
import torch

from ttt.ttt.selective_loss import (
    build_selective_gate,
    parse_selective_settings,
    selective_kl_loss,
    selective_negative_loss,
)


def _settings(variant="selective_bounded", alpha=0.5, mode="all", **gate):
    return parse_selective_settings({"variant": variant, "alpha": alpha, "gate": {"mode": mode, **gate}})


def _from_probabilities(probabilities):
    return torch.tensor(probabilities, dtype=torch.float64).log().requires_grad_()


@pytest.mark.parametrize("variant", ["selective_bounded", "selective_smo"])
@pytest.mark.parametrize("alpha", [0.5, 1.0, 2.0])
def test_selected_logit_gradients_match_analytic_formula(variant, alpha):
    logits = _from_probabilities([[[0.6, 0.3, 0.1]]])
    loss, _ = selective_negative_loss(logits, torch.tensor([[0]]), torch.ones(1, 1), torch.ones(1), _settings(variant, alpha))
    loss.backward()
    coefficient = alpha * 0.6**alpha
    if variant == "selective_smo":
        coefficient /= 1 - 0.6**alpha
    expected = coefficient * torch.tensor([0.4, -0.3, -0.1], dtype=torch.float64)
    assert torch.allclose(logits.grad[0, 0], expected, atol=1e-12, rtol=1e-10)


def test_bounded_loss_attenuates_confident_token_gradient():
    gradients = {}
    for variant in ("selective_bounded", "selective_smo"):
        logits = _from_probabilities([[[0.999, 0.001]]])
        loss, _ = selective_negative_loss(logits, torch.tensor([[0]]), torch.ones(1, 1), torch.ones(1), _settings(variant))
        loss.backward()
        gradients[variant] = float(logits.grad[0, 0, 0])
    assert gradients["selective_bounded"] < 0.001
    assert gradients["selective_smo"] > 0.99


def test_gate_uses_full_entropy_not_sampled_surprisal():
    # The sampled token has identical p=0.1 (and surprisal) at both positions.
    logits = _from_probabilities([[[0.1, 0.898, 0.001, 0.001], [0.1, 0.3, 0.3, 0.3]]])
    gate, info = build_selective_gate(logits, torch.tensor([[0, 0]]), torch.ones(1, 2), _settings(mode="entropy", entropy_threshold=1.0))
    assert torch.equal(gate, torch.tensor([[0.0, 1.0]], dtype=torch.float64))
    assert not gate.requires_grad
    assert info["num_selected_tokens"] == 1
    assert info["entropy_mean_selected"] > info["entropy_mean_protected"]
    assert info["p_y_mean_selected"] == pytest.approx(info["p_y_mean_protected"])


def test_entropy_gate_also_applies_confidence_cutoff_and_generated_mask():
    logits = _from_probabilities([[[0.96, 0.02, 0.02], [0.4, 0.3, 0.3], [0.4, 0.3, 0.3]]])
    gate, info = build_selective_gate(logits, torch.tensor([[0, 0, 0]]), torch.tensor([[1, 1, 0]]),
                                     _settings(mode="entropy", entropy_threshold=0.0, max_token_prob=0.95))
    assert torch.equal(gate, torch.tensor([[0.0, 1.0, 0.0]], dtype=torch.float64))
    assert info["num_generated_tokens"] == 2


def test_confidence_gate_ignores_entropy_threshold():
    logits = _from_probabilities([[[0.8, 0.2], [0.2, 0.8]]])
    gate, _ = build_selective_gate(logits, torch.tensor([[0, 0]]), torch.ones(1, 2),
                                  _settings(mode="confidence", entropy_threshold=100.0, max_token_prob=0.5))
    assert torch.equal(gate, torch.tensor([[0.0, 1.0]], dtype=torch.float64))


def test_loss_preserves_original_generated_denominator_and_rollout_weights():
    logits = _from_probabilities([[[0.25, 0.75], [0.25, 0.75], [0.25, 0.75]],
                                 [[0.81, 0.19], [0.81, 0.19], [0.81, 0.19]]])
    mask = torch.tensor([[1.0, 1.0, 1.0], [1.0, 1.0, 0.0]])
    gate = torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    loss, info = selective_negative_loss(logits, torch.zeros(2, 3, dtype=torch.long), mask, torch.tensor([1.0, 3.0]), _settings(), gate=gate)
    assert float(loss) == pytest.approx((0.5 / 3 + 3 * 0.9 / 2) / 4)
    assert info["selected_fraction"] == pytest.approx(2 / 5)
    loss.backward()
    assert torch.count_nonzero(logits.grad[gate == 0]) == 0


@pytest.mark.parametrize("empty_kind", ["gate", "mask", "weights", "sequence"])
@pytest.mark.parametrize("variant", ["selective_bounded", "selective_smo"])
def test_empty_selections_produce_finite_connected_zero(empty_kind, variant):
    length = 0 if empty_kind == "sequence" else 3
    logits = torch.zeros(1, length, 4, dtype=torch.float64, requires_grad=True)
    mask = torch.zeros(1, length) if empty_kind == "mask" else torch.ones(1, length)
    weights = torch.zeros(1) if empty_kind == "weights" else torch.ones(1)
    gate = torch.zeros(1, length) if empty_kind in ("gate", "mask") else mask.clone()
    loss, info = selective_negative_loss(logits, torch.zeros(1, length, dtype=torch.long), mask, weights, _settings(variant), gate=gate)
    loss.backward()
    assert float(loss) == 0
    assert torch.count_nonzero(logits.grad) == 0
    assert all(math.isfinite(value) for value in info.values() if isinstance(value, (float, int)))


def test_external_gate_is_frozen_and_is_not_rebuilt(monkeypatch):
    logits = _from_probabilities([[[0.99, 0.01], [0.4, 0.6]]])
    gate = torch.tensor([[1.0, 0.0]], requires_grad=True)

    def fail_rebuild(*args, **kwargs):
        raise AssertionError("supplied pre-update gate must be reused")

    monkeypatch.setattr("ttt.ttt.selective_loss.build_selective_gate", fail_rebuild)
    loss, _ = selective_negative_loss(logits, torch.tensor([[0, 0]]), torch.ones(1, 2), torch.ones(1),
                                      _settings(mode="entropy", entropy_threshold=100.0), gate=gate)
    loss.backward()
    assert gate.grad is None
    assert logits.grad[0, 0, 0] > 0
    assert torch.count_nonzero(logits.grad[0, 1]) == 0


def test_implicit_gate_is_built_once_and_never_during_checkpoint_backward(monkeypatch):
    import ttt.ttt.selective_loss as module

    original = module.build_selective_gate
    calls = []

    def tracked(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(module, "build_selective_gate", tracked)
    logits = torch.zeros(1, 5, 4, dtype=torch.float64, requires_grad=True)
    settings = _settings()
    settings["chunk_size"] = 2
    loss, _ = selective_negative_loss(logits, torch.zeros(1, 5, dtype=torch.long), torch.ones(1, 5), torch.ones(1), settings)
    loss.backward()
    assert len(calls) == 1


def test_supplied_gate_can_skip_duplicate_vocab_statistics(monkeypatch):
    logits = _from_probabilities([[[0.4, 0.6], [0.7, 0.3]]])
    gate = torch.tensor([[1.0, 0.0]])
    inputs = (logits, torch.tensor([[0, 0]]), torch.ones(1, 2), torch.ones(1), _settings())
    expected, _ = selective_negative_loss(*inputs, gate=gate)
    expected_gradient = torch.autograd.grad(expected, logits)[0]

    def fail_statistics(*args, **kwargs):
        raise AssertionError("statistics pass should be skipped for an existing gate")

    monkeypatch.setattr("ttt.ttt.selective_loss._token_statistics", fail_statistics)
    loss, info = selective_negative_loss(*inputs, gate=gate, collect_gate_stats=False)
    gradient = torch.autograd.grad(loss, logits)[0]
    assert float(loss) == pytest.approx(float(expected))
    assert torch.allclose(gradient, expected_gradient, atol=1e-12, rtol=1e-10)
    assert info["num_selected_tokens"] == 1
    assert "entropy_mean_generated" not in info


def test_random_gate_matches_per_rollout_counts_is_reproducible_and_keeps_rng():
    logits = torch.tensor([[[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 0.0, 0.0], [10.0, 0.0, 0.0]],
                           [[10.0, 0.0, 0.0], [0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
                           [[10.0, 0.0, 0.0], [10.0, 0.0, 0.0], [10.0, 0.0, 0.0], [10.0, 0.0, 0.0]]], dtype=torch.float64)
    labels = torch.zeros(3, 4, dtype=torch.long)
    mask = torch.tensor([[1, 1, 1, 1], [1, 1, 1, 0], [1, 1, 1, 1]])
    expected, _ = build_selective_gate(logits, labels, mask, _settings(mode="entropy"))
    state = torch.random.get_rng_state().clone()
    gate, _ = build_selective_gate(logits, labels, mask, _settings(mode="random_matched"), seed=27)
    repeated, _ = build_selective_gate(logits, labels, mask, _settings(mode="random_matched"), seed=27)
    assert torch.equal(torch.random.get_rng_state(), state)
    assert torch.equal(gate, repeated)
    assert torch.equal(gate.sum(dim=1), expected.sum(dim=1))
    assert torch.count_nonzero(gate[mask == 0]) == 0
    assert gate[2].sum() == 0  # No forced minimum selection.


@pytest.mark.parametrize("variant", ["selective_bounded", "selective_smo"])
def test_chunk_sizes_preserve_loss_gradient_and_gate(variant):
    base = torch.arange(42, dtype=torch.float64).reshape(2, 7, 3).sin()
    outputs = []
    for size in (1, 3, 20):
        logits = base.clone().requires_grad_()
        settings = _settings(variant, mode="entropy", entropy_threshold=0.8)
        settings["chunk_size"] = size
        loss, info = selective_negative_loss(logits, torch.zeros(2, 7, dtype=torch.long), torch.ones(2, 7), torch.tensor([1.0, 2.0]), settings)
        loss.backward()
        outputs.append((loss.detach(), logits.grad, info))
    for loss, gradient, info in outputs[1:]:
        assert torch.allclose(loss, outputs[0][0], atol=1e-12, rtol=1e-10)
        assert torch.allclose(gradient, outputs[0][1], atol=1e-12, rtol=1e-10)
        assert info["num_selected_tokens"] == outputs[0][2]["num_selected_tokens"]


@pytest.mark.parametrize("variant", ["selective_bounded", "selective_smo"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_low_precision_extreme_logits_have_finite_loss_and_gradients(variant, dtype):
    logits = torch.tensor([[[10000.0, -10000.0, 0.0], [-10000.0, 10000.0, 0.0]]], dtype=dtype, requires_grad=True)
    settings = _settings(variant)
    settings["prob_clip"] = 1e-12
    loss, info = selective_negative_loss(logits, torch.tensor([[0, 0]]), torch.ones(1, 2), torch.ones(1), settings)
    loss.backward()
    assert loss.dtype == torch.float32
    assert torch.isfinite(loss)
    assert torch.isfinite(logits.grad).all()
    assert math.isfinite(info["entropy_mean_generated"])


def test_bfloat16_gate_matches_float32_distribution_before_entropy_computation():
    logits = torch.tensor([[[2.0, 1.0, -0.5], [0.0, 0.0, 0.0]]], dtype=torch.bfloat16)
    labels = torch.tensor([[0, 0]])
    settings = _settings(mode="entropy", entropy_threshold=0.8)
    gate, info = build_selective_gate(logits, labels, torch.ones(1, 2), settings)
    expected_gate, expected_info = build_selective_gate(logits.float(), labels, torch.ones(1, 2), settings)
    assert torch.equal(gate, expected_gate)
    assert info == expected_info


def test_kl_direction_weights_reference_detachment_and_chunk_equivalence():
    base_policy = _from_probabilities([[[0.8, 0.2], [0.4, 0.6]], [[0.3, 0.7], [0.6, 0.4]]]).detach()
    base_reference = _from_probabilities([[[0.5, 0.5], [0.1, 0.9]], [[0.6, 0.4], [0.2, 0.8]]]).detach()
    mask = torch.tensor([[1.0, 1.0], [1.0, 0.0]])
    weights = torch.tensor([1.0, 3.0])
    expected = (base_policy.exp() * (base_policy - base_reference)).sum(-1)
    expected = (expected[0].mean() + 3 * expected[1, 0]) / 4
    gradients = []
    for size in (1, 5):
        policy = base_policy.clone().requires_grad_()
        reference = base_reference.clone().requires_grad_()
        loss, info = selective_kl_loss(policy, reference, mask, weights, chunk_size=size)
        loss.backward()
        assert float(loss) == pytest.approx(float(expected), abs=1e-12)
        assert reference.grad is None
        assert torch.count_nonzero(policy.grad[mask == 0]) == 0
        assert info["num_generated_tokens"] == 3
        gradients.append(policy.grad)
    assert torch.allclose(gradients[0], gradients[1], atol=1e-12, rtol=1e-10)


def test_kl_zero_mask_and_identical_policy_have_zero_gradient():
    for mask in (torch.zeros(1, 2), torch.ones(1, 2)):
        policy = torch.tensor([[[2.0, -1.0], [0.5, 0.0]]], dtype=torch.float64, requires_grad=True)
        loss, _ = selective_kl_loss(policy, policy.detach().clone(), mask, torch.ones(1), chunk_size=1)
        loss.backward()
        assert float(loss) == 0
        assert torch.allclose(policy.grad, torch.zeros_like(policy), atol=1e-15)


def test_kl_bfloat16_extremes_are_finite():
    policy = torch.tensor([[[10000.0, -10000.0], [-10000.0, 10000.0]]], dtype=torch.bfloat16, requires_grad=True)
    loss, _ = selective_kl_loss(policy, -policy.detach(), torch.ones(1, 2), torch.ones(1), chunk_size=1)
    loss.backward()
    assert loss.dtype == torch.float32
    assert torch.isfinite(loss)
    assert torch.isfinite(policy.grad).all()


@pytest.mark.parametrize("override", [
    {"variant": "typo"}, {"alpha": 0}, {"alpha": float("nan")}, {"chunk_size": 0},
    {"chunk_size": 1.5}, {"prob_clip": 0.5}, {"prob_clip": 0}, {"alpah": 0.5},
    {"gate": {"mode": "typo"}}, {"gate": {"entropy_threshold": -1}},
    {"gate": {"entropy_threshold": float("inf")}}, {"gate": {"max_token_prob": 1.1}},
    {"gate": {"seed": -1}}, {"gate": {"seed": True}}, {"gate": {"max_prob": 0.9}},
    {"mask": "post_t_star"}, {"weight_scheme": "entropy"},
])
def test_invalid_settings_are_rejected(override):
    with pytest.raises(ValueError):
        parse_selective_settings(override)


def test_default_settings_and_existing_caller_keys():
    settings = parse_selective_settings({"mask": "all_gen", "weight_scheme": "uniform"})
    assert settings["variant"] == "selective_bounded"
    assert settings["alpha"] == 0.5
    assert settings["chunk_size"] == 128
    assert settings["gate"] == {"mode": "entropy", "entropy_threshold": 1.0, "max_token_prob": 0.95, "seed": 1000}


@pytest.mark.parametrize("bad_input", ["mask", "labels", "weights", "gate", "outside_gate"])
def test_misaligned_or_invalid_inputs_are_rejected(bad_input):
    logits = torch.zeros(1, 2, 3, requires_grad=True)
    labels = torch.zeros(1, 2, dtype=torch.long)
    mask = torch.tensor([[1.0, 0.0]])
    weights = torch.ones(1)
    gate = mask.clone()
    if bad_input == "mask":
        mask[0, 0] = 0.5
    elif bad_input == "labels":
        labels[0, 0] = 3
    elif bad_input == "weights":
        weights[0] = -1
    elif bad_input == "gate":
        gate[0, 0] = 0.5
    else:
        gate[0, 1] = 1
    with pytest.raises(ValueError):
        selective_negative_loss(logits, labels, mask, weights, _settings(), gate=gate)
