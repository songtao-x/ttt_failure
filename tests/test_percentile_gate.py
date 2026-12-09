"""Exact-count entropy ranking with a sampled-token confidence veto."""

import math

import pytest
import torch

from ttt.ttt.selective_loss import (
    build_selective_gate,
    parse_selective_settings,
    selective_negative_loss,
)


def settings(**gate):
    return parse_selective_settings({
        "variant": "selective_smo", "alpha": 0.5,
        "gate": {"mode": "entropy_percentile", **gate},
    })


def test_percentile_default_is_opt_in_and_preserves_old_normalized_settings():
    previous = parse_selective_settings({})
    assert previous["gate"] == {
        "mode": "entropy", "entropy_threshold": 1.0,
        "max_token_prob": 0.95, "seed": 1000,
    }
    new = settings()
    assert new["gate"] == {
        "mode": "entropy_percentile", "max_token_prob": 0.95,
        "seed": 1000, "top_fraction": 0.20,
    }
    assert parse_selective_settings(new) == new


@pytest.mark.parametrize("fraction", [0, -0.1, 1.01, float("nan"), float("inf"), True, "0.2", None])
def test_percentile_rejects_invalid_fractions(fraction):
    with pytest.raises(ValueError, match="top_fraction"):
        settings(top_fraction=fraction)


def test_top_fraction_is_not_silently_accepted_for_old_modes():
    with pytest.raises(ValueError, match="only used by entropy_percentile"):
        parse_selective_settings({"gate": {"mode": "entropy", "top_fraction": 0.2}})


def test_per_rollout_budget_uses_only_generated_tokens_and_never_forces_one():
    logits = torch.zeros(3, 10, 3, dtype=torch.float64, requires_grad=True)
    labels = torch.zeros(3, 10, dtype=torch.long)
    mask = torch.tensor([
        [0, 0, 1, 1, 1, 1, 1, 1, 1, 1],  # Eight generated: budget one.
        [1, 1, 1, 1, 1, 1, 1, 1, 1, 1],  # Ten generated: budget two.
        [0, 1, 1, 0, 1, 1, 0, 0, 0, 0],  # Four generated: budget zero.
    ])
    gate, info = build_selective_gate(logits, labels, mask, settings())
    assert gate.sum(dim=1).tolist() == [1.0, 2.0, 0.0]
    assert torch.equal(gate[0].nonzero().flatten(), torch.tensor([2]))
    assert torch.equal(gate[1].nonzero().flatten(), torch.tensor([0, 1]))
    assert torch.count_nonzero(gate[mask == 0]) == 0
    assert info["num_generated_tokens"] == 22
    assert info["num_selected_tokens"] == 3
    assert info["selected_fraction"] == pytest.approx(3 / 22)
    assert info["num_rollouts_with_selection"] == 2
    assert info["entropy_cutoff_min"] == pytest.approx(math.log(3))


def test_confidence_veto_can_reduce_budget_to_one_or_zero():
    probabilities = torch.tensor([0.99, 0.01], dtype=torch.float64).repeat(2, 10, 1)
    probabilities[0, 7] = torch.tensor([0.5, 0.5], dtype=torch.float64)
    logits = probabilities.log().requires_grad_()
    gate, info = build_selective_gate(logits, torch.zeros(2, 10, dtype=torch.long),
                                      torch.ones(2, 10), settings())
    assert gate.sum(dim=1).tolist() == [1.0, 0.0]
    assert gate[0, 7] == 1
    assert info["num_eligible_tokens"] == 1
    assert info["eligible_fraction"] == pytest.approx(1 / 20)
    assert info["entropy_cutoff_mean"] == pytest.approx(math.log(2))


def test_binary_decision_is_selected_without_an_absolute_entropy_floor():
    probabilities = torch.tensor([[[0.5, 0.5], [0.7, 0.3], [0.8, 0.2],
                                   [0.6, 0.4], [0.9, 0.1]]], dtype=torch.float64)
    logits = probabilities.log()
    labels, mask = torch.zeros(1, 5, dtype=torch.long), torch.ones(1, 5)
    # Keeping a former absolute threshold in a switched input config must not
    # silently turn the percentile gate into a floor-plus-percentile rule.
    cfg = settings(entropy_threshold=1000.0)
    assert "entropy_threshold" not in cfg["gate"]
    gate, info = build_selective_gate(logits, labels, mask, cfg)
    assert torch.equal(gate, torch.tensor([[1, 0, 0, 0, 0]], dtype=torch.float64))
    assert info["entropy_mean_selected"] == pytest.approx(math.log(2))
    old_settings = parse_selective_settings({"gate": {"mode": "entropy", "entropy_threshold": 1.0}})
    old_gate, _ = build_selective_gate(logits, labels, mask, old_settings)
    assert old_gate.sum() == 0


def test_ranking_uses_full_entropy_rather_than_low_sampled_probability():
    probabilities = torch.tensor([[
        [0.001, 0.997, 0.001, 0.001],  # Rarest sample, nearly deterministic context.
        [0.25, 0.25, 0.25, 0.25],     # Highest full entropy.
        [0.1, 0.898, 0.001, 0.001],
        [0.1, 0.3, 0.3, 0.3],
        [0.4, 0.2, 0.2, 0.2],
    ]], dtype=torch.float64)
    gate, _ = build_selective_gate(probabilities.log(), torch.zeros(1, 5, dtype=torch.long),
                                  torch.ones(1, 5), settings())
    assert torch.equal(gate, torch.tensor([[0, 1, 0, 0, 0]], dtype=torch.float64))


def test_exact_entropy_ties_prefer_earlier_eligible_position():
    probabilities = torch.full((1, 10, 3), 1 / 3, dtype=torch.float64)
    probabilities[0, 0] = torch.tensor([0.99, 0.005, 0.005], dtype=torch.float64)
    gate, info = build_selective_gate(probabilities.log(), torch.zeros(1, 10, dtype=torch.long),
                                     torch.ones(1, 10), settings())
    assert torch.equal(gate.nonzero(), torch.tensor([[0, 1], [0, 2]]))
    assert info["num_selected_tokens"] == 2  # A threshold comparison would select all nine ties.


def test_decimal_fraction_budget_is_exact_at_an_integral_boundary():
    logits = torch.zeros(1, 50, 2, dtype=torch.float64)
    gate, _ = build_selective_gate(logits, torch.zeros(1, 50, dtype=torch.long),
                                  torch.ones(1, 50), settings(top_fraction=0.58))
    assert int(gate.sum()) == 29


def test_fraction_one_selects_all_and_only_confidence_eligible_generated_tokens():
    probabilities = torch.tensor([[[0.96, 0.04], [0.5, 0.5], [0.2, 0.8], [0.5, 0.5]]], dtype=torch.float64)
    mask = torch.tensor([[1, 1, 1, 0]])
    gate, _ = build_selective_gate(probabilities.log(), torch.zeros(1, 4, dtype=torch.long),
                                  mask, settings(top_fraction=1.0))
    assert torch.equal(gate, torch.tensor([[0, 1, 1, 0]], dtype=torch.float64))


def test_percentile_is_seed_free_rng_preserving_detached_and_microbatch_independent(monkeypatch):
    logits = torch.arange(90, dtype=torch.float64).reshape(3, 10, 3).sin().requires_grad_()
    labels = torch.zeros(3, 10, dtype=torch.long)
    mask = torch.ones(3, 10)
    mask[0, :3] = 0
    mask[2, 5:] = 0
    before = torch.random.get_rng_state().clone()

    def forbidden(*args, **kwargs):
        raise AssertionError("percentile selection must not construct or consume a random generator")

    monkeypatch.setattr(torch, "Generator", forbidden)
    monkeypatch.setattr(torch, "randperm", forbidden)
    cfg = settings(seed=1)
    cfg["chunk_size"] = 4
    full, _ = build_selective_gate(logits, labels, mask, cfg, seed=11)
    separate = []
    for row in range(3):
        row_cfg = settings(seed=200 + row)
        row_cfg["chunk_size"] = 1
        gate, _ = build_selective_gate(logits[row:row + 1], labels[row:row + 1],
                                      mask[row:row + 1], row_cfg, seed=1000 + row)
        separate.append(gate)
    assert torch.equal(full, torch.cat(separate))
    assert torch.equal(torch.random.get_rng_state(), before)
    assert not full.requires_grad and full.grad_fn is None


def test_percentile_smo_preserves_original_divisor_and_zeroes_protected_direct_gradients():
    logits = torch.zeros(1, 10, 4, dtype=torch.float64, requires_grad=True)
    loss, info = selective_negative_loss(logits, torch.zeros(1, 10, dtype=torch.long),
                                         torch.ones(1, 10), torch.ones(1), settings())
    loss.backward()
    assert float(loss.detach()) == pytest.approx(2 * -math.log(1 - math.sqrt(0.25)) / 10)
    assert info["selected_fraction"] == 0.2
    assert torch.allclose(logits.grad[0, :2, 0], torch.full((2,), 0.0375, dtype=torch.float64))
    assert torch.count_nonzero(logits.grad[0, 2:]) == 0


@pytest.mark.parametrize("length,generated,probability", [(0, 0, 0.5), (10, 0, 0.5), (4, 4, 0.5), (10, 10, 0.99)])
def test_zero_budget_or_no_eligibility_returns_finite_zero_loss_and_gradients(length, generated, probability):
    probabilities = torch.tensor([probability, 1 - probability], dtype=torch.float64).repeat(1, length, 1)
    logits = probabilities.log().requires_grad_()
    mask = torch.zeros(1, length)
    mask[:, :generated] = 1
    loss, info = selective_negative_loss(logits, torch.zeros(1, length, dtype=torch.long),
                                         mask, torch.ones(1), settings())
    loss.backward()
    assert float(loss.detach()) == 0
    assert torch.count_nonzero(logits.grad) == 0
    assert info["num_selected_tokens"] == 0
    assert info["num_rollouts_with_selection"] == 0
    assert all(math.isfinite(value) for value in info.values() if isinstance(value, (int, float)))


def test_supplied_frozen_percentile_gate_retains_cutoff_diagnostics():
    logits = torch.zeros(1, 10, 3, dtype=torch.float64, requires_grad=True)
    labels, mask = torch.zeros(1, 10, dtype=torch.long), torch.ones(1, 10)
    cfg = settings()
    gate, expected = build_selective_gate(logits, labels, mask, cfg)
    loss, observed = selective_negative_loss(logits, labels, mask, torch.ones(1), cfg, gate=gate)
    loss.backward()
    for key in ("num_selected_tokens", "num_eligible_tokens", "entropy_cutoff_mean", "top_fraction"):
        assert observed[key] == pytest.approx(expected[key])
    assert torch.count_nonzero(logits.grad[gate == 0]) == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_tie_breaking_matches_cpu_and_does_not_change_cuda_rng():
    logits = torch.zeros(1, 10, 3, dtype=torch.float64)
    labels, mask = torch.zeros(1, 10, dtype=torch.long), torch.ones(1, 10)
    cpu_gate, _ = build_selective_gate(logits, labels, mask, settings())
    state = torch.cuda.get_rng_state().clone()
    gpu_gate, _ = build_selective_gate(logits.cuda(), labels.cuda(), mask.cuda(), settings())
    assert torch.equal(gpu_gate.cpu(), cpu_gate)
    assert torch.equal(torch.cuda.get_rng_state(), state)
