"""Query/null alignment and normalized-delta SMO checks; execute under Slurm."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from ttt.ttt.selective_loss import (
    build_selective_gate, parse_selective_settings, selective_negative_loss,
    selected_token_log_probs,
)
from ttt.ttt.selective_update import (
    align_counterfactual_log_probs, build_counterfactual_batch,
    build_selective_batch, selective_kl_update,
)
from test_selective_update import TinyAdapter, CountingSGD


def settings(mode="query_attribution", variant="selective_smo", **kwargs):
    gate = {"mode": mode, "max_token_prob": 1.0}
    if mode.endswith("percentile"):
        gate["top_fraction"] = 0.2
    return parse_selective_settings({"variant": variant, "alpha": 0.5, "gate": gate, **kwargs})


def test_query_gate_selects_only_positive_deltas_with_stable_ties_and_floor_budget():
    logits = torch.zeros(2, 10, 3, dtype=torch.float64, requires_grad=True)
    delta = torch.tensor([[5., 5., 3., 0., -1., -2., -3., -4., -5., -6.],
                          [-1., -2., 2., 0., -1., -2., -3., -4., -5., 100.]],
                         requires_grad=True)
    mask = torch.ones(2, 10)
    mask[1, -1] = 0  # padding cannot consume the budget
    gate, info = build_selective_gate(logits, torch.zeros(2, 10, dtype=torch.long),
                                      mask, settings("query_attribution_percentile"), query_delta=delta)
    assert gate[0].nonzero().flatten().tolist() == [0, 1]
    assert gate[1].nonzero().flatten().tolist() == [2]
    assert not gate.requires_grad
    assert info["num_positive_attribution_tokens"] == 4
    all_gate, _ = build_selective_gate(logits, torch.zeros(2, 10, dtype=torch.long),
                                      mask, settings("query_attribution"), query_delta=delta)
    assert all_gate[0].nonzero().flatten().tolist() == [0, 1, 2]


def test_query_budget_never_fills_nonpositive_and_has_no_forced_minimum():
    logits = torch.zeros(1, 10, 2)
    labels = torch.zeros(1, 10, dtype=torch.long)
    delta = torch.tensor([[1., 0., -1., -1., -1., -1., -1., -1., -1., -1.]])
    gate, _ = build_selective_gate(logits, labels, torch.ones(1, 10), settings("query_attribution_percentile"), query_delta=delta)
    assert gate.sum() == 1
    gate, _ = build_selective_gate(logits[:, :4], labels[:, :4], torch.ones(1, 4),
                                  settings("query_attribution_percentile"), query_delta=delta[:, :4])
    assert gate.sum() == 0


def test_low_probability_percentile_uses_logp_even_under_probability_underflow():
    logits = torch.tensor([[[-2000., 0.], [-1000., 0.], [-1500., 0.], [-900., 0.], [-800., 0.]]])
    gate, _ = build_selective_gate(logits, torch.zeros(1, 5, dtype=torch.long),
                                  torch.ones(1, 5), settings("low_probability_percentile"))
    assert gate.nonzero().tolist() == [[0, 0]]
    assert selected_token_log_probs(logits, torch.zeros(1, 5, dtype=torch.long))[0, 0] == -2000


def test_null_alignment_preserves_completion_labels_and_unequal_padding():
    batch = build_selective_batch([{"token_ids": [4, 5, 6]}, {"token_ids": [7]}],
                                  [1, 2, 3], 9, "cpu")
    null = build_counterfactual_batch(batch, [8], 9, "cpu")
    assert null["input_ids"].tolist() == [[8, 4, 5, 6], [8, 7, 0, 0]]
    assert null["attention_mask"].tolist() == [[1, 1, 1, 1], [1, 1, 0, 0]]
    logp = torch.tensor([[-.1, -.2, -.3], [-.4, -100., -200.]])
    aligned = align_counterfactual_log_probs(batch, null, logp)
    torch.testing.assert_close(aligned, torch.tensor([[0., 0., -.1, -.2, -.3], [0., 0., -.4, 0., 0.]]))
    null["input_ids"][0, 1] = 9
    with pytest.raises(ValueError, match="identical generated labels"):
        align_counterfactual_log_probs(batch, null, logp)


@pytest.mark.parametrize("alpha", [0.5, 1., 2.])
@pytest.mark.parametrize("temperature", [0.5, 1., 2.])
def test_delta_smo_matches_normalized_formula_and_has_only_conditional_gradients(alpha, temperature):
    logits = torch.tensor([[[0.4, -0.2, 0.1], [-0.2, 0.3, 0.5]]], dtype=torch.float64,
                          requires_grad=True)
    null = torch.tensor([[-3., -4.]], dtype=torch.float64, requires_grad=True)
    gate = torch.tensor([[1., 0.]], dtype=torch.float64, requires_grad=True)
    cfg = settings(variant="query_delta_smo", delta_temperature=temperature)
    cfg["alpha"] = alpha
    loss, _ = selective_negative_loss(logits, torch.tensor([[0, 1]]), torch.ones(1, 2),
                                      torch.ones(1), cfg, gate=gate, null_log_probs=null)
    reference_logits = logits.detach().clone().requires_grad_()
    lp = reference_logits.log_softmax(-1)[0, 0, 0]
    r = torch.sigmoid((lp - null.detach()[0, 0]) / temperature)
    expected = -torch.log1p(-r.pow(alpha)) / 2
    expected.backward()
    loss.backward()
    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(logits.grad, reference_logits.grad)
    assert logits.grad[0, 0, 0] > 0
    assert torch.count_nonzero(logits.grad[0, 1]) == 0
    assert null.grad is None and gate.grad is None


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_delta_smo_large_positive_delta_is_finite_with_nonzero_gradient(dtype):
    logits = torch.tensor([[[0., 0.]]], dtype=dtype, requires_grad=True)
    loss, _ = selective_negative_loss(logits, torch.zeros(1, 1, dtype=torch.long),
                                      torch.ones(1, 1), torch.ones(1),
                                      settings(variant="query_delta_smo"), gate=torch.ones(1, 1),
                                      null_log_probs=torch.tensor([[-1000.]], dtype=dtype))
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(logits.grad).all()
    assert loss.item() == pytest.approx(1000., abs=1e-4)
    assert logits.grad[0, 0, 0].item() == pytest.approx(.5)


class ContextAdapter(TinyAdapter):
    def __init__(self):
        super().__init__()
        self.calls = []

    def forward(self, input_ids, attention_mask):
        self.calls.append((self.training, torch.is_grad_enabled(), self.adapter_enabled,
                           input_ids.detach().clone(), attention_mask.detach().clone()))
        output = super().forward(input_ids, attention_mask)
        # Context-sensitive toy: prompt token 2 raises token 1 at every step.
        signal = (input_ids == 2).to(output.logits.dtype).cumsum(dim=1)
        bias = torch.tensor([0., 2., 0.], dtype=output.logits.dtype)
        return SimpleNamespace(logits=output.logits + signal[:, :, None] * bias)


def run_update(model, micro_batch=1, variant="query_delta_smo", null_prompt_ids=None):
    optimizer = CountingSGD([model.lora_shift], lr=.01)
    result = selective_kl_update(
        model, optimizer, [2, 1], [{"token_ids": [1, 1, 1, 1, 1]}, {"token_ids": [1, 1]}],
        max_seq_len=8, micro_batch=micro_batch, max_grad_norm=100., kl_weight=0.,
        settings=settings("query_attribution", variant), device="cpu",
        null_prompt_ids=[0] if null_prompt_ids is None else null_prompt_ids,
    )
    return result, optimizer


@pytest.mark.parametrize("variant", ["selective_smo", "query_delta_smo"])
def test_query_update_scores_both_branches_eval_frozen_and_restores_disabled_dropout(variant):
    model = ContextAdapter()
    result, optimizer = run_update(model, variant=variant)
    assert optimizer.steps == 1 and not result["selective"]["update_skipped"]
    snapshots = [call for call in model.calls if not call[0]]
    assert len(snapshots) == 4
    assert all(not grad and adapter for _, grad, adapter, *_ in snapshots)
    assert all(not dropout and attn == cfg == 0
               for _, dropout, attn, cfg in model.forward_flags)
    assert model.attention_dropout == .6 and model.config.attention_dropout == .4
    assert not model.training
    assert result["selective"]["num_selected_tokens"] == 7


@pytest.mark.parametrize("variant", ["selective_smo", "query_delta_smo"])
def test_query_update_is_microbatch_invariant(variant):
    one, two = ContextAdapter(), ContextAdapter()
    first, _ = run_update(one, 1, variant=variant)
    second, _ = run_update(two, 2, variant=variant)
    torch.testing.assert_close(one.lora_shift, two.lora_shift, rtol=1e-12, atol=1e-12)
    assert first["nl"] == pytest.approx(second["nl"], rel=1e-12)


def test_null_prompt_required_before_optimizer_or_model_activity():
    model = ContextAdapter()
    with pytest.raises(ValueError, match="null_prompt_ids"):
        run_update(model, null_prompt_ids=[])
    assert model.calls == []


def test_longer_null_prompt_truncates_both_branches_identically():
    model = ContextAdapter()
    result, _ = run_update(model, null_prompt_ids=[0] * 5)
    assert result["selective"]["retained_generation_tokens"] == 5
    assert result["selective"]["dropped_generation_tokens"] == 2
    assert all(ids.shape[1] <= 8 for _, _, _, ids, _ in model.calls)


@pytest.mark.parametrize("bad", [{"delta_temperature": 0.}, {"delta_temperature": -1.},
                                  {"delta_temperature": float("nan")}])
def test_delta_settings_reject_invalid_temperature(bad):
    with pytest.raises(ValueError):
        settings(variant="query_delta_smo", **bad)


@pytest.mark.parametrize("variant", ["selective_smo", "query_delta_smo"])
def test_identical_query_and_null_context_produce_zero_gate_no_update(variant):
    model = ContextAdapter()
    before = model.lora_shift.detach().clone()
    result, optimizer = run_update(model, variant=variant, null_prompt_ids=[2, 1])
    assert result["selective"]["num_selected_tokens"] == 0
    assert result["selective"]["update_skipped"] and optimizer.steps == 0
    torch.testing.assert_close(model.lora_shift, before)


@pytest.mark.parametrize("variant", ["selective_smo", "query_delta_smo"])
def test_both_query_losses_select_every_positive_token_without_budget_or_confidence_cap(variant):
    logits = torch.tensor([[[20., -20.], [0., 0.], [0., 0.],
                            [0., 0.], [0., 0.], [0., 0.]]], dtype=torch.float64)
    labels = torch.zeros(1, 6, dtype=torch.long)
    mask = torch.tensor([[1., 1., 1., 1., 0., 1.]])
    delta = torch.tensor([[1., 1e-12, 0., -1., 100., .1]], dtype=torch.float64,
                         requires_grad=True)
    gate, info = build_selective_gate(logits, labels, mask, settings(variant=variant),
                                      query_delta=delta)
    # Three of five generated positions qualify, including an almost-certain
    # token and a tiny positive attribution. Neither is filtered or ranked away.
    assert gate.nonzero().tolist() == [[0, 0], [0, 1], [0, 5]]
    assert info["num_selected_tokens"] == info["num_positive_attribution_tokens"] == 3
    assert not gate.requires_grad
    single, _ = build_selective_gate(logits[:, :1], labels[:, :1], mask[:, :1],
                                     settings(variant=variant), query_delta=delta[:, :1])
    assert single.item() == 1


@pytest.mark.parametrize("variant", ["selective_smo", "query_delta_smo"])
@pytest.mark.parametrize("extra_gate", [{"top_fraction": .2}, {"max_token_prob": .95}])
def test_all_positive_gate_rejects_hidden_percentile_or_confidence_filter(variant, extra_gate):
    with pytest.raises(ValueError, match="top_fraction|max_token_prob"):
        parse_selective_settings({
            "variant": variant,
            "gate": {"mode": "query_attribution", **extra_gate},
        })
