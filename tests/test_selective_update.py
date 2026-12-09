"""Behavioral checks for selective updates; run on a Slurm allocation."""

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from ttt.ttt.selective_update import build_selective_batch, selective_kl_update


class TinyAdapter(torch.nn.Module):
    """Frozen transition logits plus a shared adapter, with HF-style dropout."""

    def __init__(self):
        super().__init__()
        self.base_logits = torch.nn.Parameter(torch.tensor(
            [[4.0, 0.0, -0.5], [0.0, 0.2, -0.1], [-0.4, 0.4, 0.0]],
            dtype=torch.float64,
        ), requires_grad=False)
        self.lora_shift = torch.nn.Parameter(torch.tensor(
            [0.35, -0.2, 0.05], dtype=torch.float64,
        ))
        self.dropout = torch.nn.Dropout(0.75)
        self.attention_dropout = 0.6
        self.config = SimpleNamespace(attention_dropout=0.4)
        self.adapter_enabled = True
        self.forward_flags = []
        self.fail_on_policy = False

    @contextmanager
    def disable_adapter(self):
        previous = self.adapter_enabled
        self.adapter_enabled = False
        try:
            yield
        finally:
            self.adapter_enabled = previous

    def _logits(self, input_ids):
        self.forward_flags.append((
            self.training, self.dropout.training,
            self.attention_dropout, self.config.attention_dropout,
        ))
        logits = self.base_logits[input_ids]
        if self.adapter_enabled:
            if self.fail_on_policy:
                raise RuntimeError("synthetic policy failure")
            # A nonlinear adapter requires checkpoint recomputation in backward.
            adjustment = self.dropout(self.lora_shift).tanh()
            adjustment = F.dropout(
                adjustment, p=self.attention_dropout, training=self.training,
            )
            adjustment = F.dropout(
                adjustment, p=self.config.attention_dropout, training=self.training,
            )
            logits = logits + adjustment
        return logits

    def forward(self, input_ids, attention_mask):
        # Like HF, train mode controls whether checkpointing stays active.
        if self.training:
            logits = checkpoint(self._logits, input_ids, use_reentrant=False)
        else:
            logits = self._logits(input_ids)
        return SimpleNamespace(logits=logits)


class CountingSGD(torch.optim.SGD):
    def __init__(self, parameters, **kwargs):
        super().__init__(parameters, **kwargs)
        self.steps = 0

    def step(self, closure=None):
        self.steps += 1
        return super().step(closure=closure)


def _settings(mode="entropy", **gate_overrides):
    gate = {
        "mode": mode,
        "entropy_threshold": 0.9,
        "max_token_prob": 0.98,
        "seed": 1000,
    }
    gate.update(gate_overrides)
    return {
        "variant": "selective_bounded", "alpha": 0.5,
        "prob_clip": 1e-6, "chunk_size": 2, "gate": gate,
    }


def _update(model, optimizer, failed, settings=None, **overrides):
    kwargs = {
        "max_seq_len": 8, "micro_batch": 1,
        "max_grad_norm": 100.0, "kl_weight": 0.2,
        "device": torch.device("cpu"),
    }
    kwargs.update(overrides)
    return selective_kl_update(
        model, optimizer, [2, 1], failed,
        settings=_settings() if settings is None else settings, **kwargs,
    )


def test_packing_retains_original_prefix_and_first_generated_tokens():
    batch = build_selective_batch(
        [{"token_ids": [2, 3, 4, 5]}, {"token_ids": []}, {"token_ids": [6]}],
        [0, 1], max_seq_len=5, device="cpu",
    )
    assert batch["input_ids"].tolist() == [[0, 1, 2, 3, 4], [0, 1, 6, 0, 0]]
    assert batch["attention_mask"].tolist() == [[1, 1, 1, 1, 1], [1, 1, 1, 0, 0]]
    assert batch["mask"].tolist() == [[0, 0, 1, 1, 1], [0, 0, 1, 0, 0]]
    # The first selected label is predicted from the final prompt position.
    assert batch["mask"][0, 1:].nonzero().flatten().tolist() == [1, 2, 3]
    assert batch["input_ids"][0, 1:][batch["mask"][0, 1:].bool()].tolist() == [2, 3, 4]
    assert batch["rollout_indices"] == [0, 2]
    assert batch["selective"] == {
        "input_rollouts": 3, "retained_rollouts": 2, "empty_rollouts": 1,
        "truncated_rollouts": 1, "original_generation_tokens": 5,
        "retained_generation_tokens": 4, "dropped_generation_tokens": 1,
    }


@pytest.mark.parametrize("prompt,budget", [([], 3), ([0, 1], 2), ([0, 1, 2], 2)])
def test_packing_rejects_context_budgets_that_cannot_preserve_prompt(prompt, budget):
    with pytest.raises(ValueError, match="prompt"):
        build_selective_batch([{"token_ids": [1]}], prompt, budget, "cpu")


@pytest.mark.parametrize("feedback", [
    {"grade": 1}, {"correct": True}, {"is_correct": True},
    {"grade": {"correct": True}}, {"grade": {"score": 1}},
])
def test_successful_rollouts_are_rejected_before_training(feedback):
    model = TinyAdapter()
    optimizer = CountingSGD([model.lora_shift], lr=0.1)
    original = model.lora_shift.detach().clone()
    with pytest.raises(ValueError, match="successful"):
        _update(model, optimizer, [{"token_ids": [1], **feedback}])
    assert optimizer.steps == 0
    assert torch.equal(original, model.lora_shift)


@pytest.mark.parametrize("failed", [[], [{"token_ids": []}, {"token_ids": []}]])
def test_empty_rollouts_are_a_noop_and_leave_model_ready_for_generation(failed):
    model = TinyAdapter()
    optimizer = CountingSGD([model.lora_shift], lr=0.1)
    original = model.lora_shift.detach().clone()
    result = _update(model, optimizer, failed)
    assert result["loss"] == result["nl"] == result["kl"] == 0.0
    assert result["selective"]["empty_rollouts"] == len(failed)
    assert result["selective"]["retained_rollouts"] == 0
    assert result["selective"]["update_skipped"]
    assert optimizer.steps == 0
    assert torch.equal(original, model.lora_shift)
    assert not model.training


def test_zero_gate_without_kl_does_not_apply_existing_optimizer_momentum():
    model = TinyAdapter()
    optimizer = CountingSGD([model.lora_shift], lr=0.1, momentum=0.9)
    failed = [{"token_ids": [0, 1, 2]}]
    _update(model, optimizer, failed, settings=_settings("all"), kl_weight=0.0)
    assert optimizer.steps == 1
    original = model.lora_shift.detach().clone()
    momentum = optimizer.state[model.lora_shift]["momentum_buffer"].clone()
    result = _update(
        model, optimizer, failed,
        settings=_settings(entropy_threshold=1000.0), kl_weight=0.0,
    )
    assert result["selective"]["num_selected_tokens"] == 0
    assert result["selective"]["update_skipped"]
    assert optimizer.steps == 1
    assert torch.equal(original, model.lora_shift)
    assert torch.equal(momentum, optimizer.state[model.lora_shift]["momentum_buffer"])


def _protected_kl(model, failed):
    batch = build_selective_batch(failed, [2, 1], 8, "cpu")
    model.eval()
    with torch.no_grad():
        policy = model(batch["input_ids"], batch["attention_mask"]).logits[:, :-1]
        with model.disable_adapter():
            reference = model(batch["input_ids"], batch["attention_mask"]).logits[:, :-1]
        log_policy = policy.log_softmax(dim=-1)
        log_reference = reference.log_softmax(dim=-1)
        per_token = (log_policy.exp() * (log_policy - log_reference)).sum(dim=-1)
        mask = batch["mask"][:, 1:]
        return float((per_token * mask).sum() / mask.sum())


def test_zero_gate_keeps_kl_anchor_on_all_protected_positions():
    model = TinyAdapter()
    optimizer = CountingSGD([model.lora_shift], lr=0.05)
    failed = [{"token_ids": [0, 1, 2]}]
    original_base = model.base_logits.detach().clone()
    before = _protected_kl(model, failed)
    result = _update(
        model, optimizer, failed,
        settings=_settings(entropy_threshold=1000.0), kl_weight=1.0,
    )
    after = _protected_kl(model, failed)
    assert result["nl"] == 0.0
    assert result["kl"] == pytest.approx(before, rel=1e-6, abs=1e-9)
    assert result["selective"]["num_selected_tokens"] == 0
    assert result["selective"]["num_protected_tokens"] == 3
    assert not result["selective"]["update_skipped"]
    assert optimizer.steps == 1
    assert after < before
    assert torch.equal(model.base_logits, original_base)


@pytest.mark.parametrize("mode", ["entropy", "random_matched"])
def test_microbatch_partition_preserves_update_rng_and_token_pooled_diagnostics(mode):
    failed = [
        {"token_ids": [0, 1, 2, 0]}, {"token_ids": []},
        {"token_ids": [2]}, {"token_ids": [1, 0, 2]},
    ]
    first, second = TinyAdapter(), TinyAdapter()
    first_optimizer = CountingSGD([first.lora_shift], lr=0.1)
    second_optimizer = CountingSGD([second.lora_shift], lr=0.1)
    one = _update(
        first, first_optimizer, failed, settings=_settings(mode),
        micro_batch=1, step_seed=812,
    )
    many = _update(
        second, second_optimizer, failed, settings=_settings(mode),
        micro_batch=3, step_seed=812,
    )
    assert torch.allclose(first.lora_shift, second.lora_shift, atol=1e-8, rtol=1e-6)
    assert first_optimizer.steps == second_optimizer.steps == 1
    for name in ("loss", "nl", "kl"):
        assert one[name] == pytest.approx(many[name], rel=1e-6, abs=1e-9)
    for name, value in one["selective"].items():
        if isinstance(value, (int, float)):
            assert value == pytest.approx(many["selective"][name], rel=1e-6, abs=1e-9)
        else:
            assert value == many["selective"][name]
    assert one["selective"]["retained_rollouts"] == 3
    assert one["selective"]["empty_rollouts"] == 1
    assert one["selective"]["num_generated_tokens"] == 8
    assert one["selective"]["num_selected_tokens"] > 0


def test_dropout_is_disabled_through_checkpoint_backward_then_restored():
    model = TinyAdapter()
    optimizer = CountingSGD([model.lora_shift], lr=0.1)
    _update(model, optimizer, [{"token_ids": [1, 2]}], settings=_settings("all"))
    assert len(model.forward_flags) > 2  # reference, policy, backward recomputation
    assert all(flags == (True, False, 0.0, 0.0) for flags in model.forward_flags)
    assert model.attention_dropout == 0.6
    assert model.config.attention_dropout == 0.4
    assert model.dropout.p == 0.75
    assert not model.training
    assert not model.dropout.training
    assert model.adapter_enabled


def test_failed_forward_restores_dropout_and_clears_partial_gradients():
    model = TinyAdapter()
    model.fail_on_policy = True
    optimizer = CountingSGD([model.lora_shift], lr=0.1)
    with pytest.raises(RuntimeError, match="synthetic policy failure"):
        _update(model, optimizer, [{"token_ids": [1, 2]}])
    assert model.attention_dropout == 0.6
    assert model.config.attention_dropout == 0.4
    assert model.lora_shift.grad is None
    assert optimizer.steps == 0
    assert not model.training
    assert model.adapter_enabled


def test_tiny_hf_qwen2_peft_checkpointed_update_keeps_base_frozen():
    # Construct random weights locally: no model download or external data.
    from peft import LoraConfig, get_peft_model
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(192)
    config = Qwen2Config(
        vocab_size=17, hidden_size=16, intermediate_size=32,
        num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
        max_position_embeddings=32, attention_dropout=0.4, use_cache=False,
    )
    model = get_peft_model(
        Qwen2ForCausalLM(config),
        LoraConfig(
            r=2, lora_alpha=4, lora_dropout=0.5,
            target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM",
        ),
    )
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    parameters = dict(model.named_parameters())
    frozen = {name: parameter.detach().clone() for name, parameter in parameters.items()
              if not parameter.requires_grad}
    adapted = {name: parameter.detach().clone() for name, parameter in parameters.items()
               if parameter.requires_grad}
    optimizer = CountingSGD(
        [parameter for parameter in model.parameters() if parameter.requires_grad], lr=0.1,
    )
    result = _update(
        model, optimizer, [{"token_ids": [1, 2]}, {"token_ids": [2, 1]}],
        settings=_settings("all"), micro_batch=2,
    )
    assert torch.isfinite(torch.tensor(result["loss"]))
    assert result["selective"]["num_selected_tokens"] == 4
    assert optimizer.steps == 1
    assert all(torch.equal(original, parameters[name]) for name, original in frozen.items())
    assert any(not torch.equal(original, parameters[name]) for name, original in adapted.items())
    assert model.is_gradient_checkpointing
    assert model.config.attention_dropout == 0.4
    assert all(module.attention_dropout == 0.4 for module in model.modules()
               if isinstance(getattr(module, "attention_dropout", None), float))
    assert not model.training
