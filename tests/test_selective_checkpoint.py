"""Failure-injection checks for timeout-safe selective TTT checkpoints.

Run on a CPU Slurm allocation. No model downloads or GPU are required.
"""
import json
from pathlib import Path
import random
import time

import numpy as np
import pytest
import torch

from ttt.ttt.selective_checkpoint import SelectiveCheckpoint, deadline_reached


class TinyModel:
    def __init__(self, value=0):
        self.value = value

    def save_pretrained(self, directory):
        directory = Path(directory)
        (directory / "adapter_config.json").write_text('{"peft_type":"LORA"}')
        # The checkpoint layer treats model payloads as opaque, checksummed files.
        (directory / "adapter_model.safetensors").write_text(str(self.value))


class TinyOptimizer:
    def __init__(self, step=0):
        self.step = step

    def state_dict(self):
        return {"step": self.step, "moment": torch.tensor([self.step], dtype=torch.float64)}

    def load_state_dict(self, state):
        self.step = state["step"]
        assert state["moment"].item() == self.step


@pytest.fixture
def initialized(tmp_path):
    (tmp_path / "entropy").mkdir()
    checkpoint = SelectiveCheckpoint(tmp_path)
    assert checkpoint.recover() is None
    checkpoint.commit(TinyModel(), TinyOptimizer(), next_iter=0, device="cpu")
    return tmp_path, checkpoint


def append_rollout(pdir, iteration):
    with (pdir / "rollouts.jsonl").open("a") as handle:
        handle.write(json.dumps({"iter": iteration, "n_sampled": 8}) + "\n")
    (pdir / "entropy" / f"iter_{iteration}__rollout_{iteration * 8}.npz").write_bytes(b"entropy")


def record(iteration):
    return {"iter": iteration, "n_sampled": 8, "stopped": False,
            "timings": {"generation_seconds": 1.0, "grading_io_seconds": 0.2,
                        "update_seconds": 2.0}}


@pytest.mark.parametrize("stage", ["adapter_saved", "optimizer_saved", "trace_appended",
                                   "generation_published", "pointer_committed"])
def test_interruption_restores_one_coherent_generation(initialized, stage):
    pdir, checkpoint = initialized
    append_rollout(pdir, 0)

    def crash(actual):
        if actual == stage:
            raise RuntimeError("simulated timeout")

    with pytest.raises(RuntimeError, match="simulated timeout"):
        checkpoint.commit(TinyModel(1), TinyOptimizer(1), next_iter=1, device="cpu",
                          train_record=record(0), fault=crash)
    restarted = SelectiveCheckpoint(pdir)
    state = restarted.recover()
    expected = int(stage == "pointer_committed")
    assert state["next_iter"] == expected
    assert int((pdir / "adapter/adapter_model.safetensors").read_text()) == expected
    optimizer = TinyOptimizer(99)
    restarted.restore_optimizer_rng(optimizer, "cpu")
    assert optimizer.step == expected
    traces = (pdir / "rollouts.jsonl").read_text().splitlines()
    assert len(traces) == expected
    train = pdir / "train_log.jsonl"
    assert (len(train.read_text().splitlines()) if train.exists() else 0) == expected
    assert len(list((pdir / "entropy").glob("*.npz"))) == expected
    # Resume the original fixed budget from exactly this cursor, never from a
    # mixed optimizer/model state or from an uncommitted log tail.
    if not expected:
        append_rollout(pdir, 0)
        restarted.commit(TinyModel(1), TinyOptimizer(1), next_iter=1, device="cpu",
                         train_record=record(0))
    assert SelectiveCheckpoint(pdir).recover()["next_iter"] == 1


def test_torn_uncommitted_trace_tail_is_trimmed_without_budget_restart(initialized):
    pdir, checkpoint = initialized
    append_rollout(pdir, 0)
    checkpoint.commit(TinyModel(1), TinyOptimizer(1), next_iter=1, device="cpu",
                      train_record=record(0))
    expected = {name: (pdir / name).read_bytes() for name in ("rollouts.jsonl", "train_log.jsonl")}
    for name in expected:
        with (pdir / name).open("ab") as handle:
            handle.write(b'{"iter":1,"torn":')
    assert SelectiveCheckpoint(pdir).recover()["next_iter"] == 1
    for name, content in expected.items():
        assert (pdir / name).read_bytes() == content


@pytest.mark.parametrize("payload", ["optimizer.pt", "rng.pt", "adapter/adapter_model.safetensors", "state.json"])
def test_corrupt_committed_payload_fails_closed(initialized, payload):
    pdir, checkpoint = initialized
    (checkpoint.current["directory"] / payload).write_bytes(b"corrupt")
    with pytest.raises(RuntimeError, match="Invalid committed checkpoint"):
        SelectiveCheckpoint(pdir).recover()


def test_missing_committed_trace_fails_closed(initialized):
    pdir, checkpoint = initialized
    append_rollout(pdir, 0)
    checkpoint.commit(TinyModel(1), TinyOptimizer(1), next_iter=1, device="cpu",
                      train_record=record(0))
    (pdir / "rollouts.jsonl").unlink()
    with pytest.raises(RuntimeError, match="Missing committed trace"):
        SelectiveCheckpoint(pdir).recover()


@pytest.mark.parametrize("filename", ["rollouts.jsonl", "train_log.jsonl", "optimizer_state.pt"])
def test_legacy_partial_state_never_silently_restarts(tmp_path, filename):
    (tmp_path / filename).write_text("old state")
    with pytest.raises(RuntimeError, match="refusing a budget restart"):
        SelectiveCheckpoint(tmp_path).recover()


def test_generation_retention_keeps_current_and_previous(initialized):
    pdir, checkpoint = initialized
    for iteration in range(3):
        append_rollout(pdir, iteration)
        checkpoint.commit(TinyModel(iteration + 1), TinyOptimizer(iteration + 1),
                          next_iter=iteration + 1, device="cpu", train_record=record(iteration))
    pointer = json.loads(checkpoint.pointer.read_text())
    remaining = {path.name for path in checkpoint.root.glob("generation_*")}
    assert remaining == {pointer["generation"], pointer["previous_generation"]}
    assert SelectiveCheckpoint(pdir).recover()["next_iter"] == 3


@pytest.mark.parametrize("terminal", ["solved", "degraded_stop", "exhausted"])
def test_terminal_outcome_is_reconstructed_after_commit_timeout(initialized, terminal):
    pdir, checkpoint = initialized
    append_rollout(pdir, 0)
    outcome = {"pid": "1970", "solved": terminal == "solved",
               "degraded_stop": terminal == "degraded_stop", "iters_used": 1,
               "max_iters": 1 if terminal == "exhausted" else 512, "k": 8}

    def crash(stage):
        if stage == "pointer_committed":
            raise RuntimeError("kill before outcome write")

    with pytest.raises(RuntimeError, match="kill before"):
        checkpoint.commit(TinyModel(), TinyOptimizer(), next_iter=1, device="cpu",
                          train_record=record(0), outcome=outcome, fault=crash)
    assert not (pdir / "outcome.json").exists()
    restarted = SelectiveCheckpoint(pdir)
    assert restarted.recover()["outcome"] == outcome
    assert restarted.restore_outcome() == outcome
    assert json.loads((pdir / "outcome.json").read_text()) == outcome


def test_rng_states_restore(initialized):
    pdir, checkpoint = initialized
    optimizer = TinyOptimizer()
    checkpoint.restore_optimizer_rng(optimizer, "cpu")
    expected = random.random(), np.random.random(), torch.rand(3)
    random.random()
    np.random.random(10)
    torch.rand(7)
    restarted = SelectiveCheckpoint(pdir)
    restarted.recover()
    restarted.restore_optimizer_rng(optimizer, "cpu")
    assert random.random() == expected[0]
    assert np.random.random() == expected[1]
    assert torch.equal(torch.rand(3), expected[2])


def test_update_timing_is_recorded_inside_committed_trace(initialized):
    pdir, checkpoint = initialized
    append_rollout(pdir, 0)
    checkpoint.commit(TinyModel(1), TinyOptimizer(1), next_iter=1, device="cpu",
                      train_record=record(0), iteration_started=time.perf_counter())
    timings = json.loads((pdir / "train_log.jsonl").read_text())["timings"]
    assert timings["update_seconds"] == 2.0
    assert timings["checkpoint_seconds"] > 0
    assert timings["iteration_seconds"] >= timings["checkpoint_seconds"]


def test_cursor_cannot_skip_iterations(initialized):
    _, checkpoint = initialized
    with pytest.raises(ValueError, match="advance by exactly one"):
        checkpoint.commit(TinyModel(2), TinyOptimizer(2), next_iter=2,
                          device="cpu", train_record=record(1))


def test_real_peft_adapter_and_adam_roundtrip(tmp_path):
    """Exercise the actual serializers/loader on a tiny CPU-only LoRA model."""
    from peft import LoraConfig, get_peft_model
    from peft.utils import load_peft_weights
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    from transformers import LlamaConfig, LlamaForCausalLM

    config = LlamaConfig(vocab_size=16, hidden_size=8, intermediate_size=16,
                         num_hidden_layers=1, num_attention_heads=2,
                         num_key_value_heads=2, max_position_embeddings=16,
                         attention_dropout=0.0)
    model = get_peft_model(LlamaForCausalLM(config), LoraConfig(
        r=2, lora_alpha=4, target_modules=["q_proj", "v_proj"], lora_dropout=0.0,
    ))
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=0.01)
    checkpoint = SelectiveCheckpoint(tmp_path)
    checkpoint.commit(model, optimizer, next_iter=0, device="cpu")
    inputs = torch.tensor([[1, 2, 3]])
    model(input_ids=inputs).logits.square().mean().backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    expected = {name: value.clone() for name, value in get_peft_model_state_dict(model).items()}
    (tmp_path / "rollouts.jsonl").write_text('{"iter":0}\n')
    checkpoint.commit(model, optimizer, next_iter=1, device="cpu", train_record=record(0))
    with torch.no_grad():
        for parameter in model.parameters():
            if parameter.requires_grad:
                parameter.add_(10)
    optimizer.state.clear()
    restarted = SelectiveCheckpoint(tmp_path)
    assert restarted.recover()["next_iter"] == 1
    set_peft_model_state_dict(model, load_peft_weights(str(tmp_path / "adapter")))
    restarted.restore_optimizer_rng(optimizer, "cpu")
    for name, value in get_peft_model_state_dict(model).items():
        assert torch.equal(value, expected[name])
    assert optimizer.state
    assert all(state["step"].item() == 1 for state in optimizer.state.values())


def test_deadline_validation_and_retry_boundary(monkeypatch):
    monkeypatch.delenv("TTT_DEADLINE_EPOCH", raising=False)
    assert not deadline_reached()
    monkeypatch.setenv("TTT_DEADLINE_EPOCH", str(time.time() - 1))
    assert deadline_reached()
    monkeypatch.setenv("TTT_DEADLINE_EPOCH", str(time.time() + 60))
    assert not deadline_reached()
    for value in ("nan", "inf", "-1", "not-a-time"):
        monkeypatch.setenv("TTT_DEADLINE_EPOCH", value)
        with pytest.raises(ValueError):
            deadline_reached()
