from types import SimpleNamespace

import torch

from ttt.ttt.run_ttt_uc import _clean_stale_problem_state, _nl_update


class TinyCausalLM(torch.nn.Module):
    def __init__(self, vocab_size: int = 8, hidden_size: int = 5) -> None:
        super().__init__()
        self.embed = torch.nn.Embedding(vocab_size, hidden_size)
        self.proj = torch.nn.Linear(hidden_size, vocab_size)

    def forward(self, input_ids, attention_mask=None):
        del attention_mask
        return SimpleNamespace(logits=self.proj(self.embed(input_ids)))


class CountingSGD(torch.optim.SGD):
    def __init__(self, params, **kwargs) -> None:
        super().__init__(params, **kwargs)
        self.step_calls = 0

    def step(self, closure=None):
        self.step_calls += 1
        return super().step(closure)


def _failed_rollouts() -> list[dict]:
    return [
        {"token_ids": [2, 3, 4]},
        {"token_ids": [3, 4]},
        {"token_ids": [4, 5, 6]},
    ]


def test_nl_update_accumulates_microbatches_before_single_optimizer_step():
    torch.manual_seed(0)
    hf = TinyCausalLM()
    optimizer = CountingSGD(hf.parameters(), lr=0.0)

    loss = _nl_update(
        hf=hf,
        optimizer=optimizer,
        prompt_ids=[1],
        failed=_failed_rollouts(),
        max_seq_len=8,
        micro_batch=1,
        prob_clip=1e-6,
        max_grad_norm=1.0,
        device=torch.device("cpu"),
    )

    assert loss > 0
    assert optimizer.step_calls == 1


def test_nl_update_loss_is_independent_of_microbatch_partitioning():
    torch.manual_seed(0)
    full_batch_hf = TinyCausalLM()
    torch.manual_seed(0)
    micro_batch_hf = TinyCausalLM()
    failed = _failed_rollouts()

    full_batch_loss = _nl_update(
        hf=full_batch_hf,
        optimizer=CountingSGD(full_batch_hf.parameters(), lr=0.0),
        prompt_ids=[1],
        failed=failed,
        max_seq_len=8,
        micro_batch=len(failed),
        prob_clip=1e-6,
        max_grad_norm=1.0,
        device=torch.device("cpu"),
    )
    micro_batch_loss = _nl_update(
        hf=micro_batch_hf,
        optimizer=CountingSGD(micro_batch_hf.parameters(), lr=0.0),
        prompt_ids=[1],
        failed=failed,
        max_seq_len=8,
        micro_batch=2,
        prob_clip=1e-6,
        max_grad_norm=1.0,
        device=torch.device("cpu"),
    )

    torch.testing.assert_close(
        torch.tensor(micro_batch_loss),
        torch.tensor(full_batch_loss),
    )


def test_clean_stale_problem_state_removes_entropy_files(tmp_path):
    rollouts_file = tmp_path / "rollouts.jsonl"
    train_log_file = tmp_path / "train_log.jsonl"
    entropy_dir = tmp_path / "entropy"
    entropy_dir.mkdir()
    rollouts_file.write_text("stale\n")
    train_log_file.write_text("stale\n")
    stale_entropy = entropy_dir / "iter_7__rollout_31.npz"
    stale_entropy.write_bytes(b"stale")
    unrelated_file = entropy_dir / "notes.txt"
    unrelated_file.write_text("keep\n")

    _clean_stale_problem_state(rollouts_file, train_log_file, entropy_dir)

    assert not rollouts_file.exists()
    assert not train_log_file.exists()
    assert not stale_entropy.exists()
    assert unrelated_file.exists()
