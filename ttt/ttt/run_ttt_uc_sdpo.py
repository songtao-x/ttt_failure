"""Until-correct TTT with Self-Distillation Policy Optimization (SDPO).

SDPO baseline, arXiv:2601.20802 ("Reinforcement Learning via Self-Distillation",
Hubotter et al.). Per-update training step on the failed rollouts:

    L_SDPO = sum_t KL( pi_theta(. | x, y_<t) || stopgrad(pi_theta(. | x, f, y_<t)) )

One checkpoint, two roles, ONE set of weights. The STUDENT is the LoRA policy
on the plain problem `x`. The SELF-TEACHER is *the same LoRA policy* -- adapter
ON, current weights -- additionally conditioned on `f`, the environment's rich
textual feedback about that rollout. The rollout y is sampled on-policy from
the student. Gradients flow only through the student; the paper's stopgrad
"prevents [the teacher] from regressing towards the student and ignoring f".

WHY THE TEACHER IS NOT THE FROZEN BASE (contrast with run_ttt_uc_opsd_priv.py).
OPSD-privileged distils from the *initial checkpoint* with adapter disabled;
SDPO distils from the *current policy* with the adapter on. The difference is
load-bearing here: it is what makes SDPO's teacher improve as training does,
and it is also why SDPO has no degenerate arm. When the LoRA is freshly reset
(identity), OPSD-vanilla's teacher and student were bit-identical and its loss
collapsed to rounding noise -- the dead `--no-privileged` arm. SDPO's two
distributions differ by the CONTEXT (`f` present vs absent), never by the
weights, so the loss is informative from iteration 0 onward.

WHY CODE ONLY. SDPO's signal is `f`. This project's math datasets return a
grade and nothing else, and the paper's scalar-reward fallback -- condition on
a successful rollout from the same batch -- is structurally unavailable in the
until-correct loop, which stops the instant any rollout is correct, so every
training step sees k-for-k failures with no success to point at. Code problems
carry executable tests, so the judge emits tokens: verdict, failing test,
expected vs actual output, stderr, TLE. See ttt/ttt/code_feedback.py. The
runner refuses non-code datasets rather than silently training on a zero loss.

SUPERVISION LADDER -- how to report this against the other baselines:
    vanilla TTT / NSR / entropy-min : 1 bit (the grade), gold never in the gradient
    SDPO (this file)                : the judge's report on the model's OWN
                                      program -- its stderr, its wrong stdout,
                                      and the expected output of the single
                                      first failing test
    OPSD-privileged                 : oracle context (gold answer / example
                                      tests) handed to the teacher directly
SDPO sits strictly between them. It is NOT like-for-like with vanilla TTT, but
unlike OPSD-priv it never shows the teacher a reference answer, and every byte
of `f` derives from executing the model's own output against tests the loop
already ran in order to grade. Say which rung you are comparing on.

`--feedback-mode binary` (or sdpo.feedback_mode: binary) moves this arm DOWN to
the bottom rung on purpose: `f` becomes the bare correct/incorrect verdict, the
same 1 bit vanilla TTT gets, delivered through SDPO's machinery. Everything
else -- EMA teacher, kl weight, k, LoRA, sampling envelope, pid set -- is held
fixed, so binary-vs-rich measures exactly how much of SDPO's lift is the
CONTENT of the feedback versus the act of re-prompting a stopgrad teacher.
Note `f` is then constant across rollouts and iterations; the loss is still
nonzero (teacher and student prompts differ by the suffix) but uninformative.

The paper's own test-time mode is exactly this loop ("at test time, applying
SDPO to individual questions accelerates discovery on difficult binary-reward
tasks with ~3x fewer attempts than best-of-k"), so this is the baseline in its
intended regime, not a repurposing.

ALIGNMENT: `f` differs per rollout, so unlike every other runner here the
teacher prompt varies PER ROW. Teacher and student logits are sliced to the
same completion positions with per-row offsets before the KL is taken; see
_build_aligned_batches below.

COST: ~2x forward passes (teacher + student), plus a third adapter-off pass on
the student sequence only if kl_loss.weight > 0, plus one extra sandboxed
execution per failed rollout to collect diagnostics (cheap next to generating
16k tokens).
"""

from __future__ import annotations

import os
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from peft import LoraConfig, get_peft_model
from peft.tuners.lora.layer import LoraLayer
from transformers import AutoModelForCausalLM, AutoTokenizer

from ttt.analysis.entropy import entropy_from_topk
from ttt.data.loaders import load_problems
from ttt.sampling.grade import _grade_one
from ttt.utils.degradation import iteration_degraded
from ttt.ttt.eval_pass import (
    compute_training_metrics_from_rollouts,
    run_post_eval_adaptive,
    write_local_batch_summary,
    write_per_problem_summary,
    write_run_eval_summary,
)
from ttt.ttt.code_feedback import (
    FEEDBACK_MODES,
    build_code_feedback,
    build_sdpo_suffix,
    require_code_dataset,
)
from ttt.ttt.nl_loss import sdpo_loss, kl_loss
from ttt.ttt.privileged import splice_privileged_prompt
from ttt.utils.io import append_jsonl, atomic_write_json

REPO_ROOT = Path(__file__).resolve().parents[2]


def _reset_lora(model) -> None:
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, LoraLayer):
                m.reset_lora_parameters("default", init_lora_weights=True)


def _entropy_series(
    logprobs_topk: list[dict[int, float]], vocab_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    T = len(logprobs_topk)
    Hs_low = np.zeros(T, dtype=np.float16)
    Hs_high = np.zeros(T, dtype=np.float16)
    top1_p = np.zeros(T, dtype=np.float16)
    for i, tk in enumerate(logprobs_topk):
        r = entropy_from_topk(tk, vocab_size=vocab_size)
        Hs_low[i] = r["H_low"]
        Hs_high[i] = r["H_high"]
        top1_p[i] = r["top1_p"]
    return Hs_low, Hs_high, top1_p


def _build_aligned_batches(
    failed: list[dict], student_prompt_ids: list[int], max_seq_len: int,
    device: torch.device,
) -> dict:
    """Build student+teacher batches whose completion positions line up.

    Differs from the OPSD-priv version in one way that matters: the teacher
    prompt is PER ROW, because `f` describes that rollout's own failure. So the
    completion budget is set by the longest prompt in the micro-batch, and the
    teacher offset is a per-row vector rather than a scalar.

    Both prompts stay intact -- an over-long rollout keeps its LAST
    `max_seq_len - max_prompt` completion tokens. That keeps the fixed offsets
    valid and trains on the END of the rollout, the same region every other
    runner trains on (their left-truncation of prompt+completion also keeps the
    tail). This matters on code, where rollouts reach ~16k tokens and the part
    the judge complained about is at the end.

    Sequences are RIGHT-padded, so each row's prompt and completion stay
    contiguous from position 0 and the differing prompt lengths need no
    position_ids surgery.

    `pol_offset` / `teach_offsets` index each model's logits at the position
    where completion predictions begin: completion token j sits at sequence
    position len(prompt)+j and is predicted by the logit at len(prompt)+j-1.
    """
    sp_len = len(student_prompt_ids)
    tp_ids = [list(r["teacher_prompt_ids"]) for r in failed]
    max_prompt = max([sp_len] + [len(t) for t in tp_ids])
    comp_budget = max_seq_len - max_prompt
    if comp_budget <= 0:
        raise ValueError(
            f"prompt does not fit: max_seq_len={max_seq_len} but the longest "
            f"prompt in this micro-batch is {max_prompt} tokens (student "
            f"{sp_len}). Raise optim.max_seq_len or lower sdpo.max_total_chars."
        )

    rows = [
        (tp, list(r["token_ids"])[-comp_budget:])
        for tp, r in zip(tp_ids, failed)
    ]
    rows = [(tp, c) for tp, c in rows if c]
    if not rows:
        return {}

    C = max(len(c) for _, c in rows)
    B = len(rows)

    s_len = sp_len + C
    t_len = max(len(tp) for tp, _ in rows) + C
    s_ids = torch.zeros(B, s_len, dtype=torch.long)
    s_attn = torch.zeros(B, s_len, dtype=torch.long)
    t_ids = torch.zeros(B, t_len, dtype=torch.long)
    t_attn = torch.zeros(B, t_len, dtype=torch.long)
    mask = torch.zeros(B, C, dtype=torch.float32)
    teach_offsets: list[int] = []

    for i, (tp, c) in enumerate(rows):
        s_seq = student_prompt_ids + c
        s_ids[i, :len(s_seq)] = torch.tensor(s_seq, dtype=torch.long)
        s_attn[i, :len(s_seq)] = 1
        t_seq = tp + c
        t_ids[i, :len(t_seq)] = torch.tensor(t_seq, dtype=torch.long)
        t_attn[i, :len(t_seq)] = 1
        mask[i, :len(c)] = 1.0
        teach_offsets.append(len(tp) - 1)

    return {
        "student_input_ids": s_ids.to(device),
        "student_attention_mask": s_attn.to(device),
        "teacher_input_ids": t_ids.to(device),
        "teacher_attention_mask": t_attn.to(device),
        "mask": mask.to(device),
        "weights": torch.ones(B, dtype=torch.float32, device=device),
        "pol_offset": sp_len - 1,
        "teach_offsets": teach_offsets,
        "comp_len": C,
    }


def _gather_rows(logits: torch.Tensor, offsets: list[int], C: int) -> torch.Tensor:
    """Slice (B, L, V) logits to (B, C, V) with a per-row start offset."""
    return torch.stack([
        logits[i, off:off + C, :] for i, off in enumerate(offsets)
    ], dim=0)


class _EMATeacher:
    """Regularized self-teacher: an EMA of the student's LoRA parameters.

    arXiv:2601.20802 does NOT run a raw current-policy teacher --

        "we employ a regularized self-teacher, implemented either via an
         exponential moving average (EMA) of the student parameters or by
         interpolating the current teacher with the initial teacher"

    -- and leaving that out is what makes the unregularized arm collapse here.
    Student and teacher share weights, so the reverse KL
    KL(student || stopgrad(teacher)) has a degenerate global optimum: drive the
    policy to a delta and the divergence goes to 0 no matter what `f` says.
    Measured on 45 pids of the kl0 arms: rollout_top1_p 0.85-0.95 -> 1.000,
    loss_sdpo -> 0.0000, and the code feedback drifts to ~100% syntax_error.

    A LAGGED teacher removes that optimum: a delta student no longer matches an
    EMA teacher, so the loss keeps carrying the feedback signal. At reset the
    shadow equals the freshly-reset (identity) adapter, which is exactly the
    paper's second variant -- interpolation with the INITIAL teacher -- so the
    two options coincide at t=0 and diverge as training proceeds.

    Only trainable (LoRA) tensors are shadowed; the frozen base is shared.
    """

    def __init__(self, hf, momentum: float):
        if not 0.0 <= momentum < 1.0:
            raise ValueError(f"teacher_ema momentum must be in [0,1), got {momentum}")
        self.m = float(momentum)
        self.shadow: dict[str, torch.Tensor] = {}
        self._backup: dict[str, torch.Tensor] = {}
        self.reset(hf)

    def _named_trainable(self, hf):
        for n, p in hf.named_parameters():
            if p.requires_grad:
                yield n, p

    @torch.no_grad()
    def reset(self, hf) -> None:
        """Re-snapshot after _reset_lora(); call once per problem."""
        self.shadow = {n: p.detach().clone() for n, p in self._named_trainable(hf)}

    @torch.no_grad()
    def update(self, hf) -> None:
        """shadow <- m*shadow + (1-m)*student, after each optimizer step."""
        for n, p in self._named_trainable(hf):
            self.shadow[n].mul_(self.m).add_(p.detach(), alpha=1.0 - self.m)

    @torch.no_grad()
    def swap_in(self, hf) -> None:
        """Install the EMA weights for a teacher forward."""
        self._backup = {}
        for n, p in self._named_trainable(hf):
            self._backup[n] = p.detach().clone()
            p.copy_(self.shadow[n])

    @torch.no_grad()
    def swap_out(self, hf) -> None:
        """Restore the student weights."""
        for n, p in self._named_trainable(hf):
            p.copy_(self._backup[n])
        self._backup = {}

    def drift(self, hf) -> float:
        """Mean |student - teacher| over LoRA params; 0.0 means collapsed."""
        with torch.no_grad():
            tot, cnt = 0.0, 0
            for n, p in self._named_trainable(hf):
                d = (p.detach() - self.shadow[n]).abs()
                tot += float(d.sum().item()); cnt += d.numel()
        return tot / max(cnt, 1)


def _sdpo_update(
    hf, optimizer, student_prompt_ids, failed, max_seq_len, micro_batch,
    max_grad_norm, kl_weight, kl_chunk, device, divergence, ema=None,
) -> dict:
    """One optimizer step of L_SDPO + beta*L_KL on the failed rollouts."""
    if not failed:
        return {"loss": 0.0, "sdpo": 0.0, "kl": 0.0}

    optimizer.zero_grad(set_to_none=True)
    total_sdpo, total_kl, total_combined, total_items = 0.0, 0.0, 0.0, len(failed)

    for start in range(0, len(failed), micro_batch):
        mb_failed = failed[start:start + micro_batch]
        batch = _build_aligned_batches(
            mb_failed, student_prompt_ids, max_seq_len, device,
        )
        if not batch:
            continue

        po, C = batch["pol_offset"], batch["comp_len"]

        # --- self-teacher: SAME weights, adapter ON, conditioned on x + f ---
        # eval() for this pass: the teacher must be the deterministic current
        # policy, and hf.train() would put LoRA dropout on the teacher's own
        # adapter path (OPSD-priv did not have to care -- its teacher ran under
        # disable_adapter(), where the dropout sits on a disabled branch).
        hf.eval()
        if ema is not None:
            ema.swap_in(hf)          # teacher = EMA of the student
        with torch.no_grad():
            t_out = hf(
                input_ids=batch["teacher_input_ids"],
                attention_mask=batch["teacher_attention_mask"],
            )
            teach_logits = _gather_rows(
                t_out.logits, batch["teach_offsets"], C,
            ).detach()
            del t_out
        if ema is not None:
            ema.swap_out(hf)         # everything below is the student
        with torch.no_grad():
            # KL anchor (off by default) lives on the STUDENT sequence against
            # the frozen base, so it needs its own adapter-off pass.
            if kl_weight > 0.0:
                with hf.disable_adapter():
                    r_out = hf(
                        input_ids=batch["student_input_ids"],
                        attention_mask=batch["student_attention_mask"],
                    )
                    ref_logits = r_out.logits[:, po:po + C, :].detach()
                    del r_out
            else:
                ref_logits = None

        hf.train()
        out = hf(
            input_ids=batch["student_input_ids"],
            attention_mask=batch["student_attention_mask"],
        )
        pol_logits = out.logits[:, po:po + C, :]
        mask = batch["mask"]

        sdpo_val, _ = sdpo_loss(
            pol_logits, teach_logits, mask, batch["weights"],
            divergence=divergence, chunk_size=kl_chunk,
        )
        if kl_weight > 0.0:
            kl_val, _ = kl_loss(
                pol_logits, ref_logits, mask, batch["weights"],
                chunk_size=kl_chunk,
            )
        else:
            kl_val = torch.zeros((), device=device)

        loss = sdpo_val + kl_weight * kl_val
        mb_weight = len(mb_failed) / total_items
        (loss * mb_weight).backward()

        total_sdpo += float(sdpo_val.item()) * len(mb_failed)
        total_kl += float(kl_val.item()) * len(mb_failed)
        total_combined += float(loss.item()) * len(mb_failed)

        del pol_logits, out, teach_logits
        if ref_logits is not None:
            del ref_logits

    torch.nn.utils.clip_grad_norm_(
        [p for p in hf.parameters() if p.requires_grad], max_norm=max_grad_norm,
    )
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    if ema is not None:
        ema.update(hf)
    hf.eval()
    return {
        "loss": total_combined / total_items,
        "sdpo": total_sdpo / total_items,
        "kl": total_kl / total_items,
        "teacher_drift": (ema.drift(hf) if ema is not None else None),
    }


def _clean_stale_problem_state(
    rollouts_file: Path, train_log_file: Path, entropy_dir: Path,
) -> None:
    for path in (rollouts_file, train_log_file):
        if path.exists():
            path.unlink()
    for path in entropy_dir.glob("iter_*__rollout_*.npz"):
        path.unlink()


def _problems_to_process(args) -> list[dict]:
    problems = load_problems(args.dataset, prompt_format=args.prompt_format)
    if args.source_run:
        grades_dir = Path(args.source_run) / "grades"
        failed_pids = set()
        for gf in sorted(grades_dir.glob("*.json")):
            g = json.loads(gf.read_text())
            if g.get("incorrect_idx"):
                failed_pids.add(g["id"])
        problems = [p for p in problems if p["id"] in failed_pids]
    if args.problem_ids:
        pid_set = set(args.problem_ids)
        problems = [p for p in problems if p["id"] in pid_set]
    end = args.end if args.end is not None else len(problems)
    problems = problems[args.start:end]
    if args.problem_limit:
        problems = problems[:args.problem_limit]
    return problems


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dataset", required=True,
                    help="code datasets only -- SDPO needs rich environment "
                         "feedback (see ttt/ttt/code_feedback.py)")
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--config", default=str(REPO_ROOT / "configs/ttt_uc_sdpo__4k.yaml"))
    ap.add_argument("--problem-ids", nargs="+", default=None)
    ap.add_argument("--problem-limit", type=int, default=None)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=None)
    ap.add_argument("--source-run", default=None)
    ap.add_argument("--kl-weight", type=float, default=None,
                    help="override kl_loss.weight from config (default 0.0; "
                         "the paper uses no KL anchor)")
    ap.add_argument("--divergence", type=str, default=None,
                    choices=[None, "rkl", "fkl", "jsd"],
                    help="override sdpo.divergence; the paper's loss is 'rkl', "
                         "i.e. KL(student || stopgrad(teacher)). fkl/jsd are "
                         "ablations, not the published objective.")
    ap.add_argument("--teacher-ema", type=float, default=None,
                    help="EMA momentum for the regularized self-teacher "
                         "(paper: arXiv:2601.20802 sec. on the regularized "
                         "self-teacher). 0 or unset = raw current-policy "
                         "teacher, which collapses to a delta in this "
                         "single-problem loop. Typical: 0.99")
    ap.add_argument("--feedback-mode", type=str, default=None,
                    choices=[None, "rich", "binary"],
                    help="content of `f`. 'rich' (default) = the judge's "
                         "report on the rollout's own program. 'binary' = the "
                         "bare correct/incorrect verdict and nothing else -- "
                         "the ablation isolating how much of SDPO's lift comes "
                         "from the CONTENT of the feedback rather than from "
                         "re-prompting the teacher at all. Overrides "
                         "sdpo.feedback_mode from the config.")
    ap.add_argument("--max-model-len", type=int, default=None)
    ap.add_argument("--max-new-tokens", type=int, default=None)
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--top-p", type=float, default=None)
    ap.add_argument("--prompt-format", type=str, default=None,
                    choices=[None, "raw", "qwen_chat", "olmo_chat"])
    ap.add_argument("--base-stats", type=str, default=None,
                    help="path to base-model first-correct-idx stats JSON; "
                         "when provided, eval_summary.json gets `base` + "
                         "`lift_vs_base`")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    require_code_dataset(args.dataset)

    cfg = yaml.safe_load(Path(args.config).read_text())
    if args.max_model_len is not None:
        cfg["sampling"]["max_model_len"] = int(args.max_model_len)
    if args.max_new_tokens is not None:
        cfg["sampling"]["max_new_tokens"] = int(args.max_new_tokens)
    if args.temperature is not None:
        cfg["sampling"]["temperature"] = float(args.temperature)
    if args.top_p is not None:
        cfg["sampling"]["top_p"] = float(args.top_p)

    sdpo_cfg = cfg.get("sdpo", {}) or {}
    divergence = (
        str(args.divergence) if args.divergence is not None
        else str(sdpo_cfg.get("divergence", "rkl"))
    )
    teacher_ema = (
        float(args.teacher_ema) if args.teacher_ema is not None
        else float(sdpo_cfg.get("teacher_ema", 0.0) or 0.0)
    )
    feedback_mode = (
        str(args.feedback_mode) if args.feedback_mode is not None
        else str(sdpo_cfg.get("feedback_mode", "rich"))
    )
    if feedback_mode not in FEEDBACK_MODES:
        raise SystemExit(
            f"[sdpo] --feedback-mode must be one of {FEEDBACK_MODES}, got "
            f"{feedback_mode!r}"
        )
    fb_cfg = {
        "timeout": float(sdpo_cfg.get("exec_timeout_s", 8.0)),
        "max_cases": int(sdpo_cfg.get("max_cases", 8)),
        "max_chars_per_field": int(sdpo_cfg.get("max_chars_per_field", 400)),
        "max_total_chars": int(sdpo_cfg.get("max_total_chars", 1500)),
        "feedback_mode": feedback_mode,
    }

    kl_cfg = cfg.get("kl_loss", {}) or {}
    kl_weight = (
        float(args.kl_weight) if args.kl_weight is not None
        else float(kl_cfg.get("weight", 0.0))
    )
    kl_chunk = int(kl_cfg.get("chunk_size", 1024))

    run_root = REPO_ROOT / "runs" / args.run_name
    run_root.mkdir(parents=True, exist_ok=True)
    atomic_write_json(run_root / "meta.json", {
        "pipeline": "until_correct_sdpo",
        "model": args.model,
        "dataset": args.dataset,
        "k": cfg["loop"]["k"],
        "max_iters": cfg["loop"]["max_iters"],
        "sampling": cfg["sampling"],
        "sdpo": {"divergence": divergence, "teacher_ema": teacher_ema, **fb_cfg},
        "kl_loss": {**kl_cfg, "weight": kl_weight, "chunk_size": kl_chunk},
        "lora": cfg["lora"],
        "optim": cfg["optim"],
    })

    problems = _problems_to_process(args)
    print(
        f"[uc-sdpo] will process {len(problems)} problems "
        f"(D={divergence}, kl_weight={kl_weight}, "
        f"teacher_ema={teacher_ema}, feedback={feedback_mode})",
        flush=True,
    )
    if not problems:
        return 0

    base_lookup: dict[str, dict] = {}
    if args.base_stats:
        try:
            base_doc = json.loads(Path(args.base_stats).read_text())
            base_lookup = base_doc.get("per_problem", {}) or {}
            print(
                f"[uc-sdpo] base stats: {len(base_lookup)} pids from "
                f"{args.base_stats}",
                flush=True,
            )
        except Exception as e:
            print(
                f"[uc-sdpo] WARN: could not load base stats from "
                f"{args.base_stats}: {e}", flush=True,
            )

    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    scfg = cfg["sampling"]
    llm = LLM(
        model=args.model,
        dtype=scfg["dtype"],
        gpu_memory_utilization=scfg["gpu_memory_utilization"],
        max_model_len=scfg["max_model_len"],
        max_num_seqs=scfg.get("max_num_seqs", 16),
        max_num_batched_tokens=scfg.get("max_num_batched_tokens", 8192),
        tensor_parallel_size=scfg["tensor_parallel_size"],
        enable_lora=True,
        max_loras=1,
        max_lora_rank=scfg["max_lora_rank"],
    )

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    stop_token_ids = None
    if args.prompt_format in ("qwen_chat", "olmo_chat"):
        im_end_id = tok.convert_tokens_to_ids("<|im_end|>")
        if isinstance(im_end_id, int) and im_end_id != tok.unk_token_id:
            stop_token_ids = [im_end_id]
    hf = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16 if cfg["optim"]["bf16"] else torch.float32,
        trust_remote_code=True,
    )
    lcfg = LoraConfig(
        r=cfg["lora"]["r"],
        lora_alpha=cfg["lora"]["alpha"],
        lora_dropout=cfg["lora"]["dropout"],
        target_modules=cfg["lora"]["target_modules"],
        layers_to_transform=cfg["lora"].get("layers_to_transform"),
        bias="none",
        task_type="CAUSAL_LM",
    )
    hf = get_peft_model(hf, lcfg)
    if cfg["optim"].get("grad_checkpointing", False):
        hf.gradient_checkpointing_enable()
        hf.enable_input_require_grads()
    device = torch.device("cuda:0")
    hf.to(device)
    hf.eval()

    ema = _EMATeacher(hf, teacher_ema) if teacher_ema > 0.0 else None
    print(
        f"[uc-sdpo] self-teacher = "
        + (f"EMA(m={teacher_ema}) of the student [paper-regularized]"
           if ema is not None else "raw current policy [unregularized]"),
        flush=True,
    )

    vocab_size = hf.config.vocab_size
    k = int(cfg["loop"]["k"])
    max_iters = int(cfg["loop"]["max_iters"])
    max_new = int(scfg["max_new_tokens"])
    seed_base = int(scfg["seed_base"])
    logprobs_top_k = int(scfg["logprobs_top_k"])
    micro_batch = int(cfg["optim"]["micro_batch_size"])
    max_seq_len = int(cfg["optim"]["max_seq_len"])
    max_grad_norm = float(cfg["optim"]["max_grad_norm"])

    eval_cfg = cfg.get("eval", {}) or {}
    eval_enabled = bool(eval_cfg.get("enabled", False))
    max_eval_samples = int(eval_cfg.get("max_eval_samples", 1024))
    eval_batch_size = int(eval_cfg.get("eval_batch_size", 16))
    local_batch_size = int(eval_cfg.get("local_batch_size", 4))
    eval_seed_base = int(eval_cfg.get("seed_base", 500000))
    eval_seed_stride = max(2000, max_eval_samples + 100)

    batch_buffer: list[dict] = []
    batch_idx = 0

    lora_id_counter = 0
    for p_idx, prob in enumerate(problems):
        pid = prob["id"]
        pdir = run_root / pid
        pdir.mkdir(parents=True, exist_ok=True)
        done_file = pdir / "DONE"
        if done_file.exists():
            print(f"[uc-sdpo] skip pid={pid} (already DONE)", flush=True)
            continue

        atomic_write_json(pdir / "problem.json", prob)
        rollouts_file = pdir / "rollouts.jsonl"
        train_log_file = pdir / "train_log.jsonl"
        entropy_dir = pdir / "entropy"
        entropy_dir.mkdir(exist_ok=True)
        adapter_dir = pdir / "adapter"

        _clean_stale_problem_state(rollouts_file, train_log_file, entropy_dir)

        print(f"[uc-sdpo] ({p_idx + 1}/{len(problems)}) pid={pid}", flush=True)

        _reset_lora(hf)
        # Re-snapshot the teacher on the freshly-reset (identity) adapter:
        # at t=0 the EMA teacher IS the initial teacher, which is the
        # paper's other variant, so the two coincide here by construction.
        if ema is not None:
            ema.reset(hf)
        opt_name = cfg["optim"].get("optimizer", "adamw").lower()
        trainable = [p for p in hf.parameters() if p.requires_grad]
        if opt_name == "adamw8bit":
            import bitsandbytes as bnb
            optimizer = bnb.optim.AdamW8bit(
                trainable,
                lr=cfg["optim"]["lr"],
                weight_decay=cfg["optim"]["weight_decay"],
            )
        else:
            optimizer = torch.optim.AdamW(
                trainable,
                lr=cfg["optim"]["lr"],
                weight_decay=cfg["optim"]["weight_decay"],
            )
        prompt_ids = tok(prob["problem"], add_special_tokens=True)["input_ids"]
        hf.save_pretrained(adapter_dir)
        tok.save_pretrained(adapter_dir)

        solved = False
        degraded_stop = False
        iters_used = 0
        max_teacher_prompt = 0
        for it in range(max_iters):
            iters_used = it + 1
            lora_id_counter += 1
            lora_req = LoRARequest(
                lora_name=f"pid_{pid}_it{it}",
                lora_int_id=lora_id_counter,
                lora_path=str(adapter_dir),
            )
            params_list = [SamplingParams(
                n=1,
                temperature=scfg["temperature"],
                top_p=scfg["top_p"],
                top_k=scfg["top_k"],
                max_tokens=max_new,
                logprobs=logprobs_top_k,
                seed=seed_base + it * k + i,
                stop_token_ids=stop_token_ids,
            ) for i in range(k)]
            outputs = llm.generate(
                [prob["problem"]] * k, params_list,
                use_tqdm=False, lora_request=lora_req,
            )

            step_grades, step_H_mean, step_top1 = [], [], []
            step_texts: list[str] = []
            step_n_tokens: list[int] = []
            failed_rollouts: list[dict] = []
            fb_statuses: list[str] = []
            for i, out in enumerate(outputs):
                o = out.outputs[0]
                rollout_idx = it * k + i
                step_logprobs: list[dict[int, float]] = []
                if o.logprobs:
                    for s in o.logprobs:
                        step_logprobs.append({
                            int(tid): float(lp.logprob) for tid, lp in s.items()
                        })
                H_low, H_high, top1 = _entropy_series(step_logprobs, vocab_size)
                np.savez_compressed(
                    entropy_dir / f"iter_{it}__rollout_{rollout_idx}.npz",
                    H_low=H_low, H_high=H_high, top1_p=top1,
                )
                # Grade with the SHARED grader, unchanged, so `solved` means
                # bit-for-bit the same thing as in every other baseline run.
                grade = _grade_one(o.text, prob["gold_answer"], dataset=args.dataset)
                H_mean = float(H_high.mean()) if H_high.size else 0.0
                top1_mean = float(top1.mean()) if top1.size else 0.0

                rec = {
                    "iter": it,
                    "rollout_idx": rollout_idx,
                    "seed": seed_base + it * k + i,
                    "token_ids": list(o.token_ids),
                    "text": o.text,
                    "finish_reason": o.finish_reason,
                    "grade": 1 if grade else 0,
                    "H_high_mean": H_mean,
                    "top1_p_mean": top1_mean,
                    "n_tokens": len(o.token_ids),
                }

                if not grade:
                    # Feedback `f`: re-execute this rollout's program with
                    # diagnostics kept. Only failures need it, and only
                    # failures are trained on. Under feedback_mode="binary"
                    # the diagnosis still runs but only the bare verdict is
                    # rendered into `f` -- see ttt/ttt/code_feedback.py.
                    try:
                        fb_text, diag = build_code_feedback(
                            o.text or "", prob["gold_answer"], args.dataset,
                            **fb_cfg,
                        )
                    except Exception as e:  # never kill the job over feedback
                        print(
                            f"[uc-sdpo] WARN pid={pid} iter={it} rollout={i}: "
                            f"feedback generation failed ({type(e).__name__}: "
                            f"{e}); falling back to the bare verdict",
                            flush=True,
                        )
                        fb_text = ("Verdict: WRONG ANSWER. Your program did "
                                   "not solve the problem.")
                        diag = {"status": "feedback_error", "n_passed": 0,
                                "n_total": 0}
                    suffix = build_sdpo_suffix(fb_text)
                    teacher_prompt = splice_privileged_prompt(
                        prob["problem"], suffix,
                    )
                    teacher_prompt_ids = tok(
                        teacher_prompt, add_special_tokens=True,
                    )["input_ids"]
                    max_teacher_prompt = max(
                        max_teacher_prompt, len(teacher_prompt_ids),
                    )
                    failed_rollouts.append({
                        "token_ids": list(o.token_ids),
                        "teacher_prompt_ids": teacher_prompt_ids,
                    })
                    fb_statuses.append(str(diag.get("status", "?")))
                    rec["feedback_status"] = diag.get("status")
                    rec["feedback_n_passed"] = diag.get("n_passed")
                    rec["feedback_n_total"] = diag.get("n_total")
                    rec["feedback_text"] = fb_text
                    rec["feedback_mode"] = feedback_mode
                    rec["teacher_prompt_tokens"] = len(teacher_prompt_ids)

                append_jsonl(rollouts_file, rec)
                step_grades.append(1 if grade else 0)
                step_H_mean.append(H_mean)
                step_top1.append(top1_mean)
                step_texts.append(o.text or "")
                step_n_tokens.append(len(o.token_ids))

            any_correct = any(g == 1 for g in step_grades)
            if any_correct:
                append_jsonl(train_log_file, {
                    "iter": it,
                    "n_sampled": k,
                    "n_correct": sum(step_grades),
                    "n_failed": k - sum(step_grades),
                    "loss": None, "loss_sdpo": None, "loss_kl": None,
                    "stopped": True,
                    "rollout_grades": step_grades,
                    "rollout_H_high_mean": step_H_mean,
                    "rollout_top1_p_mean": step_top1,
                })
                print(
                    f"[uc-sdpo] pid={pid} iter {it + 1}: got "
                    f"{sum(step_grades)}/{k} correct — next problem",
                    flush=True,
                )
                solved = True
                break

            iter_degraded, deg_flags = iteration_degraded(
                step_texts, rollout_n_tokens=step_n_tokens,
            )
            if iter_degraded:
                append_jsonl(train_log_file, {
                    "iter": it,
                    "n_sampled": k,
                    "n_correct": 0,
                    "n_failed": k,
                    "loss": None, "loss_sdpo": None, "loss_kl": None,
                    "stopped": True,
                    "stop_reason": "degraded",
                    "rollout_grades": step_grades,
                    "rollout_H_high_mean": step_H_mean,
                    "rollout_top1_p_mean": step_top1,
                    "rollout_degraded": deg_flags,
                })
                print(
                    f"[uc-sdpo] pid={pid} iter {it + 1}: degraded "
                    f"({sum(deg_flags)}/{k} rollouts) — early stop, "
                    f"skipping post-eval",
                    flush=True,
                )
                degraded_stop = True
                break

            losses = _sdpo_update(
                hf, optimizer, prompt_ids, failed_rollouts, max_seq_len,
                micro_batch, max_grad_norm, kl_weight, kl_chunk, device,
                divergence, ema,
            )
            hf.save_pretrained(adapter_dir)
            append_jsonl(train_log_file, {
                "iter": it,
                "n_sampled": k,
                "n_correct": 0,
                "n_failed": k,
                "loss": losses["loss"],
                "loss_sdpo": losses["sdpo"],
                "loss_kl": losses["kl"],
                "kl_weight": kl_weight,
                "teacher_ema": teacher_ema,
                "teacher_drift": losses.get("teacher_drift"),
                "stopped": False,
                "feedback_statuses": fb_statuses,
                "rollout_grades": step_grades,
                "rollout_H_high_mean": step_H_mean,
                "rollout_top1_p_mean": step_top1,
            })
            print(
                f"[uc-sdpo] pid={pid} iter {it + 1}/{max_iters} all wrong "
                f"loss={losses['loss']:.4f} sdpo={losses['sdpo']:.4f} "
                f"kl={losses['kl']:.4f} (D={divergence}, β={kl_weight}) "
                f"fb={','.join(fb_statuses)}",
                flush=True,
            )

        atomic_write_json(pdir / "outcome.json", {
            "pid": pid,
            "solved": solved,
            "degraded_stop": degraded_stop,
            "iters_used": iters_used,
            "max_iters": max_iters,
            "k": k,
            "kl_weight": kl_weight,
            "divergence": divergence,
            "max_teacher_prompt_tokens": max_teacher_prompt,
        })

        if eval_enabled and degraded_stop:
            print(
                f"[uc-sdpo] pid={pid} skipping post-eval (training stopped "
                f"on degradation; saved adapter is suspect)",
                flush=True,
            )
            done_file.write_text("done\n")
            continue

        if eval_enabled:
            train_metrics = compute_training_metrics_from_rollouts(rollouts_file)
            problem_seed = eval_seed_base + p_idx * eval_seed_stride
            lora_id_counter += 1
            post_metrics = run_post_eval_adaptive(
                llm, SamplingParams, LoRARequest,
                prompt=prob["problem"], gold_answer=prob["gold_answer"],
                pdir=pdir, sampling_cfg=scfg,
                max_samples=max_eval_samples,
                eval_batch_size=eval_batch_size,
                seed_base=problem_seed,
                adapter_dir=adapter_dir, lora_int_id=lora_id_counter,
                lora_name=f"pid_{pid}_post", tag="post",
                dataset=args.dataset,
                stop_token_ids=stop_token_ids,
            )
            n_updates = (iters_used - 1) if solved else iters_used
            ttt_meta = {
                "iters_used": iters_used, "max_iters": max_iters,
                "k": k, "solved": int(solved),
                "n_updates": n_updates, "kl_weight": kl_weight,
            }
            base_info = base_lookup.get(pid)
            summary = write_per_problem_summary(
                pdir, train_metrics, post_metrics, ttt_meta, base=base_info,
            )
            base_fci = (base_info or {}).get("first_correct_idx") if base_info else None
            print(
                f"[uc-sdpo] pid={pid} base_fci={base_fci} | "
                f"train: solved={train_metrics['solve_train']} "
                f"first_correct@{train_metrics['first_correct_idx_train']} "
                f"of {train_metrics['n_train_samples']} | "
                f"post: solved={post_metrics['solve']} "
                f"first_correct@{post_metrics['first_correct_idx']} "
                f"of {post_metrics['n_samples_taken']}/{max_eval_samples} | "
                f"lift_vs_base={summary.get('lift_vs_base')} "
                f"newly_solved={summary['newly_solved']} regressed={summary['regressed']}",
                flush=True,
            )
            batch_buffer.append(summary)
            if len(batch_buffer) >= local_batch_size:
                agg = write_local_batch_summary(run_root, batch_idx, batch_buffer)
                print(
                    f"[uc-sdpo] batch_{batch_idx:04d} "
                    f"solve_train={agg['solve_rate_train']:.2f} "
                    f"solve_post={agg['solve_rate_post']:.2f} "
                    f"newly_solved={agg['n_newly_solved']}/{agg['n_problems']} "
                    f"regressed={agg['n_regressed']}/{agg['n_problems']}",
                    flush=True,
                )
                batch_idx += 1
                batch_buffer = []

        done_file.write_text("done\n")
        print(
            f"[uc-sdpo] done pid={pid} solved={solved} iters={iters_used}/{max_iters}",
            flush=True,
        )

    if eval_enabled and batch_buffer:
        agg = write_local_batch_summary(run_root, batch_idx, batch_buffer)
        print(
            f"[uc-sdpo] batch_{batch_idx:04d} (partial, n={agg['n_problems']}) "
            f"solve_train={agg['solve_rate_train']:.2f} "
            f"solve_post={agg['solve_rate_post']:.2f}",
            flush=True,
        )

    if eval_enabled:
        run_agg = write_run_eval_summary(run_root)
        if run_agg["n_problems"]:
            print(
                f"[uc-sdpo] run_summary n={run_agg['n_problems']} "
                f"solve_train={run_agg['solve_rate_train']:.2f} "
                f"solve_post={run_agg['solve_rate_post']:.2f} "
                f"newly_solved={run_agg['n_newly_solved']} "
                f"regressed={run_agg['n_regressed']}",
                flush=True,
            )

    print("[uc-sdpo] all done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
