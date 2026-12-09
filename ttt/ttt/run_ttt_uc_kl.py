"""Until-correct TTT with NL + KL anchor (UC-KL variant).

Same loop as run_ttt_uc.py. The only difference is in the per-update
training step: in addition to the NL loss on failed-rollout tokens, we
add a KL term against the *base policy* (LoRA-disabled forward) to
anchor the adapter and prevent degeneration of generated responses.

    L = L_NL + kl_loss.weight * L_KL

The reference policy is the same HF model with PEFT adapters turned off
via `hf.disable_adapter()` — no second copy of the 7B model in memory.
"""

from __future__ import annotations

import os
import shutil
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import json
import re
import sys
from collections import Counter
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
from ttt.ttt.nl_loss import kl_loss, nl_loss
from ttt.utils.io import append_jsonl, atomic_write_json

REPO_ROOT = Path(__file__).resolve().parents[2]


def _reset_lora(model) -> None:
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, LoraLayer):
                m.reset_lora_parameters("default", init_lora_weights=True)


_BOXED_RE = re.compile(r"\\boxed\{")


def _extract_mode(text: str) -> str:
    """Failure-mode key for a rollout: its final \\boxed answer, normalized.

    Falls back to the last number in the tail, else "(none)". Keys are only
    used for counting/weighting, so cheap lexical normalization suffices —
    a missed equivalence (e.g. 1/2 vs \\frac{1}{2}) merely splits one mode
    into two and softens the weighting; it can't corrupt training.
    """
    last = None
    for m in _BOXED_RE.finditer(text):
        i = m.end()
        depth, j = 1, i
        while j < len(text) and depth:
            if text[j] == "{":
                depth += 1
            elif text[j] == "}":
                depth -= 1
            j += 1
        last = text[i:j - 1]
    if last is None:
        nums = re.findall(r"-?\d+(?:\.\d+)?", text[-300:])
        return f"num:{nums[-1]}" if nums else "(none)"
    s = last.replace(" ", "").replace("\\!", "").replace("\\,", "")
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\dfrac", "\\frac").replace("\\ ", "")
    return s[:200]


def _mode_counts_init(rollouts_file: Path, modes_file: Path) -> Counter:
    """Restore the per-problem failure-mode counter.

    Prefers the persisted modes.json; falls back to rebuilding from
    rollouts.jsonl (grade==0 entries) so old/interrupted runs resume with
    the correct visit counts rather than silently restarting from zero.
    """
    if modes_file.exists():
        try:
            return Counter(json.loads(modes_file.read_text()))
        except Exception:
            pass
    counts: Counter = Counter()
    if rollouts_file.exists():
        for ln in rollouts_file.read_text().splitlines():
            if not ln:
                continue
            try:
                r = json.loads(ln)
            except json.JSONDecodeError:
                continue
            if int(r.get("grade", 0)) == 0:
                counts[r.get("mode") or _extract_mode(r.get("text", ""))] += 1
    return counts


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


def _build_batch(
    failed: list[dict], prompt_ids: list[int], max_seq_len: int, device: torch.device,
) -> dict:
    seqs, masks = [], []
    P = len(prompt_ids)
    for r in failed:
        comp = list(r["token_ids"])
        if P + len(comp) <= max_seq_len:
            toks = prompt_ids + comp
            m = [0.0] * P + [1.0] * len(comp)
        elif P < max_seq_len:
            # preserve the FULL prompt; trim only the front of the completion
            # so the question stays in context for the loss/update.
            keep = max_seq_len - P
            comp = comp[-keep:]
            toks = prompt_ids + comp
            m = [0.0] * P + [1.0] * len(comp)
        else:
            # pathological: prompt alone exceeds budget -> keep the last
            # max_seq_len tokens of (prompt+completion) (legacy behaviour).
            full = prompt_ids + comp
            fullm = [0.0] * P + [1.0] * len(comp)
            toks = full[-max_seq_len:]
            m = fullm[-max_seq_len:]
        seqs.append(toks)
        masks.append(m)
    max_len = max(len(s) for s in seqs)
    B = len(seqs)
    ids = torch.zeros(B, max_len, dtype=torch.long)
    attn = torch.zeros(B, max_len, dtype=torch.long)
    mask = torch.zeros(B, max_len, dtype=torch.float32)
    for i, (s, m) in enumerate(zip(seqs, masks)):
        L = len(s)
        ids[i, :L] = torch.tensor(s, dtype=torch.long)
        attn[i, :L] = 1
        mask[i, :L] = torch.tensor(m, dtype=torch.float32)
    return {
        "input_ids": ids.to(device),
        "attention_mask": attn.to(device),
        "mask": mask.to(device),
        # per-rollout w_i; 1.0 unless the runner attached a weight
        # (e.g. mode_count carving)
        "weights": torch.tensor(
            [float(r.get("weight", 1.0)) for r in failed],
            dtype=torch.float32, device=device,
        ),
    }


def _nl_kl_update(
    hf, optimizer, prompt_ids, failed, max_seq_len, micro_batch,
    prob_clip, max_grad_norm, kl_weight, kl_chunk, device,
) -> dict:
    """One optimizer step of L_NL + β·L_KL on the failed rollouts."""
    hf.train()
    if not failed:
        hf.eval()
        return {"loss": 0.0, "nl": 0.0, "kl": 0.0}

    optimizer.zero_grad(set_to_none=True)
    total_nl, total_kl, total_combined, total_items = 0.0, 0.0, 0.0, len(failed)

    for start in range(0, len(failed), micro_batch):
        mb_failed = failed[start:start + micro_batch]
        batch = _build_batch(mb_failed, prompt_ids, max_seq_len, device)

        # Reference forward (LoRA OFF, no grad). Done first so we can free
        # ref_logits before/after if needed; here we keep them for the KL.
        with torch.no_grad():
            with hf.disable_adapter():
                ref_out = hf(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                )
                ref_logits = ref_out.logits[:, :-1, :].detach()

        # Policy forward (LoRA ON, with grad).
        out = hf(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
        pol_logits = out.logits[:, :-1, :]
        labels = batch["input_ids"][:, 1:]
        mask = batch["mask"][:, 1:]

        nl_val, _ = nl_loss(
            pol_logits, labels, mask, batch["weights"], prob_clip=prob_clip,
        )
        if kl_weight > 0.0:
            kl_val, _ = kl_loss(
                pol_logits, ref_logits, mask, batch["weights"],
                chunk_size=kl_chunk,
            )
        else:
            kl_val = torch.zeros((), device=device)

        loss = nl_val + kl_weight * kl_val
        # Scale each micro-batch by its share of TOTAL rollout weight, not
        # its share of the count: nl_loss/kl_loss normalize by the in-batch
        # weight sum, so at micro_batch_size=1 per-rollout weights would
        # otherwise cancel exactly. With this scaling the full-batch gradient
        # is sum_i w_i * grad_i / sum_i w_i for any micro-batch size, and it
        # reduces to the old len/total when all weights are 1.
        total_w = sum(float(r.get("weight", 1.0)) for r in failed)
        mb_w = sum(float(r.get("weight", 1.0)) for r in mb_failed)
        mb_weight = mb_w / max(total_w, 1e-8)
        (loss * mb_weight).backward()

        total_nl += float(nl_val.item()) * len(mb_failed)
        total_kl += float(kl_val.item()) * len(mb_failed)
        total_combined += float(loss.item()) * len(mb_failed)

        # Free the largest tensors before the next micro-batch.
        del ref_logits, pol_logits, out

    torch.nn.utils.clip_grad_norm_(
        [p for p in hf.parameters() if p.requires_grad], max_norm=max_grad_norm,
    )
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    hf.eval()
    return {
        "loss": total_combined / total_items,
        "nl": total_nl / total_items,
        "kl": total_kl / total_items,
    }


def _clean_stale_problem_state(
    rollouts_file: Path, train_log_file: Path, entropy_dir: Path,
) -> None:
    for path in (rollouts_file, train_log_file):
        if path.exists():
            path.unlink()
    for path in entropy_dir.glob("iter_*__rollout_*.npz"):
        path.unlink()


def _trim_iter_artifacts(
    rollouts_file: Path, entropy_dir: Path, drop_iter_ge: int,
) -> None:
    """Drop any rollouts/entropy files at iter >= drop_iter_ge.

    Used during resume to clean up a crashed mid-iter: rollouts may have
    been appended to rollouts.jsonl and entropy .npz files written, but
    train_log got no entry (so the iter was not "completed"). We rewrite
    rollouts.jsonl keeping only iters strictly below ``drop_iter_ge`` and
    unlink entropy files at iter >= drop_iter_ge.
    """
    if rollouts_file.exists():
        kept: list[str] = []
        with rollouts_file.open() as f:
            for line in f:
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                if int(r.get("iter", -1)) < drop_iter_ge:
                    kept.append(line)
        rollouts_file.write_text("".join(kept))
    for path in entropy_dir.glob("iter_*__rollout_*.npz"):
        m = re.match(r"iter_(\d+)__rollout_", path.name)
        if m and int(m.group(1)) >= drop_iter_ge:
            path.unlink()


def _detect_resume(
    rollouts_file: Path, train_log_file: Path,
    entropy_dir: Path, adapter_dir: Path,
) -> tuple[str, int]:
    """Inspect on-disk state for a problem and decide how to start.

    Returns (mode, resume_iter):
      - ("fresh", 0): no usable prior state; caller wipes everything and
        runs ``range(0, max_iters)`` after ``_reset_lora``.
      - ("resume", N): train_log's last entry has stopped=False at iter N-1;
        caller leaves state files in place, calls ``_load_lora_from_disk``,
        and runs ``range(N, max_iters)``. Any orphan rollouts/entropy at
        iter >= N are trimmed before returning.
      - ("done", last_iter): train_log's last entry has stopped=True
        (solved or degraded). The DONE file was never written, but the
        run effectively terminated. Caller writes DONE and skips.
    """
    if not (
        rollouts_file.exists() and train_log_file.exists() and adapter_dir.exists()
    ):
        return ("fresh", 0)
    last_iter = -1
    last_stopped = False
    try:
        with train_log_file.open() as f:
            for line in f:
                r = json.loads(line)
                last_iter = int(r.get("iter", -1))
                last_stopped = bool(r.get("stopped", False))
    except Exception:
        return ("fresh", 0)
    if last_iter < 0:
        return ("fresh", 0)
    if last_stopped:
        return ("done", last_iter)
    resume_iter = last_iter + 1
    _trim_iter_artifacts(rollouts_file, entropy_dir, drop_iter_ge=resume_iter)
    return ("resume", resume_iter)


def _load_lora_from_disk(hf, adapter_dir: Path) -> None:
    """Restore LoRA weights from ``adapter_dir`` into the in-process HF model.

    Replaces the call to ``_reset_lora`` when resuming a partially-trained
    problem: the saved adapter on disk is the source of truth (last NL+KL
    update before the crash), so we load it back into the active PeftModel
    rather than re-initialising.
    """
    from peft import set_peft_model_state_dict
    from peft.utils import load_peft_weights
    sd = load_peft_weights(str(adapter_dir))
    set_peft_model_state_dict(hf, sd)


def _optim_state_path(pdir: Path) -> Path:
    return pdir / "optimizer_state.pt"


def _save_optim_state(optimizer, pdir: Path) -> None:
    """Persist optimizer (Adam) state atomically, in sync with the adapter."""
    path = _optim_state_path(pdir)
    tmp = path.with_suffix(".pt.tmp")
    torch.save(optimizer.state_dict(), tmp)
    os.replace(tmp, path)


def _save_adapter_atomic(hf, adapter_dir: Path) -> None:
    """Write adapter files via a sibling tmp dir + per-file os.replace() so a
    mid-save kill (walltime) can never leave a truncated
    adapter_model.safetensors for the next resume to trip over."""
    tmp_dir = adapter_dir.parent / (adapter_dir.name + ".tmp")
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    hf.save_pretrained(str(tmp_dir))
    adapter_dir.mkdir(exist_ok=True)
    for f in sorted(tmp_dir.iterdir()):
        os.replace(f, adapter_dir / f.name)
    shutil.rmtree(tmp_dir, ignore_errors=True)


def _load_optim_state(optimizer, pdir: Path, device: torch.device) -> bool:
    """Restore optimizer state on resume. Returns True if loaded."""
    path = _optim_state_path(pdir)
    if not path.exists():
        return False
    try:
        optimizer.load_state_dict(torch.load(path, map_location=device))
        return True
    except Exception as e:
        print(f"[uc-kl] WARN: could not load optimizer state from "
              f"{path}: {e} — starting optimizer cold", flush=True)
        return False


def _reconstruct_outcome(pdir: Path, train_log_file: Path) -> dict:
    """Recover (solved, degraded_stop, iters_used) for a problem whose training
    already terminated, preferring outcome.json then the train_log tail."""
    oc_file = pdir / "outcome.json"
    if oc_file.exists():
        try:
            o = json.loads(oc_file.read_text())
            return {"solved": bool(o.get("solved", False)),
                    "degraded_stop": bool(o.get("degraded_stop", False)),
                    "iters_used": int(o.get("iters_used", 0))}
        except Exception:
            pass
    solved = degraded = False
    last_iter = -1
    try:
        with train_log_file.open() as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                last_iter = int(r.get("iter", last_iter))
                if int(r.get("n_correct", 0)) > 0:
                    solved = True
                if r.get("stop_reason") == "degraded":
                    degraded = True
    except Exception:
        pass
    return {"solved": solved, "degraded_stop": degraded,
            "iters_used": last_iter + 1}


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
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--config", default=str(REPO_ROOT / "configs/ttt_uc_kl.yaml"))
    ap.add_argument("--problem-ids", nargs="+", default=None)
    ap.add_argument("--problem-limit", type=int, default=None)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=None)
    ap.add_argument("--source-run", default=None)
    ap.add_argument("--kl-weight", type=float, default=None,
                    help="override kl_loss.weight from config")
    ap.add_argument("--max-model-len", type=int, default=None,
                    help="override sampling.max_model_len from config")
    ap.add_argument("--max-new-tokens", type=int, default=None,
                    help="override sampling.max_new_tokens from config")
    ap.add_argument("--temperature", type=float, default=None,
                    help="override sampling.temperature from config")
    ap.add_argument("--top-p", type=float, default=None,
                    help="override sampling.top_p from config")
    ap.add_argument("--prompt-format", type=str, default=None,
                    choices=[None, "raw", "qwen_chat", "olmo_chat"],
                    help="wrap math problems in a chat template")
    ap.add_argument("--base-stats", type=str, default=None,
                    help="path to base-model first-correct-idx stats JSON "
                         "(produced by "
                         "scripts/analyze/_base_first_correct_for_hard_set.py); "
                         "when provided, eval_summary.json includes a `base` "
                         "block and `lift_vs_base` for each pid")
    ap.add_argument("--lora-r", type=int, default=None,
                    help="override lora.r from config")
    ap.add_argument("--lora-alpha", type=int, default=None,
                    help="override lora.alpha from config")
    ap.add_argument("--lora-layers", type=str, default=None,
                    help="override lora.layers_to_transform; one of "
                         "'full'/'all'/'none' (None = all layers), or a comma-"
                         "separated list of int indices (e.g. '27,28,29,30')")
    ap.add_argument("--lr", type=float, default=None,
                    help="override optim.lr from config")
    ap.add_argument("--max-iters", type=int, default=None,
                    help="override loop.max_iters from config")
    ap.add_argument("--k", type=int, default=None,
                    help="override loop.k (rollouts per step) from config")
    ap.add_argument("--max-seq-len", type=int, default=None,
                    help="override optim.max_seq_len (training context window)")
    ap.add_argument("--max-lora-rank", type=int, default=None,
                    help="override sampling.max_lora_rank (vLLM); must be >= lora.r")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    if args.max_model_len is not None:
        cfg["sampling"]["max_model_len"] = int(args.max_model_len)
    if args.max_new_tokens is not None:
        cfg["sampling"]["max_new_tokens"] = int(args.max_new_tokens)
    if args.temperature is not None:
        cfg["sampling"]["temperature"] = float(args.temperature)
    if args.top_p is not None:
        cfg["sampling"]["top_p"] = float(args.top_p)

    kl_cfg = cfg.get("kl_loss", {}) or {}
    kl_weight = float(args.kl_weight) if args.kl_weight is not None else float(kl_cfg.get("weight", 0.1))
    kl_chunk = int(kl_cfg.get("chunk_size", 1024))

    # Training-config overrides (lora / lr / k / iters) for tuning sweeps.
    if args.lora_r is not None:
        cfg["lora"]["r"] = int(args.lora_r)
    if args.lora_alpha is not None:
        cfg["lora"]["alpha"] = int(args.lora_alpha)
    if args.lora_layers is not None:
        s = args.lora_layers.strip().lower()
        if s in ("full", "all", "none"):
            cfg["lora"]["layers_to_transform"] = None
        else:
            cfg["lora"]["layers_to_transform"] = [
                int(x) for x in args.lora_layers.split(",") if x.strip()
            ]
    if args.lr is not None:
        cfg["optim"]["lr"] = float(args.lr)
    if args.k is not None:
        cfg["loop"]["k"] = int(args.k)
    if args.max_seq_len is not None:
        cfg["optim"]["max_seq_len"] = int(args.max_seq_len)
    if args.max_iters is not None:
        cfg["loop"]["max_iters"] = int(args.max_iters)
    if args.max_lora_rank is not None:
        cfg["sampling"]["max_lora_rank"] = int(args.max_lora_rank)
    if int(cfg["sampling"].get("max_lora_rank", 0)) < int(cfg["lora"]["r"]):
        cfg["sampling"]["max_lora_rank"] = int(cfg["lora"]["r"])

    run_root = REPO_ROOT / "runs" / args.run_name
    run_root.mkdir(parents=True, exist_ok=True)
    atomic_write_json(run_root / "meta.json", {
        "pipeline": "until_correct_kl",
        "model": args.model,
        "dataset": args.dataset,
        "k": cfg["loop"]["k"],
        "max_iters": cfg["loop"]["max_iters"],
        "sampling": cfg["sampling"],
        "nl_loss": cfg["nl_loss"],
        "kl_loss": {**kl_cfg, "weight": kl_weight, "chunk_size": kl_chunk},
        "lora": cfg["lora"],
        "optim": cfg["optim"],
    })

    problems = _problems_to_process(args)
    print(f"[uc-kl] will process {len(problems)} problems (kl_weight={kl_weight})", flush=True)
    if not problems:
        return 0

    base_lookup: dict[str, dict] = {}
    if args.base_stats:
        try:
            base_doc = json.loads(Path(args.base_stats).read_text())
            base_lookup = base_doc.get("per_problem", {}) or {}
            print(
                f"[uc-kl] base stats: {len(base_lookup)} pids from "
                f"{args.base_stats}",
                flush=True,
            )
        except Exception as e:
            print(
                f"[uc-kl] WARN: could not load base stats from "
                f"{args.base_stats}: {e}", flush=True,
            )

    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    scfg = cfg["sampling"]
    from ttt.sampling.stop_on_boxed_loop import BoxedLoopStopper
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
        logits_processors=[BoxedLoopStopper],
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

    vocab_size = hf.config.vocab_size
    k = int(cfg["loop"]["k"])
    max_iters = int(cfg["loop"]["max_iters"])
    max_new = int(scfg["max_new_tokens"])
    seed_base = int(scfg["seed_base"])
    logprobs_top_k = int(scfg["logprobs_top_k"])
    micro_batch = int(cfg["optim"]["micro_batch_size"])
    max_seq_len = int(cfg["optim"]["max_seq_len"])
    prob_clip = float(cfg["nl_loss"]["prob_clip"])
    max_grad_norm = float(cfg["optim"]["max_grad_norm"])
    # "uniform" (default) or "mode_count": weight each failed rollout by
    # (visit count of its final-answer failure mode)^gamma, mean-normalized,
    # so the NL carve concentrates on the failure mode that currently
    # dominates the policy's mass (mode-elimination search).
    weight_scheme = str(cfg["nl_loss"].get("weight_scheme", "uniform"))
    mode_gamma = float(cfg["nl_loss"].get("mode_gamma", 1.0))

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

    def do_post_eval(pdir, prob, pid, solved, iters_used, p_idx):
        """Run (or resume) post-eval for one problem; write eval_summary.json.
        Shared by the training path and the 'done' resume path."""
        nonlocal lora_id_counter
        train_metrics = compute_training_metrics_from_rollouts(
            pdir / "rollouts.jsonl")
        problem_seed = eval_seed_base + p_idx * eval_seed_stride
        lora_id_counter += 1
        post_metrics = run_post_eval_adaptive(
            llm, SamplingParams, LoRARequest,
            prompt=prob["problem"], gold_answer=prob["gold_answer"],
            pdir=pdir, sampling_cfg=scfg,
            max_samples=max_eval_samples,
            eval_batch_size=eval_batch_size,
            seed_base=problem_seed,
            adapter_dir=pdir / "adapter", lora_int_id=lora_id_counter,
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
            f"[uc-kl] pid={pid} base_fci={base_fci} | "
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
        return summary

    for p_idx, prob in enumerate(problems):
        pid = prob["id"]
        pdir = run_root / pid
        pdir.mkdir(parents=True, exist_ok=True)
        done_file = pdir / "DONE"
        if done_file.exists():
            print(f"[uc-kl] skip pid={pid} (already DONE)", flush=True)
            continue

        atomic_write_json(pdir / "problem.json", prob)
        rollouts_file = pdir / "rollouts.jsonl"
        train_log_file = pdir / "train_log.jsonl"
        entropy_dir = pdir / "entropy"
        entropy_dir.mkdir(exist_ok=True)
        adapter_dir = pdir / "adapter"

        mode, resume_iter = _detect_resume(
            rollouts_file, train_log_file, entropy_dir, adapter_dir,
        )
        if mode == "done":
            # Training already terminated; finish post-eval if it was interrupted.
            oc = _reconstruct_outcome(pdir, train_log_file)
            eval_done = (pdir / "eval_summary.json").exists()
            if (not eval_enabled) or oc["degraded_stop"] or eval_done:
                print(
                    f"[uc-kl] pid={pid} prior run terminated "
                    f"(solved={oc['solved']} degraded={oc['degraded_stop']} "
                    f"eval_done={eval_done}) — writing DONE",
                    flush=True,
                )
                done_file.write_text("done\n")
                continue
            print(
                f"[uc-kl] pid={pid} prior training solved at iter "
                f"{oc['iters_used']} but post-eval incomplete — resuming eval",
                flush=True,
            )
            summary = do_post_eval(
                pdir, prob, pid, oc["solved"], oc["iters_used"], p_idx)
            batch_buffer.append(summary)
            if len(batch_buffer) >= local_batch_size:
                write_local_batch_summary(run_root, batch_idx, batch_buffer)
                batch_idx += 1
                batch_buffer = []
            done_file.write_text("done\n")
            continue
        if mode == "fresh":
            _clean_stale_problem_state(rollouts_file, train_log_file, entropy_dir)

        if mode == "resume":
            print(
                f"[uc-kl] ({p_idx + 1}/{len(problems)}) pid={pid} "
                f"resuming from iter {resume_iter}",
                flush=True,
            )
        else:
            print(f"[uc-kl] ({p_idx + 1}/{len(problems)}) pid={pid}", flush=True)

        if mode == "resume":
            _load_lora_from_disk(hf, adapter_dir)
        else:
            _reset_lora(hf)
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
        if mode == "resume":
            if _load_optim_state(optimizer, pdir, device):
                print(f"[uc-kl] pid={pid} restored optimizer state "
                      f"(Adam moments) from disk", flush=True)
            else:
                print(f"[uc-kl] pid={pid} no optimizer state on disk — "
                      f"optimizer starts cold (LoRA weights still resumed)",
                      flush=True)
        prompt_ids = tok(prob["problem"], add_special_tokens=True)["input_ids"]
        modes_file = pdir / "modes.json"
        mode_counts: Counter = Counter()
        if weight_scheme == "mode_count":
            if mode == "resume":
                mode_counts = _mode_counts_init(rollouts_file, modes_file)
                print(f"[uc-kl] pid={pid} restored {sum(mode_counts.values())} "
                      f"failure-mode visits over {len(mode_counts)} modes",
                      flush=True)
            elif modes_file.exists():
                modes_file.unlink()
        if mode != "resume":
            _save_adapter_atomic(hf, adapter_dir)
            # Co-save tokenizer so vLLM's get_lora_tokenizer(adapter_dir) loads
            # the fast tokenizer instead of falling back to DiaTokenizer (which
            # raises UnicodeEncodeError on lone-surrogate byte tokens).
            tok.save_pretrained(adapter_dir)

        solved = False
        degraded_stop = False
        iters_used = resume_iter
        for it in range(resume_iter, max_iters):
            iters_used = it + 1
            lora_id_counter += 1
            lora_req = LoRARequest(
                lora_name=f"pid_{pid}_it{it}",
                lora_int_id=lora_id_counter,
                lora_path=str(adapter_dir),
            )
            from ttt.sampling.stop_on_boxed_loop import EXTRA_ARG_KEY
            params_list = [SamplingParams(
                n=1,
                temperature=scfg["temperature"],
                top_p=scfg["top_p"],
                top_k=scfg["top_k"],
                max_tokens=max_new,
                logprobs=logprobs_top_k,
                seed=seed_base + it * k + i,
                stop_token_ids=stop_token_ids,
                extra_args={EXTRA_ARG_KEY: 10},
            ) for i in range(k)]
            outputs = llm.generate(
                [prob["problem"]] * k, params_list,
                use_tqdm=False, lora_request=lora_req,
            )

            step_grades, step_H_mean, step_top1 = [], [], []
            step_texts: list[str] = []
            step_n_tokens: list[int] = []
            failed_rollouts: list[dict] = []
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
                grade = _grade_one(o.text, prob["gold_answer"], dataset=args.dataset)
                H_mean = float(H_high.mean()) if H_high.size else 0.0
                top1_mean = float(top1.mean()) if top1.size else 0.0
                fmode = _extract_mode(o.text or "")
                append_jsonl(rollouts_file, {
                    "iter": it,
                    "rollout_idx": rollout_idx,
                    "seed": seed_base + it * k + i,
                    "token_ids": list(o.token_ids),
                    "text": o.text,
                    "finish_reason": o.finish_reason,
                    "grade": 1 if grade else 0,
                    "mode": fmode,
                    "H_high_mean": H_mean,
                    "top1_p_mean": top1_mean,
                    "n_tokens": len(o.token_ids),
                })
                step_grades.append(1 if grade else 0)
                step_H_mean.append(H_mean)
                step_top1.append(top1_mean)
                step_texts.append(o.text or "")
                step_n_tokens.append(len(o.token_ids))
                if not grade:
                    failed_rollouts.append(
                        {"token_ids": list(o.token_ids), "mode": fmode})

            any_correct = any(g == 1 for g in step_grades)
            if any_correct:
                append_jsonl(train_log_file, {
                    "iter": it,
                    "n_sampled": k,
                    "n_correct": sum(step_grades),
                    "n_failed": k - sum(step_grades),
                    "loss": None, "loss_nl": None, "loss_kl": None,
                    "stopped": True,
                    "rollout_grades": step_grades,
                    "rollout_H_high_mean": step_H_mean,
                    "rollout_top1_p_mean": step_top1,
                })
                print(
                    f"[uc-kl] pid={pid} iter {it + 1}: got "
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
                    "loss": None, "loss_nl": None, "loss_kl": None,
                    "stopped": True,
                    "stop_reason": "degraded",
                    "rollout_grades": step_grades,
                    "rollout_H_high_mean": step_H_mean,
                    "rollout_top1_p_mean": step_top1,
                    "rollout_degraded": deg_flags,
                })
                print(
                    f"[uc-kl] pid={pid} iter {it + 1}: degraded "
                    f"({sum(deg_flags)}/{k} rollouts) — early stop, "
                    f"skipping post-eval",
                    flush=True,
                )
                degraded_stop = True
                break

            rollout_weights = None
            if weight_scheme == "mode_count" and failed_rollouts:
                # Count first, then weight: duplicates inside the current
                # batch already differentiate at iter 0. Mean-normalize so
                # the effective step size matches the uniform scheme.
                mode_counts.update(r["mode"] for r in failed_rollouts)
                raw = [float(mode_counts[r["mode"]]) ** mode_gamma
                       for r in failed_rollouts]
                mean_w = sum(raw) / len(raw)
                for r, w in zip(failed_rollouts, raw):
                    r["weight"] = w / mean_w
                rollout_weights = [round(r["weight"], 4)
                                   for r in failed_rollouts]

            losses = _nl_kl_update(
                hf, optimizer, prompt_ids, failed_rollouts,
                max_seq_len, micro_batch, prob_clip, max_grad_norm,
                kl_weight, kl_chunk, device,
            )
            # optimizer first, then adapter: kept mutually consistent; the
            # train_log append below is the commit marker.
            _save_optim_state(optimizer, pdir)
            _save_adapter_atomic(hf, adapter_dir)
            if weight_scheme == "mode_count":
                atomic_write_json(modes_file, dict(mode_counts))
            append_jsonl(train_log_file, {
                "iter": it,
                "n_sampled": k,
                "n_correct": 0,
                "n_failed": k,
                "loss": losses["loss"],
                "loss_nl": losses["nl"],
                "loss_kl": losses["kl"],
                "kl_weight": kl_weight,
                "stopped": False,
                "rollout_grades": step_grades,
                "rollout_H_high_mean": step_H_mean,
                "rollout_top1_p_mean": step_top1,
                **({"rollout_weights": rollout_weights,
                    "n_modes": len(mode_counts),
                    "top_modes": mode_counts.most_common(3)}
                   if weight_scheme == "mode_count" else {}),
            })
            print(
                f"[uc-kl] pid={pid} iter {it + 1}/{max_iters} all wrong "
                f"loss={losses['loss']:.4f} nl={losses['nl']:.4f} "
                f"kl={losses['kl']:.4f} (β={kl_weight})",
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
        })

        if eval_enabled and degraded_stop:
            print(
                f"[uc-kl] pid={pid} skipping post-eval (training stopped "
                f"on degradation; saved adapter is suspect)",
                flush=True,
            )
            done_file.write_text("done\n")
            continue

        if eval_enabled:
            summary = do_post_eval(pdir, prob, pid, solved, iters_used, p_idx)
            batch_buffer.append(summary)
            if len(batch_buffer) >= local_batch_size:
                agg = write_local_batch_summary(run_root, batch_idx, batch_buffer)
                print(
                    f"[uc-kl] batch_{batch_idx:04d} "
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
            f"[uc-kl] done pid={pid} solved={solved} iters={iters_used}/{max_iters}",
            flush=True,
        )

    if eval_enabled and batch_buffer:
        agg = write_local_batch_summary(run_root, batch_idx, batch_buffer)
        print(
            f"[uc-kl] batch_{batch_idx:04d} (partial, n={agg['n_problems']}) "
            f"solve_train={agg['solve_rate_train']:.2f} "
            f"solve_post={agg['solve_rate_post']:.2f}",
            flush=True,
        )

    if eval_enabled:
        run_agg = write_run_eval_summary(run_root)
        if run_agg["n_problems"]:
            print(
                f"[uc-kl] run_summary n={run_agg['n_problems']} "
                f"solve_train={run_agg['solve_rate_train']:.2f} "
                f"solve_post={run_agg['solve_rate_post']:.2f} "
                f"newly_solved={run_agg['n_newly_solved']} "
                f"regressed={run_agg['n_regressed']}",
                flush=True,
            )

    print("[uc-kl] all done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
