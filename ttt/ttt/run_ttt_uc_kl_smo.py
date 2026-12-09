"""Until-correct TTT with smoothed-NL + KL anchor (UC-KL-SMO variant).

Same loop as `run_ttt_uc_kl.py`. The NL term is replaced by the smoothed
unlikelihood
        L_ULsmooth = -log(1 - p_y^alpha),  alpha > 0
from `ttt.ttt.nl_loss.nl_smo_loss`. Total loss:

    L = L_ULsmooth + kl_loss.weight * L_KL

The reference policy for KL is the same HF model with PEFT adapters
turned off via `hf.disable_adapter()` — no second copy in memory.

Opt-in `selective_bounded`, `selective_smo`, and `smo_explore` configs use frozen entropy /
confidence gates with all-position KL. Their implementation lives in
`selective_update`; ordinary SMO runs retain their original update path.
`smo_explore` preserves SMO's sampled output derivative and redistributes the
negative term to a detached plausible alternative pool with inverse weights.
"""

from __future__ import annotations

import os
import shutil
import sys as _sys
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
# vLLM sleep-mode (CuMemAllocator pool), used by the full-FT path, is
# incompatible with expandable_segments. Only request expandable segments for
# the LoRA path; for --full-finetune neutralize any expandable setting here
# (must happen before CUDA init).
if "--full-finetune" not in _sys.argv:
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
else:
    for _k in ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF"):
        if "expandable_segments:True" in os.environ.get(_k, ""):
            os.environ[_k] = os.environ[_k].replace(
                "expandable_segments:True", "expandable_segments:False")

import argparse
import hashlib
import json
import math
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from peft import LoraConfig, get_peft_model
from peft.tuners.lora.layer import LoraLayer
from transformers import AutoModelForCausalLM, AutoTokenizer

from ttt.analysis.entropy import entropy_from_topk
from ttt.data.loaders import (
    _format_codeforces_prompt, _format_humaneval_prompt, _format_lcb_prompt,
    apply_prompt_format, is_code_dataset, load_problems,
)
from ttt.sampling.grade import _grade_one
from ttt.utils.degradation import iteration_degraded
from ttt.ttt.eval_pass import (
    compute_training_metrics_from_rollouts,
    run_post_eval_adaptive,
    write_local_batch_summary,
    write_per_problem_summary,
    write_run_eval_summary,
)
from ttt.ttt.nl_loss import kl_loss, nl_smo_loss
from ttt.ttt.selective_loss import parse_selective_settings
from ttt.ttt.smo_explore_loss import parse_smo_explore_settings
from ttt.ttt.selective_update import selective_kl_update
from ttt.ttt.selective_checkpoint import (
    RETRY_EXIT_CODE, SelectiveCheckpoint, deadline_reached,
)
from ttt.ttt.experiment_seed import (
    initial_state_provenance, problem_seed, seeded_adapter_initialization,
)
from ttt.utils.io import append_jsonl, atomic_write_json

REPO_ROOT = Path(__file__).resolve().parents[2]



def build_null_prompt_ids(tokenizer, prompt_format, dataset):
    """Remove query content while preserving the established task/chat frame."""
    # Reuse each task formatter so generic instructions (stdin/stdout,
    # complete-function, answer fences) survive removal of problem content.
    if dataset == "codeforces":
        question = _format_codeforces_prompt({})
    elif dataset == "humaneval_plus":
        question = _format_humaneval_prompt("")
    elif is_code_dataset(dataset):
        question = _format_lcb_prompt("", None)
    else:
        question = ""
    prompt = apply_prompt_format(question.strip(), prompt_format, is_code=is_code_dataset(dataset))
    ids = list(tokenizer(prompt, add_special_tokens=True)["input_ids"])
    if not ids:
        # A raw empty prompt has no predictor position. A tokenizer-defined
        # BOS is the only neutral fallback; never invent an EOS or text query.
        bos = tokenizer.bos_token_id
        if bos is None:
            raise ValueError("raw query-attribution scoring requires a tokenizer BOS token or a chat prompt format")
        ids = [bos]
    return ids


def _generate_selective_rollouts(llm, prompt_ids, sampling_params, lora_request):
    """Use the exact training prompt tokens and verify the returned contexts."""
    outputs = llm.generate(
        [{"prompt_token_ids": list(prompt_ids)} for _ in sampling_params],
        sampling_params, use_tqdm=False, lora_request=lora_request,
    )
    if len(outputs) != len(sampling_params):
        raise RuntimeError("Selective generation returned an incomplete rollout batch.")
    for output in outputs:
        if getattr(output, "prompt_token_ids", None) != list(prompt_ids):
            raise RuntimeError(
                "Selective generation/training prompt token IDs differ; "
                "refusing to train on altered causal prefixes."
            )
    return outputs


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
        "weights": torch.ones(B, dtype=torch.float32, device=device),
    }


def _nl_smo_kl_update(
    hf, optimizer, prompt_ids, failed, max_seq_len, micro_batch,
    alpha, prob_clip, max_grad_norm, kl_weight, kl_chunk, device,
) -> dict:
    """One optimizer step of L_ULsmooth + β·L_KL on the failed rollouts."""
    hf.train()
    if not failed:
        hf.eval()
        return {"loss": 0.0, "nl": 0.0, "kl": 0.0}

    optimizer.zero_grad(set_to_none=True)
    total_nl, total_kl, total_combined, total_items = 0.0, 0.0, 0.0, len(failed)

    for start in range(0, len(failed), micro_batch):
        mb_failed = failed[start:start + micro_batch]
        batch = _build_batch(mb_failed, prompt_ids, max_seq_len, device)

        with torch.no_grad():
            with hf.disable_adapter():
                ref_out = hf(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                )
                ref_logits = ref_out.logits[:, :-1, :].detach()

        out = hf(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
        pol_logits = out.logits[:, :-1, :]
        labels = batch["input_ids"][:, 1:]
        mask = batch["mask"][:, 1:]

        nl_val, _ = nl_smo_loss(
            pol_logits, labels, mask, batch["weights"],
            alpha=alpha, prob_clip=prob_clip,
        )
        if kl_weight > 0.0:
            kl_val, _ = kl_loss(
                pol_logits, ref_logits, mask, batch["weights"],
                chunk_size=kl_chunk,
            )
        else:
            kl_val = torch.zeros((), device=device)

        loss = nl_val + kl_weight * kl_val
        mb_weight = len(mb_failed) / total_items
        (loss * mb_weight).backward()

        total_nl += float(nl_val.item()) * len(mb_failed)
        total_kl += float(kl_val.item()) * len(mb_failed)
        total_combined += float(loss.item()) * len(mb_failed)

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
    problem: the saved adapter on disk is the source of truth (last update
    before the crash), so we load it back into the active PeftModel rather
    than re-initialising.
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
        print(f"[uc-kl-smo] WARN: could not load optimizer state from "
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


def _problems_to_process(args, problems=None) -> list[dict]:
    if problems is None:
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
    ap.add_argument("--countdown-cases", type=Path,
                    help="JSONL cases for --dataset countdown_hard")
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--output-root", default=None,
                    help="parent of run directories; selective variants default "
                         "to $SCRATCH/ttt/runs, ordinary SMO to the existing runs/")
    ap.add_argument("--config", default=str(REPO_ROOT / "configs/ttt_uc_kl_smo.yaml"))
    ap.add_argument("--tensor-parallel-size", type=int, default=None,
                    help="override the number of vLLM tensor-parallel GPUs")
    ap.add_argument("--problem-ids", nargs="+", default=None)
    ap.add_argument("--problem-limit", type=int, default=None)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=None)
    ap.add_argument("--source-run", default=None)
    ap.add_argument("--alpha", type=float, default=None,
                    help="override nl_loss.alpha from config")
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
    ap.add_argument("--seed-base", type=int, default=None,
                    help="override sampling.seed_base. Rollout seeds are "
                         "seed_base + iter*k + i, so changing it re-runs the "
                         "SAME arm on a different sampling stream -- the knob "
                         "for seed-replicate studies. Give each replicate its "
                         "own --run-name or it will resume the other's dir.")
    ap.add_argument("--prompt-format", type=str, default=None,
                    choices=[None, "raw", "qwen_chat", "olmo_chat",
                             "llama_chat"],
                    help="wrap math problems in a chat template")
    ap.add_argument("--base-stats", type=str, default=None,
                    help="path to base-model first-correct-idx stats JSON; "
                         "when provided, eval_summary.json gets `base` + "
                         "`lift_vs_base`")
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
    ap.add_argument("--full-finetune", action="store_true",
                    help="full-parameter (no-LoRA) TTT via FSDP2 + co-located "
                         "vLLM. Run under torchrun --nproc_per_node=<n_gpus>. "
                         "Ignores all --lora-* flags.")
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
    if args.seed_base is not None:
        cfg["sampling"]["seed_base"] = int(args.seed_base)
    if args.tensor_parallel_size is not None:
        cfg["sampling"]["tensor_parallel_size"] = args.tensor_parallel_size

    nl_cfg = cfg.get("nl_loss", {}) or {}
    alpha = float(args.alpha) if args.alpha is not None else float(nl_cfg.get("alpha", 0.5))
    if not (math.isfinite(alpha) and alpha > 0.0):
        print(f"[uc-kl-smo] FATAL: alpha must be > 0, got {alpha}", flush=True)
        return 2

    loss_variant = str(nl_cfg.get("variant", "nl_smo"))
    selective_settings = None
    if loss_variant in ("selective_bounded", "selective_smo", "smo_explore", "query_delta_smo"):
        try:
            settings_parser = (parse_smo_explore_settings if loss_variant == "smo_explore"
                               else parse_selective_settings)
            selective_settings = settings_parser({**nl_cfg, "alpha": alpha})
        except (TypeError, ValueError) as exc:
            print(f"[uc-kl-smo] FATAL: {exc}", flush=True)
            return 2
        if args.full_finetune:
            print("[uc-kl-smo] FATAL: selective losses currently require the "
                  "LoRA runner; --full-finetune is unsupported", flush=True)
            return 2
    elif loss_variant != "nl_smo":
        print(f"[uc-kl-smo] FATAL: unsupported nl_loss.variant {loss_variant!r}",
              flush=True)
        return 2

    kl_cfg = cfg.get("kl_loss", {}) or {}
    kl_weight = float(args.kl_weight) if args.kl_weight is not None else float(kl_cfg.get("weight", 0.1))
    kl_chunk = int(kl_cfg.get("chunk_size", 1024))
    if not math.isfinite(kl_weight) or kl_weight < 0.0 or kl_chunk < 1:
        print("[uc-kl-smo] FATAL: KL weight must be finite and nonnegative; "
              "chunk_size must be positive", flush=True)
        return 2
    if selective_settings is not None and kl_cfg.get("reference", "base") != "base":
        print("[uc-kl-smo] FATAL: selective KL reference must be 'base'", flush=True)
        return 2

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
    if cfg.get("lora") is not None and (
            int(cfg["sampling"].get("max_lora_rank", 0)) < int(cfg["lora"]["r"])):
        cfg["sampling"]["max_lora_rank"] = int(cfg["lora"]["r"])

    countdown_digest = None
    countdown_problems = None
    grade_one, degradation_guard = _grade_one, iteration_degraded
    if args.dataset == "countdown_hard":
        from ttt.benchmarks.countdown import runtime

        if args.countdown_cases is None:
            raise ValueError("Use --countdown-cases with --dataset countdown_hard")
        if selective_settings is None or cfg.get("eval", {}).get("enabled", False):
            raise ValueError("Countdown requires a selective LoRA config with post-evaluation disabled")
        payload = args.countdown_cases.read_bytes()
        countdown_digest = hashlib.sha256(payload).hexdigest()
        countdown_problems = runtime.load_problems(payload)
        grade_one, degradation_guard = runtime.grade_one, runtime.iteration_degraded
    elif args.countdown_cases is not None:
        raise ValueError("--countdown-cases requires --dataset countdown_hard")

    if args.full_finetune:
        # Full-parameter path: FSDP2 trainer + co-located vLLM (torchrun).
        # meta.json + all artifacts are written rank-guarded inside run_full_ft.
        from ttt.ttt import full_ft
        return full_ft.run_full_ft(
            args, cfg, loss_kind="smo", alpha=alpha, beta=0.0,
            nl_alpha=0.0, kl_weight=kl_weight, kl_chunk=kl_chunk, tag="smo")

    if args.output_root is not None:
        output_root = Path(args.output_root)
    elif selective_settings is not None:
        if not os.environ.get("SCRATCH"):
            print("[uc-kl-smo] FATAL: selective runs require $SCRATCH or "
                  "--output-root for run artifacts", flush=True)
            return 2
        output_root = Path(os.environ["SCRATCH"]) / "ttt" / "runs"
    else:
        output_root = REPO_ROOT / "runs"
    if selective_settings is not None and (
        Path(args.run_name).is_absolute() or ".." in Path(args.run_name).parts
    ):
        print("[uc-kl-smo] FATAL: selective run-name must be a relative path "
              "without '..'", flush=True)
        return 2
    run_root = output_root / args.run_name
    run_root.mkdir(parents=True, exist_ok=True)
    run_meta = {
        "pipeline": (f"until_correct_kl_{loss_variant}"
                     if selective_settings is not None else "until_correct_kl_smo"),
        "model": args.model,
        "dataset": args.dataset,
        "k": cfg["loop"]["k"],
        "max_iters": cfg["loop"]["max_iters"],
        "sampling": cfg["sampling"],
        "nl_loss": (selective_settings if selective_settings is not None
                    else {**nl_cfg, "alpha": alpha, "variant": "nl_smo"}),
        "kl_loss": {**kl_cfg, "weight": kl_weight, "chunk_size": kl_chunk},
        "lora": cfg["lora"],
        "optim": cfg["optim"],
    }
    if countdown_digest is not None:
        run_meta["countdown_sha256"] = countdown_digest
    if selective_settings is not None:
        run_meta["prompt_format"] = args.prompt_format
        run_meta["selective_contract"] = {
            "version": 1,
            "feedback": "failed_rollouts_only",
            "packing": "full_prompt_then_completion_prefix",
            "generation_prompt": "same_token_ids_as_training",
            "adapter_initialization": "sha256(seed_base:problem_id)_mod_2**63",
            "gate_policy": "pre_update_raw_logits_temperature_1",
            "dropout_during_update": False,
            "normalization": "original_retained_generated_tokens_per_rollout",
            "kl_positions": "all_retained_generated_tokens",
            "kl_direction": "policy_to_base",
        }
        if selective_settings["gate"]["mode"].startswith("query_attribution"):
            run_meta["selective_contract"]["query_attribution"] = {
                "version": 1,
                "score": "logp_old_with_query_minus_logp_old_null_query",
                "null_prompt": "same_system_task_chat_frame_empty_problem",
                "reference": "current_adapter_policy_pre_update_eval_frozen",
                "prefix": "identical_retained_generated_token_ids",
                "eligibility": ("strictly_positive_delta"
                                if selective_settings["gate"]["mode"] == "query_attribution"
                                else "strictly_positive_delta_and_optional_probability_cap"),
                "budget": ("all_positive_eligible_tokens"
                           if selective_settings["gate"]["mode"] == "query_attribution"
                           else "floor(top_fraction*N_generated)_no_nonpositive_fill"),
                "loss": ("SMO_on_sigmoid(delta/delta_temperature)"
                         if loss_variant == "query_delta_smo" else loss_variant),
            }
        if loss_variant == "smo_explore":
            run_meta["selective_contract"]["exploration"] = {
                "version": 1,
                "coefficient": "detached_current_unclipped_smo_sampled_logit_gradient",
                "destinations": "inverse_current_probability_on_detached_policy_base_pool",
                "pool": "union_of_policy_and_base_mass_prefixes_excluding_sampled",
            }
        meta_path = run_root / "meta.json"
        if meta_path.exists():
            previous_meta = json.loads(meta_path.read_text())
            # Increasing max_iters may extend an interrupted experiment. A
            # different objective, optimizer, or rollout law needs a new name.
            compared_keys = (
                "pipeline", "model", "dataset", "k", "sampling", "nl_loss",
                "kl_loss", "lora", "optim", "selective_contract", "prompt_format", "countdown_sha256",
            )
            changed = [key for key in compared_keys
                       if previous_meta.get(key) != run_meta.get(key)]
            if changed:
                print("[uc-kl-smo] FATAL: refusing to resume selective run "
                      f"with changed metadata: {', '.join(changed)}. "
                      "Use a new --run-name.", flush=True)
                return 2
    atomic_write_json(run_root / "meta.json", run_meta)

    problems = (_problems_to_process(args) if countdown_problems is None
                else _problems_to_process(args, countdown_problems))
    print(
        f"[uc-kl-smo] will process {len(problems)} problems "
        f"(variant={loss_variant}, alpha={alpha}, kl_weight={kl_weight}, "
        f"output={run_root})",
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
                f"[uc-kl-smo] base stats: {len(base_lookup)} pids from "
                f"{args.base_stats}",
                flush=True,
            )
        except Exception as e:
            print(
                f"[uc-kl-smo] WARN: could not load base stats from "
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
    elif args.prompt_format == "llama_chat":
        # Llama-3.x turn-end token; see run_ttt_uc_kl_flatten.py.
        eot_id = tok.convert_tokens_to_ids("<|eot_id|>")
        if isinstance(eot_id, int) and eot_id != tok.unk_token_id:
            stop_token_ids = [eot_id]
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
    prob_clip = float(nl_cfg.get("prob_clip", 1e-6))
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
            "n_updates": n_updates,
            "alpha": alpha, "kl_weight": kl_weight,
        }
        base_info = base_lookup.get(pid)
        summary = write_per_problem_summary(
            pdir, train_metrics, post_metrics, ttt_meta, base=base_info,
        )
        base_fci = (base_info or {}).get("first_correct_idx") if base_info else None
        print(
            f"[uc-kl-smo] pid={pid} base_fci={base_fci} | "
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
        valid_done = done_file.exists()
        if valid_done and selective_settings is not None:
            try:
                prior = json.loads((pdir / "outcome.json").read_text())
                valid_done = (
                    prior.get("pid") == pid
                    and type(prior.get("solved")) is bool
                    and type(prior.get("degraded_stop")) is bool
                    and type(prior.get("iters_used")) is int
                    and 0 < prior["iters_used"] <= max_iters
                    and not (prior["solved"] and prior["degraded_stop"])
                    and (prior["solved"] or prior["degraded_stop"]
                         or prior["iters_used"] == max_iters)
                )
            except (OSError, ValueError, TypeError):
                valid_done = False
        if valid_done:
            print(f"[uc-kl-smo] skip pid={pid} (already DONE)", flush=True)
            continue

        atomic_write_json(pdir / "problem.json", prob)
        rollouts_file = pdir / "rollouts.jsonl"
        train_log_file = pdir / "train_log.jsonl"
        entropy_dir = pdir / "entropy"
        entropy_dir.mkdir(exist_ok=True)
        adapter_dir = pdir / "adapter"

        checkpoint = SelectiveCheckpoint(pdir) if selective_settings is not None else None
        committed = checkpoint.recover() if checkpoint is not None else None
        if checkpoint is not None:
            if committed is None:
                mode, resume_iter = "fresh", 0
            else:
                mode = "done" if committed["outcome"] is not None else "resume"
                resume_iter = committed["next_iter"]
                if resume_iter > max_iters:
                    raise RuntimeError("Committed checkpoint exceeds this run's iteration budget")
        else:
            mode, resume_iter = _detect_resume(
                rollouts_file, train_log_file, entropy_dir, adapter_dir,
            )
        if mode == "done":
            # Training already terminated; finish post-eval if it was interrupted.
            oc = (checkpoint.restore_outcome() if checkpoint is not None
                  else _reconstruct_outcome(pdir, train_log_file))
            eval_done = (pdir / "eval_summary.json").exists()
            if (not eval_enabled) or oc["degraded_stop"] or eval_done:
                print(
                    f"[uc-kl-smo] pid={pid} prior run terminated "
                    f"(solved={oc['solved']} degraded={oc['degraded_stop']} "
                    f"eval_done={eval_done}) — writing DONE",
                    flush=True,
                )
                done_file.write_text("done\n")
                continue
            print(
                f"[uc-kl-smo] pid={pid} prior training solved at iter "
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
                f"[uc-kl-smo] ({p_idx + 1}/{len(problems)}) pid={pid} "
                f"resuming from iter {resume_iter}",
                flush=True,
            )
        else:
            print(f"[uc-kl-smo] ({p_idx + 1}/{len(problems)}) pid={pid}", flush=True)

        if mode == "resume":
            _load_lora_from_disk(hf, adapter_dir)
        else:
            if selective_settings is not None:
                with seeded_adapter_initialization(seed_base, str(pid), device):
                    _reset_lora(hf)
            else:
                _reset_lora(hf)
        initialization_seed = (
            problem_seed(seed_base, str(pid)) if selective_settings is not None else None
        )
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
            if checkpoint is not None:
                checkpoint.restore_optimizer_rng(optimizer, device)
                print(f"[uc-kl-smo] pid={pid} restored committed adapter and Adam state", flush=True)
            elif _load_optim_state(optimizer, pdir, device):
                print(f"[uc-kl-smo] pid={pid} restored optimizer state "
                      f"(Adam moments) from disk", flush=True)
            else:
                print(f"[uc-kl-smo] pid={pid} no optimizer state on disk — "
                      f"optimizer starts cold (LoRA weights still resumed)",
                      flush=True)
        prompt_ids = prob.get("prompt_token_ids")
        if prompt_ids is None:
            prompt_ids = tok(prob["problem"], add_special_tokens=True)["input_ids"]
        null_prompt_ids = None
        if (selective_settings is not None and
                selective_settings["gate"]["mode"].startswith("query_attribution")):
            null_prompt_ids = build_null_prompt_ids(tok, args.prompt_format, args.dataset)
        if mode != "resume":
            if selective_settings is not None:
                atomic_write_json(
                    pdir / "initial_state.json",
                    initial_state_provenance(
                        hf, prompt_ids, model_path=args.model,
                        initialization_seed=initialization_seed,
                        sampling=scfg, prompt_format=args.prompt_format,
                    ),
                )
            if checkpoint is not None:
                checkpoint.commit(hf, optimizer, next_iter=0, device=device)
            else:
                _save_adapter_atomic(hf, adapter_dir)
                tok.save_pretrained(adapter_dir)

        def iteration_outcome(next_iter, *, solved=False, degraded_stop=False):
            return {
                "pid": pid, "solved": solved, "degraded_stop": degraded_stop,
                "iters_used": next_iter, "max_iters": max_iters, "k": k,
                "alpha": alpha, "kl_weight": kl_weight,
                **({"loss_variant": loss_variant,
                    "adapter_initialization_seed": initialization_seed}
                   if selective_settings is not None else {}),
            }

        def commit_iteration(record, *, outcome=None):
            if checkpoint is not None:
                checkpoint.commit(
                    hf, optimizer, next_iter=record["iter"] + 1, device=device,
                    train_record=record, outcome=outcome,
                    iteration_started=iteration_started,
                )
            else:
                append_jsonl(train_log_file, record)

        solved = False
        degraded_stop = False
        iters_used = resume_iter
        for it in range(resume_iter, max_iters):
            if checkpoint is not None and deadline_reached():
                print(f"[uc-kl-smo] pid={pid} checkpointed through {it} iterations; deadline reached", flush=True)
                raise SystemExit(RETRY_EXIT_CODE)
            iteration_started = time.perf_counter()
            if torch.device(device).type == "cuda":
                torch.cuda.synchronize(device)
            generation_started = time.perf_counter()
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
            if selective_settings is not None:
                outputs = _generate_selective_rollouts(
                    llm, prompt_ids, params_list, lora_req,
                )
            else:
                outputs = llm.generate(
                    [prob["problem"]] * k, params_list,
                    use_tqdm=False, lora_request=lora_req,
                )

            if torch.device(device).type == "cuda":
                torch.cuda.synchronize(device)
            timings = {"generation_seconds": time.perf_counter() - generation_started,
                       "update_seconds": 0.0}
            grading_started = time.perf_counter()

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
                grade = grade_one(o.text, prob["gold_answer"], dataset=args.dataset)
                H_mean = float(H_high.mean()) if H_high.size else 0.0
                top1_mean = float(top1.mean()) if top1.size else 0.0
                append_jsonl(rollouts_file, {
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
                })
                step_grades.append(1 if grade else 0)
                step_H_mean.append(H_mean)
                step_top1.append(top1_mean)
                step_texts.append(o.text or "")
                step_n_tokens.append(len(o.token_ids))
                if not grade:
                    failed_rollouts.append({"token_ids": list(o.token_ids)})

            any_correct = any(g == 1 for g in step_grades)
            timings["grading_io_seconds"] = time.perf_counter() - grading_started
            sampled_tokens = sum(step_n_tokens)
            if any_correct:
                commit_iteration({
                    "iter": it,
                    "n_sampled": k,
                    "n_correct": sum(step_grades),
                    "n_failed": k - sum(step_grades),
                    "loss": None, "loss_nl": None, "loss_kl": None,
                    "alpha": alpha,
                    "stopped": True,
                    "rollout_grades": step_grades,
                    "rollout_H_high_mean": step_H_mean,
                    "rollout_top1_p_mean": step_top1,
                    "timings": timings, "sampled_tokens": sampled_tokens,
                }, outcome=iteration_outcome(it + 1, solved=True))
                print(
                    f"[uc-kl-smo] pid={pid} iter {it + 1}: got "
                    f"{sum(step_grades)}/{k} correct — next problem",
                    flush=True,
                )
                solved = True
                break

            iter_degraded, deg_flags = degradation_guard(
                step_texts, rollout_n_tokens=step_n_tokens,
            )
            if iter_degraded:
                timings["grading_io_seconds"] = time.perf_counter() - grading_started
                commit_iteration({
                    "iter": it,
                    "n_sampled": k,
                    "n_correct": 0,
                    "n_failed": k,
                    "loss": None, "loss_nl": None, "loss_kl": None,
                    "alpha": alpha,
                    "stopped": True,
                    "stop_reason": "degraded",
                    "rollout_grades": step_grades,
                    "rollout_H_high_mean": step_H_mean,
                    "rollout_top1_p_mean": step_top1,
                    "rollout_degraded": deg_flags,
                    "timings": timings, "sampled_tokens": sampled_tokens,
                }, outcome=iteration_outcome(it + 1, degraded_stop=True))
                print(
                    f"[uc-kl-smo] pid={pid} iter {it + 1}: degraded "
                    f"({sum(deg_flags)}/{k} rollouts) — early stop, "
                    f"skipping post-eval",
                    flush=True,
                )
                degraded_stop = True
                break

            timings["grading_io_seconds"] = time.perf_counter() - grading_started
            if torch.device(device).type == "cuda":
                torch.cuda.synchronize(device)
            update_started = time.perf_counter()
            if selective_settings is not None:
                losses = selective_kl_update(
                    hf, optimizer, prompt_ids, failed_rollouts,
                    max_seq_len, micro_batch, max_grad_norm,
                    kl_weight, selective_settings, device,
                    step_seed=selective_settings["gate"]["seed"] + it * k,
                    kl_chunk_size=kl_chunk,
                    null_prompt_ids=null_prompt_ids,
                )
            else:
                losses = _nl_smo_kl_update(
                    hf, optimizer, prompt_ids, failed_rollouts,
                    max_seq_len, micro_batch,
                    alpha, prob_clip, max_grad_norm,
                    kl_weight, kl_chunk, device,
                )
            if torch.device(device).type == "cuda":
                torch.cuda.synchronize(device)
            timings["update_seconds"] = time.perf_counter() - update_started
            if checkpoint is None:
                _save_optim_state(optimizer, pdir)
                _save_adapter_atomic(hf, adapter_dir)
            commit_iteration({
                "iter": it,
                "n_sampled": k,
                "n_correct": 0,
                "n_failed": k,
                "loss": losses["loss"],
                "loss_nl": losses["nl"],
                "loss_kl": losses["kl"],
                "alpha": alpha,
                "kl_weight": kl_weight,
                "stopped": False,
                **({"loss_variant": loss_variant,
                    "adapter_initialization_seed": initialization_seed,
                    "selective": losses["selective"]}
                   if selective_settings is not None else {}),
                "rollout_grades": step_grades,
                "rollout_H_high_mean": step_H_mean,
                "rollout_top1_p_mean": step_top1,
                "timings": timings, "sampled_tokens": sampled_tokens,
            }, outcome=iteration_outcome(it + 1) if it + 1 == max_iters else None)
            print(
                f"[uc-kl-smo] pid={pid} iter {it + 1}/{max_iters} all wrong "
                f"loss={losses['loss']:.4f} nl={losses['nl']:.4f} "
                f"kl={losses['kl']:.4f} (alpha={alpha}, β={kl_weight})",
                flush=True,
            )

        atomic_write_json(pdir / "outcome.json", iteration_outcome(
            iters_used, solved=solved, degraded_stop=degraded_stop,
        ))

        if eval_enabled and degraded_stop:
            print(
                f"[uc-kl-smo] pid={pid} skipping post-eval (training stopped "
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
                    f"[uc-kl-smo] batch_{batch_idx:04d} "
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
            f"[uc-kl-smo] done pid={pid} solved={solved} iters={iters_used}/{max_iters}",
            flush=True,
        )

    if eval_enabled and batch_buffer:
        agg = write_local_batch_summary(run_root, batch_idx, batch_buffer)
        print(
            f"[uc-kl-smo] batch_{batch_idx:04d} (partial, n={agg['n_problems']}) "
            f"solve_train={agg['solve_rate_train']:.2f} "
            f"solve_post={agg['solve_rate_post']:.2f}",
            flush=True,
        )

    if eval_enabled:
        run_agg = write_run_eval_summary(run_root)
        if run_agg["n_problems"]:
            print(
                f"[uc-kl-smo] run_summary n={run_agg['n_problems']} "
                f"solve_train={run_agg['solve_rate_train']:.2f} "
                f"solve_post={run_agg['solve_rate_post']:.2f} "
                f"newly_solved={run_agg['n_newly_solved']} "
                f"regressed={run_agg['n_regressed']}",
                flush=True,
            )

    print("[uc-kl-smo] all done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
