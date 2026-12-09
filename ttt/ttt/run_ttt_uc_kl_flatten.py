"""Until-correct TTT with the nl_flatten objective + KL anchor.

Same loop as `run_ttt_uc_kl.py`. Per-update loss:

    L = nl_flatten_loss(...) + kl_loss.weight * KL(policy || ref)

The reference policy is the same HF model with PEFT adapters disabled
(LoRA OFF) — no second copy in memory.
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
import json
import re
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
from ttt.ttt.adaptive_control import EntropyAlphaController, EntropyShapeController
from ttt.ttt.batch_usage import alpha_from_mode_share, mode_share, token_usage
from ttt.ttt.nl_loss import (
    adaptive_redistribution_loss,
    kl_loss,
    nl_flatten_loss,
    conditioned_flatten_loss,
    same_context_entropy_delta,
)
from ttt.utils.io import append_jsonl, atomic_write_json

REPO_ROOT = Path(__file__).resolve().parents[2]


def _parse_adaptive_settings(nl_cfg: dict) -> dict:
    """Validate and normalize an adaptive redistribution config block."""
    variant = str(nl_cfg.get("variant", ""))
    if variant not in ("adaptive_flatten", "adaptive_nsr"):
        raise ValueError(
            "adaptive variant must be 'adaptive_flatten' or 'adaptive_nsr'"
        )
    settings = {
        "variant": variant,
        "delta": float(nl_cfg.get("delta", 0.1)),
        "pool_mass": float(nl_cfg.get("pool_mass", 0.95)),
        "pool_min_tokens": int(nl_cfg.get("pool_min_tokens", 16)),
        "pool_max_tokens": int(nl_cfg.get("pool_max_tokens", 64)),
    }
    if not 0.0 <= settings["delta"] <= 1.0:
        raise ValueError("adaptive delta must be in [0, 1]")
    if not 0.0 < settings["pool_mass"] <= 1.0:
        raise ValueError("adaptive pool_mass must be in (0, 1]")
    if settings["pool_max_tokens"] < 2:
        raise ValueError("adaptive pool_max_tokens must be >= 2")
    if not 1 <= settings["pool_min_tokens"] <= settings["pool_max_tokens"]:
        raise ValueError(
            "adaptive pool_min_tokens must be in [1, pool_max_tokens]"
        )

    controller_cfg = {
        "target_ratio": 1.2,
        "ema_rate": 0.1,
        "gain": 0.05,
        "deadband": 0.02,
        "tau_init": 1.0,
        "tau_max": 4.0,
    }
    controller_cfg.update(nl_cfg.get("controller", {}) or {})
    controller_cfg = {
        "target_ratio": float(controller_cfg["target_ratio"]),
        "ema_rate": float(controller_cfg["ema_rate"]),
        "gain": float(controller_cfg["gain"]),
        "deadband": float(controller_cfg["deadband"]),
        "tau_init": float(controller_cfg["tau_init"]),
        "tau_max": float(controller_cfg["tau_max"]),
    }
    # Constructor validation is the single source of truth for controller
    # ranges. Discard the instance; each problem gets a fresh one below.
    EntropyShapeController(**controller_cfg)
    settings["controller"] = controller_cfg
    return settings


def _build_adaptive_controller(settings: dict) -> EntropyShapeController:
    return EntropyShapeController(**settings["controller"])


def _parse_adaptive_alpha_settings(nl_cfg: dict) -> dict:
    """Validate and normalize the fixed-flatten alpha controller config."""
    variant = str(nl_cfg.get("variant", ""))
    if variant != "adaptive_alpha":
        raise ValueError("adaptive alpha variant must be 'adaptive_alpha'")

    controller_cfg = {
        "target_low": 1.5,
        "target_high": 2.0,
        "ema_rate": 0.2,
        "gain": 0.04,
        "alpha_init": 0.3,
        "alpha_min": 0.2,
        "alpha_max": 0.6,
        "max_step_up": 0.02,
        "max_step_down": 0.01,
        "saturation_patience": 32,
    }
    controller_cfg.update(nl_cfg.get("controller", {}) or {})
    raw_patience = controller_cfg["saturation_patience"]
    if isinstance(raw_patience, bool) or not isinstance(raw_patience, int):
        raise ValueError("saturation_patience must be a positive integer")
    controller_cfg = {
        "target_low": float(controller_cfg["target_low"]),
        "target_high": float(controller_cfg["target_high"]),
        "ema_rate": float(controller_cfg["ema_rate"]),
        "gain": float(controller_cfg["gain"]),
        "alpha_init": float(controller_cfg["alpha_init"]),
        "alpha_min": float(controller_cfg["alpha_min"]),
        "alpha_max": float(controller_cfg["alpha_max"]),
        "max_step_up": float(controller_cfg["max_step_up"]),
        "max_step_down": float(controller_cfg["max_step_down"]),
        "saturation_patience": raw_patience,
    }
    EntropyAlphaController(**controller_cfg)
    configured_loss_alpha = float(nl_cfg.get("alpha", controller_cfg["alpha_init"]))
    if not np.isclose(
        configured_loss_alpha,
        controller_cfg["alpha_init"],
        rtol=0.0,
        atol=1e-12,
    ):
        raise ValueError(
            "adaptive_alpha nl_loss.alpha must match controller.alpha_init"
        )
    return {"variant": variant, "controller": controller_cfg}


def _parse_cond_settings(nl_cfg: dict) -> dict:
    """Validate the failure-conditioned target's config block.

    eta            removal strength in [0, 1]; 1.0 is exact conditioning and
                   recovers NL at n(c)=1.
    escape_budget  N in alpha = max(0, 1 - (1 - 1/N) / m_hat); read as
                   "leave the current failure mode within N samples".
    alpha_fixed    optional override that pins alpha instead of deriving it,
                   for the fixed-alpha ablation arm.
    """
    variant = str(nl_cfg.get("variant", ""))
    if variant != "cond_flatten":
        raise ValueError("conditioned variant must be 'cond_flatten'")
    eta = float(nl_cfg.get("eta", 1.0))
    if not 0.0 <= eta <= 1.0:
        raise ValueError(f"eta must be in [0, 1], got {eta}")
    budget = nl_cfg.get("escape_budget", 4.0)
    alpha_fixed = nl_cfg.get("alpha_fixed", None)
    if alpha_fixed is not None:
        alpha_fixed = float(alpha_fixed)
        if not 0.0 <= alpha_fixed <= 1.0:
            raise ValueError(f"alpha_fixed must be in [0, 1], got {alpha_fixed}")
    else:
        budget = float(budget)
        if not budget >= 1.0:
            raise ValueError(f"escape_budget must be >= 1, got {budget}")
    return {
        "variant": variant,
        "eta": eta,
        "escape_budget": None if alpha_fixed is not None else float(budget),
        "alpha_fixed": alpha_fixed,
    }


def _build_adaptive_alpha_controller(settings: dict) -> EntropyAlphaController:
    return EntropyAlphaController(**settings["controller"])


def _advance_adaptive_alpha_controller(
    controller: EntropyAlphaController,
    entropy_delta_per_rollout: list[float],
) -> dict:
    """Advance alpha from the median rollout statistic after an update."""
    if not entropy_delta_per_rollout:
        raise ValueError("adaptive alpha update requires rollout entropy deltas")
    values = np.asarray(entropy_delta_per_rollout, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("adaptive alpha entropy deltas must all be finite")

    alpha_used = controller.alpha
    entropy_delta_median = float(np.median(values))
    observation = controller.observe(entropy_delta_median)
    return {
        "alpha_used": alpha_used,
        "alpha_next": controller.alpha,
        "entropy_delta_median": entropy_delta_median,
        "effective_support_ratio": observation["effective_support_ratio"],
        "saturated": observation["saturated"],
        "saturation_steps": observation["saturation_steps"],
        "persistent_saturation": observation["persistent_saturation"],
        "controller_observation": observation,
    }


def _restore_adaptive_controller(
    controller: EntropyShapeController | EntropyAlphaController,
    train_log_file: Path,
) -> bool:
    """Restore the last valid controller state from a resumable train log."""
    if not train_log_file.exists():
        return False
    last_state = None
    with train_log_file.open() as f:
        for line in f:
            try:
                row = json.loads(line)
            except (json.JSONDecodeError, TypeError):
                continue
            if bool(row.get("stopped", False)):
                continue
            state = row.get("adaptive_controller_state")
            if isinstance(state, dict):
                last_state = state
    if last_state is None:
        return False
    controller.load_state_dict(last_state)
    return True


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
    usage: tuple[list, list, int] | None = None,
) -> dict:
    """Pack rejected rollouts into a padded batch.

    `usage` is the optional (idx, val, U) triple from
    `batch_usage.token_usage`, indexed by COMPLETION position. It is trimmed
    and offset with exactly the same arithmetic as the token ids, so the
    returned `usage_idx`/`usage_val` line up with `input_ids` position for
    position. Padded and prompt positions get val 0, which makes phat all-zero
    there (Z=1, q_cond=p); those positions are masked out anyway.
    """
    seqs, masks = [], []
    # (start in completion, length, offset into the packed sequence)
    spans: list[tuple[int, int, int]] = []
    P = len(prompt_ids)
    for r in failed:
        comp_full = list(r["token_ids"])
        comp = comp_full
        if P + len(comp) <= max_seq_len:
            toks = prompt_ids + comp
            m = [0.0] * P + [1.0] * len(comp)
            spans.append((0, len(comp), P))
        elif P < max_seq_len:
            # preserve the FULL prompt; trim only the front of the completion
            # so the question stays in context for the loss/update.
            keep = max_seq_len - P
            comp = comp[-keep:]
            toks = prompt_ids + comp
            m = [0.0] * P + [1.0] * len(comp)
            spans.append((len(comp_full) - keep, keep, P))
        else:
            # pathological: prompt alone exceeds budget -> keep the last
            # max_seq_len tokens of (prompt+completion) (legacy behaviour).
            full = prompt_ids + comp
            fullm = [0.0] * P + [1.0] * len(comp)
            cut = len(full) - max_seq_len
            toks = full[-max_seq_len:]
            m = fullm[-max_seq_len:]
            offset = max(0, P - cut)
            spans.append((max(0, cut - P), len(toks) - offset, offset))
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
    out = {
        "input_ids": ids.to(device),
        "attention_mask": attn.to(device),
        "mask": mask.to(device),
        "weights": torch.ones(B, dtype=torch.float32, device=device),
    }
    if usage is not None:
        u_idx_src, u_val_src, U = usage
        u_idx = torch.zeros(B, max_len, U, dtype=torch.long)
        u_val = torch.zeros(B, max_len, U, dtype=torch.float32)
        for i, (start, length, offset) in enumerate(spans):
            if length <= 0:
                continue
            u_idx[i, offset:offset + length] = torch.from_numpy(
                u_idx_src[i][start:start + length]
            )
            u_val[i, offset:offset + length] = torch.from_numpy(
                u_val_src[i][start:start + length]
            )
        out["usage_idx"] = u_idx.to(device)
        out["usage_val"] = u_val.to(device)
    return out


def _nl_flatten_kl_update(
    hf, optimizer, prompt_ids, failed, max_seq_len, micro_batch,
    alpha, beta, nl_alpha, prob_clip, max_grad_norm,
    kl_weight, kl_chunk, device, adaptive_settings=None, adaptive_tau=None,
    measure_entropy_delta=False, detach_target=False,
    cond_settings=None, cond_alpha=None,
) -> dict:
    hf.train()
    if not failed:
        hf.eval()
        return {"loss": 0.0, "nl": 0.0, "ce": 0.0, "kl": 0.0}

    # Failure-conditioned target: phat is a property of the WHOLE batch, so it
    # is built once here from all K rollouts and sliced per micro-batch.
    batch_usage_all = None
    if cond_settings is not None:
        if cond_alpha is None:
            raise ValueError("cond_alpha is required for a conditioned update")
        batch_usage_all = token_usage([r["token_ids"] for r in failed])

    optimizer.zero_grad(set_to_none=True)
    total_loss = total_nl = total_ce = total_kl = 0.0
    adaptive_totals = {
        "p_y": 0.0,
        "mass": 0.0,
        "pool_size": 0.0,
        "destination_entropy": 0.0,
    }
    entropy_delta_per_rollout: list[float] = []
    cond_removed_mass = 0.0
    total_items = len(failed)

    for start in range(0, len(failed), micro_batch):
        mb_failed = failed[start:start + micro_batch]
        mb_usage = None
        if batch_usage_all is not None:
            u_idx_all, u_val_all, U = batch_usage_all
            mb_usage = (
                u_idx_all[start:start + micro_batch],
                u_val_all[start:start + micro_batch],
                U,
            )
        batch = _build_batch(
            mb_failed, prompt_ids, max_seq_len, device, usage=mb_usage,
        )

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

        if measure_entropy_delta:
            entropy_delta = same_context_entropy_delta(
                pol_logits, ref_logits, mask, chunk_size=kl_chunk,
            )
            entropy_delta_per_rollout.extend(
                float(value) for value in entropy_delta.cpu().tolist()
            )

        if cond_settings is not None:
            nl_val, info = conditioned_flatten_loss(
                pol_logits, labels, mask, batch["weights"],
                batch["usage_idx"][:, 1:, :], batch["usage_val"][:, 1:, :],
                eta=cond_settings["eta"], alpha=cond_alpha,
                chunk_size=kl_chunk,
            )
        elif adaptive_settings is None:
            nl_val, info = nl_flatten_loss(
                pol_logits, labels, mask, batch["weights"],
                alpha=alpha, beta=beta, nl_alpha=nl_alpha, prob_clip=prob_clip,
                detach_target=detach_target,
            )
        else:
            if adaptive_tau is None:
                raise ValueError("adaptive_tau is required for an adaptive update")
            nl_val, info = adaptive_redistribution_loss(
                pol_logits, ref_logits, labels, mask, batch["weights"],
                variant=adaptive_settings["variant"],
                tau=float(adaptive_tau),
                delta=adaptive_settings["delta"],
                pool_mass=adaptive_settings["pool_mass"],
                pool_min_tokens=adaptive_settings["pool_min_tokens"],
                pool_max_tokens=adaptive_settings["pool_max_tokens"],
                chunk_size=kl_chunk,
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

        total_loss += float(loss.item()) * len(mb_failed)
        if cond_settings is not None:
            # single-term objective: the rejection lives in the target, so
            # there is no separate NL component to report.
            total_ce += float(info["ce_mean"]) * len(mb_failed)
            cond_removed_mass += float(info["removed_mass_mean"]) * len(mb_failed)
        elif adaptive_settings is None:
            total_nl += float(info["nl_mean"]) * len(mb_failed)
            total_ce += float(info["ce_mean"]) * len(mb_failed)
        else:
            total_ce += float(info["surrogate_mean"]) * len(mb_failed)
            adaptive_totals["p_y"] += float(info["p_y_mean_masked"]) * len(mb_failed)
            adaptive_totals["mass"] += float(info["mass_mean_masked"]) * len(mb_failed)
            adaptive_totals["pool_size"] += float(info["pool_size_mean"]) * len(mb_failed)
            adaptive_totals["destination_entropy"] += (
                float(info["destination_entropy_mean"]) * len(mb_failed)
            )
        total_kl += float(kl_val.item()) * len(mb_failed)

        del ref_logits, pol_logits, out

    torch.nn.utils.clip_grad_norm_(
        [p for p in hf.parameters() if p.requires_grad], max_norm=max_grad_norm,
    )
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    hf.eval()
    result = {
        "loss": total_loss / total_items,
        "nl": total_nl / total_items,
        "ce": total_ce / total_items,
        "cond_removed_mass": cond_removed_mass / total_items,
        "kl": total_kl / total_items,
    }
    if adaptive_settings is not None:
        result.update({
            "p_y": adaptive_totals["p_y"] / total_items,
            "mass": adaptive_totals["mass"] / total_items,
            "pool_size": adaptive_totals["pool_size"] / total_items,
            "destination_entropy": (
                adaptive_totals["destination_entropy"] / total_items
            ),
        })
    if measure_entropy_delta:
        result["entropy_delta_per_rollout"] = entropy_delta_per_rollout
    return result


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
    """Persist optimizer state (Adam moments) atomically next to the adapter.

    Saved on every update, right before the adapter, so the two stay mutually
    consistent (both reflect the state *after* the current iter's update). The
    train_log append that follows is the commit marker.
    """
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
    """Restore optimizer state on resume. Returns True if state was loaded.

    The optimizer must already be constructed over the same trainable params
    (same order) as when it was saved — true here because the LoRA structure
    is identical across runs.
    """
    path = _optim_state_path(pdir)
    if not path.exists():
        return False
    try:
        sd = torch.load(path, map_location=device)
        optimizer.load_state_dict(sd)
        return True
    except Exception as e:
        print(f"[uc-kl-flat] WARN: could not load optimizer state from "
              f"{path}: {e} — starting optimizer cold", flush=True)
        return False


def _reconstruct_outcome(pdir: Path, train_log_file: Path) -> dict:
    """Recover (solved, degraded_stop, iters_used) for a problem whose training
    already terminated in a prior run, preferring outcome.json, else the
    train_log tail. Used by the 'done' resume path so an interrupted post-eval
    can still be completed instead of skipped.
    """
    oc_file = pdir / "outcome.json"
    if oc_file.exists():
        try:
            o = json.loads(oc_file.read_text())
            return {
                "solved": bool(o.get("solved", False)),
                "degraded_stop": bool(o.get("degraded_stop", False)),
                "iters_used": int(o.get("iters_used", 0)),
            }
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
    ap.add_argument("--config", default=str(REPO_ROOT / "configs/ttt_uc_kl_flatten.yaml"))
    ap.add_argument("--problem-ids", nargs="+", default=None)
    ap.add_argument("--problem-limit", type=int, default=None)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=None)
    ap.add_argument("--source-run", default=None)
    ap.add_argument("--alpha", type=float, default=None)
    ap.add_argument("--beta", type=float, default=None)
    ap.add_argument("--nl-alpha", type=float, default=None)
    ap.add_argument("--detach-target", dest="detach_target",
                    action="store_true", default=None,
                    help="detach the flatten target q (transport-only gradient); "
                         "overrides nl_loss.detach_target")
    ap.add_argument("--no-detach-target", dest="detach_target",
                    action="store_false", default=None,
                    help="differentiate through q (pre-2026-08-17 behavior)")
    ap.add_argument("--eta", type=float, default=None,
                    help="cond_flatten removal strength in [0,1]; 1.0 = exact "
                         "conditioning (overrides nl_loss.eta)")
    ap.add_argument("--escape-budget", type=float, default=None,
                    help="cond_flatten N in alpha=max(0,1-(1-1/N)/m_hat)")
    ap.add_argument("--cond-alpha-fixed", type=float, default=None,
                    help="cond_flatten: pin alpha instead of deriving it "
                         "(fixed-alpha ablation)")
    ap.add_argument("--log-entropy-delta", action="store_true",
                    help="log same-context H(policy)-H(base) every iteration even "
                         "without an alpha controller (fixed-alpha plant sweep)")
    ap.add_argument("--kl-weight", type=float, default=None)
    ap.add_argument("--max-model-len", type=int, default=None)
    ap.add_argument("--max-new-tokens", type=int, default=None)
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
                    help="override loop.max_iters from config. Use to "
                         "rebalance sample budget across different k: e.g. "
                         "k=4 -> 1024, k=8 -> 512 keeps k*max_iters constant.")
    ap.add_argument("--k", type=int, default=None,
                    help="override loop.k (rollouts per step) from config")
    ap.add_argument("--max-seq-len", type=int, default=None,
                    help="override optim.max_seq_len (training context window)")
    ap.add_argument("--max-lora-rank", type=int, default=None,
                    help="override sampling.max_lora_rank (vLLM); must be >= lora.r")
    ap.add_argument("--prompt-format", type=str, default=None,
                    choices=[None, "raw", "qwen_chat", "olmo_chat",
                             "llama_chat"],
                    help="wrap math problems in a chat template")
    ap.add_argument("--base-stats", type=str, default=None,
                    help="path to base-model first-correct-idx stats JSON; "
                         "when provided, eval_summary.json gets `base` + "
                         "`lift_vs_base`")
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

    if args.lora_r is not None:
        cfg["lora"]["r"] = int(args.lora_r)
    if args.lora_alpha is not None:
        cfg["lora"]["alpha"] = int(args.lora_alpha)
    if args.lora_layers is not None:
        s = args.lora_layers.strip().lower()
        if s in ("full", "all", "none", ""):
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
    # Safety: vLLM's max_lora_rank must be >= the actual LoRA r.
    if cfg.get("lora") is not None and (
            int(cfg["sampling"].get("max_lora_rank", 0)) < int(cfg["lora"]["r"])):
        cfg["sampling"]["max_lora_rank"] = int(cfg["lora"]["r"])

    nl_cfg = cfg.get("nl_loss", {}) or {}
    loss_variant = str(nl_cfg.get("variant", "nl_flatten"))
    allowed_loss_variants = {
        "nl_flatten", "adaptive_flatten", "adaptive_nsr", "adaptive_alpha",
        "cond_flatten",
    }
    if loss_variant not in allowed_loss_variants:
        print(
            f"[uc-kl-flat] FATAL: nl_loss.variant must be one of "
            f"{sorted(allowed_loss_variants)}, got {loss_variant!r}",
            flush=True,
        )
        return 2
    redistribution_settings = None
    alpha_settings = None
    if loss_variant in ("adaptive_flatten", "adaptive_nsr"):
        try:
            redistribution_settings = _parse_adaptive_settings(nl_cfg)
        except ValueError as e:
            print(f"[uc-kl-flat] FATAL: {e}", flush=True)
            return 2
    elif loss_variant == "adaptive_alpha":
        try:
            alpha_settings = _parse_adaptive_alpha_settings(nl_cfg)
        except ValueError as e:
            print(f"[uc-kl-flat] FATAL: {e}", flush=True)
            return 2
    cond_settings = None
    if loss_variant == "cond_flatten":
        try:
            cond_settings = _parse_cond_settings(nl_cfg)
        except ValueError as e:
            print(f"[uc-kl-flat] FATAL: {e}", flush=True)
            return 2
        if args.eta is not None:
            cond_settings["eta"] = float(args.eta)
        if args.escape_budget is not None:
            cond_settings["escape_budget"] = float(args.escape_budget)
            cond_settings["alpha_fixed"] = None
        if args.cond_alpha_fixed is not None:
            cond_settings["alpha_fixed"] = float(args.cond_alpha_fixed)
            cond_settings["escape_budget"] = None
    alpha = float(args.alpha) if args.alpha is not None else float(nl_cfg.get("alpha", 0.3))
    beta = float(args.beta) if args.beta is not None else float(nl_cfg.get("beta", 0.3))
    nl_alpha = float(args.nl_alpha) if args.nl_alpha is not None else float(nl_cfg.get("nl_alpha", 0.5))
    detach_target = (
        bool(args.detach_target) if args.detach_target is not None
        else bool(nl_cfg.get("detach_target", False))
    )
    log_entropy_delta = bool(
        args.log_entropy_delta or nl_cfg.get("log_entropy_delta", False)
    )
    alpha_lower_ok = alpha >= 0.0 if detach_target else alpha > 0.0
    if redistribution_settings is None and not (alpha_lower_ok and alpha < 1.0):
        bound = "[0, 1)" if detach_target else "(0, 1)"
        print(f"[uc-kl-flat] FATAL: alpha must be in {bound}, got {alpha}", flush=True)
        return 2
    if redistribution_settings is None and not (0.0 < nl_alpha <= 1.0):
        print(f"[uc-kl-flat] FATAL: nl_alpha must be in (0, 1], got {nl_alpha}", flush=True)
        return 2
    if alpha_settings is not None:
        configured_alpha_init = alpha_settings["controller"]["alpha_init"]
        if not np.isclose(alpha, configured_alpha_init, rtol=0.0, atol=1e-12):
            print(
                "[uc-kl-flat] FATAL: adaptive_alpha nl_loss.alpha must match "
                f"controller.alpha_init ({alpha} != {configured_alpha_init})",
                flush=True,
            )
            return 2

    kl_cfg = cfg.get("kl_loss", {}) or {}
    kl_weight = float(args.kl_weight) if args.kl_weight is not None else float(kl_cfg.get("weight", 0.1))
    kl_chunk = int(kl_cfg.get("chunk_size", 1024))

    if args.full_finetune:
        if redistribution_settings is not None or alpha_settings is not None:
            print(
                "[uc-kl-flat] FATAL: adaptive variants are currently "
                "implemented only for the LoRA runner",
                flush=True,
            )
            return 2
        # Full-parameter path: FSDP2 trainer + co-located vLLM (torchrun).
        # meta.json + all artifacts are written rank-guarded inside run_full_ft.
        from ttt.ttt import full_ft
        return full_ft.run_full_ft(
            args, cfg, loss_kind="flatten", alpha=alpha, beta=beta,
            nl_alpha=nl_alpha, kl_weight=kl_weight, kl_chunk=kl_chunk, tag="flat")

    run_root = REPO_ROOT / "runs" / args.run_name
    run_root.mkdir(parents=True, exist_ok=True)
    pipeline = (
        f"until_correct_{loss_variant}"
        if redistribution_settings is not None or alpha_settings is not None
        else "until_correct_kl_flatten"
    )
    if redistribution_settings is not None:
        nl_meta = {**nl_cfg, **redistribution_settings}
    elif alpha_settings is not None:
        nl_meta = {
            **nl_cfg,
            **alpha_settings,
            "alpha": alpha,
            "beta": beta,
            "nl_alpha": nl_alpha,
        }
    else:
        nl_meta = {
            **nl_cfg, "variant": "nl_flatten",
            "alpha": alpha, "beta": beta, "nl_alpha": nl_alpha,
        }
    atomic_write_json(run_root / "meta.json", {
        "pipeline": pipeline,
        "model": args.model,
        "dataset": args.dataset,
        "k": cfg["loop"]["k"],
        "max_iters": cfg["loop"]["max_iters"],
        "sampling": cfg["sampling"],
        "nl_loss": nl_meta,
        "kl_loss": {**kl_cfg, "weight": kl_weight, "chunk_size": kl_chunk},
        "lora": cfg["lora"],
        "optim": cfg["optim"],
    })

    problems = _problems_to_process(args)
    if redistribution_settings is not None:
        print(
            f"[uc-kl-flat] will process {len(problems)} problems "
            f"(variant={loss_variant}, pool={redistribution_settings['pool_min_tokens']}:"
            f"{redistribution_settings['pool_max_tokens']}@{redistribution_settings['pool_mass']}, "
            f"kl_weight={kl_weight})",
            flush=True,
        )
    elif alpha_settings is not None:
        controller_cfg = alpha_settings["controller"]
        print(
            f"[uc-kl-flat] will process {len(problems)} problems "
            f"(variant=adaptive_alpha, A={controller_cfg['target_low']}:"
            f"{controller_cfg['target_high']}, alpha={controller_cfg['alpha_min']}:"
            f"{controller_cfg['alpha_max']}, kl_weight={kl_weight})",
            flush=True,
        )
    else:
        print(
            f"[uc-kl-flat] will process {len(problems)} problems "
            f"(alpha={alpha}, beta={beta}, nl_alpha={nl_alpha}, kl_weight={kl_weight})",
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
                f"[uc-kl-flat] base stats: {len(base_lookup)} pids from "
                f"{args.base_stats}",
                flush=True,
            )
        except Exception as e:
            print(
                f"[uc-kl-flat] WARN: could not load base stats from "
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
    eos_token_id = tok.eos_token_id
    if args.prompt_format in ("qwen_chat", "olmo_chat"):
        im_end_id = tok.convert_tokens_to_ids("<|im_end|>")
        if isinstance(im_end_id, int) and im_end_id != tok.unk_token_id:
            stop_token_ids = [im_end_id]
            # For chat-format models, force-EOS via the chat end token.
            eos_token_id = im_end_id
    elif args.prompt_format == "llama_chat":
        # Llama-3.x ends an assistant turn with <|eot_id|>. Its tokenizer
        # has no <|im_end|> and unk_token_id is None, so the guard above
        # cannot be reused: convert_tokens_to_ids returns None here.
        eot_id = tok.convert_tokens_to_ids("<|eot_id|>")
        if isinstance(eot_id, int) and eot_id != tok.unk_token_id:
            stop_token_ids = [eot_id]
            eos_token_id = eot_id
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
        """Run (or resume) post-eval for one problem and write eval_summary.json.

        Shared by the normal training path and the 'done' resume path so an
        interrupted post-eval is completed rather than skipped. run_post_eval_
        adaptive resumes from any partial post_eval.jsonl on disk.
        """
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
            "alpha": alpha, "beta": beta, "nl_alpha": nl_alpha,
            "kl_weight": kl_weight,
        }
        base_info = base_lookup.get(pid)
        summary = write_per_problem_summary(
            pdir, train_metrics, post_metrics, ttt_meta, base=base_info,
        )
        base_fci = (base_info or {}).get("first_correct_idx") if base_info else None
        print(
            f"[uc-kl-flat] pid={pid} base_fci={base_fci} | "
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
            print(f"[uc-kl-flat] skip pid={pid} (already DONE)", flush=True)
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
            # Prior run's training terminated (solved or degraded) but DONE was
            # never written — typically interrupted before/within post-eval.
            oc = _reconstruct_outcome(pdir, train_log_file)
            eval_done = (pdir / "eval_summary.json").exists()
            if (not eval_enabled) or oc["degraded_stop"] or eval_done:
                print(
                    f"[uc-kl-flat] pid={pid} prior run terminated "
                    f"(solved={oc['solved']} degraded={oc['degraded_stop']} "
                    f"eval_done={eval_done}) — writing DONE",
                    flush=True,
                )
                done_file.write_text("done\n")
                continue
            # solved but post-eval missing/partial -> finish it (resumable)
            print(
                f"[uc-kl-flat] pid={pid} prior training solved at iter "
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

        redistribution_controller = (
            _build_adaptive_controller(redistribution_settings)
            if redistribution_settings is not None else None
        )
        alpha_controller = (
            _build_adaptive_alpha_controller(alpha_settings)
            if alpha_settings is not None else None
        )
        active_controller = redistribution_controller or alpha_controller
        if mode == "resume" and active_controller is not None:
            if not _restore_adaptive_controller(active_controller, train_log_file):
                print(
                    f"[uc-kl-flat] FATAL: pid={pid} adaptive resume has no "
                    "persisted controller state",
                    flush=True,
                )
                return 2

        if mode == "resume":
            print(
                f"[uc-kl-flat] ({p_idx + 1}/{len(problems)}) pid={pid} "
                f"resuming from iter {resume_iter}",
                flush=True,
            )
        else:
            print(f"[uc-kl-flat] ({p_idx + 1}/{len(problems)}) pid={pid}", flush=True)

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
                print(f"[uc-kl-flat] pid={pid} restored optimizer state "
                      f"(Adam moments) from disk", flush=True)
            else:
                print(f"[uc-kl-flat] pid={pid} no optimizer state on disk — "
                      f"optimizer starts cold (LoRA weights still resumed)",
                      flush=True)
        prompt_ids = tok(prob["problem"], add_special_tokens=True)["input_ids"]
        if mode != "resume":
            _save_adapter_atomic(hf, adapter_dir)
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
            # Opt every rollout into the engine-level boxed-loop stopper
            # (registered on the LLM at construction). The plugin reads
            # the threshold from extra_args["boxed_loop_threshold"] and
            # maintains per-request state internally.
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
                append_jsonl(rollouts_file, {
                    "iter": it,
                    "rollout_idx": rollout_idx,
                    "seed": seed_base + it * k + i,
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
                    failed_rollouts.append(
                        {"token_ids": list(o.token_ids), "text": o.text or ""}
                    )

            any_correct = any(g == 1 for g in step_grades)
            if any_correct:
                controller_state = (
                    active_controller.state_dict()
                    if active_controller is not None else None
                )
                append_jsonl(train_log_file, {
                    "iter": it,
                    "n_sampled": k,
                    "n_correct": sum(step_grades),
                    "n_failed": k - sum(step_grades),
                    "loss": None, "loss_nl": None, "loss_ce": None, "loss_kl": None,
                    "alpha": (
                        float(alpha_controller.alpha)
                        if alpha_controller is not None else alpha
                    ),
                    "beta": beta, "nl_alpha": nl_alpha,
                    "stopped": True,
                    "rollout_grades": step_grades,
                    "rollout_H_high_mean": step_H_mean,
                    "rollout_top1_p_mean": step_top1,
                    **(
                        {"adaptive_controller_state": controller_state}
                        if controller_state is not None else {}
                    ),
                })
                print(
                    f"[uc-kl-flat] pid={pid} iter {it + 1}: got "
                    f"{sum(step_grades)}/{k} correct — next problem",
                    flush=True,
                )
                solved = True
                break

            iter_degraded, deg_flags = iteration_degraded(
                step_texts, rollout_n_tokens=step_n_tokens,
            )
            if iter_degraded:
                controller_state = (
                    active_controller.state_dict()
                    if active_controller is not None else None
                )
                append_jsonl(train_log_file, {
                    "iter": it,
                    "n_sampled": k,
                    "n_correct": 0,
                    "n_failed": k,
                    "loss": None, "loss_nl": None, "loss_ce": None, "loss_kl": None,
                    "alpha": (
                        float(alpha_controller.alpha)
                        if alpha_controller is not None else alpha
                    ),
                    "beta": beta, "nl_alpha": nl_alpha,
                    "stopped": True,
                    "stop_reason": "degraded",
                    "rollout_grades": step_grades,
                    "rollout_H_high_mean": step_H_mean,
                    "rollout_top1_p_mean": step_top1,
                    "rollout_degraded": deg_flags,
                    **(
                        {"adaptive_controller_state": controller_state}
                        if controller_state is not None else {}
                    ),
                })
                print(
                    f"[uc-kl-flat] pid={pid} iter {it + 1}: degraded "
                    f"({sum(deg_flags)}/{k} rollouts) — early stop, "
                    f"skipping post-eval",
                    flush=True,
                )
                degraded_stop = True
                break

            controller_observation = None
            adaptive_tau = None
            if redistribution_controller is not None:
                mean_step_entropy = float(np.mean(step_H_mean))
                controller_observation = redistribution_controller.observe(
                    mean_step_entropy
                )
                adaptive_tau = float(controller_observation["tau"])

            alpha_used = (
                float(alpha_controller.alpha)
                if alpha_controller is not None else alpha
            )
            cond_obs = None
            if cond_settings is not None:
                m_hat, n_modes, top_mode = mode_share(
                    [r.get("text", "") for r in failed_rollouts]
                )
                if cond_settings["alpha_fixed"] is not None:
                    alpha_used = cond_settings["alpha_fixed"]
                else:
                    alpha_used = alpha_from_mode_share(
                        m_hat, cond_settings["escape_budget"]
                    )
                cond_obs = {
                    "m_hat": m_hat, "n_modes": n_modes, "top_mode": top_mode,
                    "alpha": alpha_used, "eta": cond_settings["eta"],
                }

            losses = _nl_flatten_kl_update(
                hf, optimizer, prompt_ids, failed_rollouts,
                max_seq_len, micro_batch,
                alpha_used, beta, nl_alpha, prob_clip, max_grad_norm,
                kl_weight, kl_chunk, device,
                adaptive_settings=redistribution_settings,
                adaptive_tau=adaptive_tau,
                measure_entropy_delta=(
                    alpha_controller is not None or log_entropy_delta
                ),
                detach_target=detach_target,
                cond_settings=cond_settings,
                cond_alpha=alpha_used if cond_settings is not None else None,
            )
            alpha_observation = None
            if alpha_controller is not None:
                alpha_observation = _advance_adaptive_alpha_controller(
                    alpha_controller,
                    losses["entropy_delta_per_rollout"],
                )
            # Save optimizer first, then adapter: both reflect the state AFTER
            # this update and stay mutually consistent. The train_log append
            # below is the commit marker (resume reads its last iter).
            _save_optim_state(optimizer, pdir)
            _save_adapter_atomic(hf, adapter_dir)
            append_jsonl(train_log_file, {
                "iter": it,
                "n_sampled": k,
                "n_correct": 0,
                "n_failed": k,
                "loss": losses["loss"],
                "loss_nl": losses["nl"],
                "loss_ce": losses["ce"],
                "loss_kl": losses["kl"],
                "alpha": alpha_used, "beta": beta, "nl_alpha": nl_alpha,
                "kl_weight": kl_weight,
                "detach_target": detach_target,
                **({"cond": cond_obs, "cond_removed_mass": losses["cond_removed_mass"]}
                   if cond_obs is not None else {}),
                "stopped": False,
                "rollout_grades": step_grades,
                "rollout_H_high_mean": step_H_mean,
                "rollout_top1_p_mean": step_top1,
                **(
                    # Fixed-alpha plant sweep: same statistic the alpha
                    # controller consumes, logged without a controller present.
                    {
                        "entropy_delta_per_rollout": losses[
                            "entropy_delta_per_rollout"
                        ],
                        "entropy_delta_median": float(
                            np.median(losses["entropy_delta_per_rollout"])
                        ),
                    }
                    if (log_entropy_delta and alpha_controller is None
                        and losses.get("entropy_delta_per_rollout")) else {}
                ),
                **(
                    {
                        "adaptive_variant": redistribution_settings["variant"],
                        "adaptive_tau": adaptive_tau,
                        "adaptive_controller": controller_observation,
                        "adaptive_controller_state": redistribution_controller.state_dict(),
                        "adaptive_p_y": losses["p_y"],
                        "adaptive_mass": losses["mass"],
                        "adaptive_pool_size": losses["pool_size"],
                        "adaptive_destination_entropy": losses["destination_entropy"],
                    }
                    if redistribution_settings is not None else {}
                ),
                **(
                    {
                        "adaptive_variant": "adaptive_alpha",
                        "adaptive_alpha_used": alpha_observation["alpha_used"],
                        "adaptive_alpha_next": alpha_observation["alpha_next"],
                        "adaptive_entropy_delta_per_rollout": (
                            losses["entropy_delta_per_rollout"]
                        ),
                        "adaptive_entropy_delta_median": (
                            alpha_observation["entropy_delta_median"]
                        ),
                        "adaptive_effective_support_ratio": (
                            alpha_observation["effective_support_ratio"]
                        ),
                        "adaptive_saturated": alpha_observation["saturated"],
                        "adaptive_saturation_steps": (
                            alpha_observation["saturation_steps"]
                        ),
                        "adaptive_persistent_saturation": (
                            alpha_observation["persistent_saturation"]
                        ),
                        "adaptive_controller": (
                            alpha_observation["controller_observation"]
                        ),
                        "adaptive_controller_state": alpha_controller.state_dict(),
                    }
                    if alpha_settings is not None else {}
                ),
            })
            if redistribution_settings is not None:
                print(
                    f"[uc-kl-flat] pid={pid} iter {it + 1}/{max_iters} all wrong "
                    f"loss={losses['loss']:.4f} redist={losses['ce']:.4f} "
                    f"kl={losses['kl']:.4f} tau={adaptive_tau:.3f} "
                    f"A={controller_observation['effective_support_ratio']:.3f} "
                    f"pool={losses['pool_size']:.1f} mass={losses['mass']:.4f}",
                    flush=True,
                )
            elif alpha_settings is not None:
                saturation_note = (
                    " SATURATED"
                    if alpha_observation["persistent_saturation"] else ""
                )
                print(
                    f"[uc-kl-flat] pid={pid} iter {it + 1}/{max_iters} all wrong "
                    f"loss={losses['loss']:.4f} nl={losses['nl']:.4f} "
                    f"ce={losses['ce']:.4f} kl={losses['kl']:.4f} "
                    f"alpha={alpha_observation['alpha_used']:.4f}->"
                    f"{alpha_observation['alpha_next']:.4f} "
                    f"dH={alpha_observation['entropy_delta_median']:.4f} "
                    f"A={alpha_observation['effective_support_ratio']:.3f}"
                    f"{saturation_note}",
                    flush=True,
                )
            else:
                print(
                    f"[uc-kl-flat] pid={pid} iter {it + 1}/{max_iters} all wrong "
                    f"loss={losses['loss']:.4f} nl={losses['nl']:.4f} "
                    f"ce={losses['ce']:.4f} kl={losses['kl']:.4f} "
                    f"(alpha={alpha},beta={beta},β_kl={kl_weight})",
                    flush=True,
                )

        outcome = {
            "pid": pid,
            "solved": solved,
            "degraded_stop": degraded_stop,
            "iters_used": iters_used,
            "max_iters": max_iters,
            "k": k,
            "alpha": (
                float(alpha_controller.alpha)
                if alpha_controller is not None else alpha
            ),
            "beta": beta, "nl_alpha": nl_alpha,
            "kl_weight": kl_weight,
        }
        if redistribution_settings is not None:
            outcome.update({
                "adaptive_variant": redistribution_settings["variant"],
                "adaptive_controller_state": redistribution_controller.state_dict(),
            })
        elif alpha_settings is not None:
            outcome.update({
                "adaptive_variant": "adaptive_alpha",
                "adaptive_controller_state": alpha_controller.state_dict(),
            })
        atomic_write_json(pdir / "outcome.json", outcome)

        if eval_enabled and degraded_stop:
            print(
                f"[uc-kl-flat] pid={pid} skipping post-eval (training stopped "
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
                    f"[uc-kl-flat] batch_{batch_idx:04d} "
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
            f"[uc-kl-flat] done pid={pid} solved={solved} iters={iters_used}/{max_iters}",
            flush=True,
        )

    if eval_enabled and batch_buffer:
        agg = write_local_batch_summary(run_root, batch_idx, batch_buffer)
        print(
            f"[uc-kl-flat] batch_{batch_idx:04d} (partial, n={agg['n_problems']}) "
            f"solve_train={agg['solve_rate_train']:.2f} "
            f"solve_post={agg['solve_rate_post']:.2f}",
            flush=True,
        )

    if eval_enabled:
        run_agg = write_run_eval_summary(run_root)
        if run_agg["n_problems"]:
            print(
                f"[uc-kl-flat] run_summary n={run_agg['n_problems']} "
                f"solve_train={run_agg['solve_rate_train']:.2f} "
                f"solve_post={run_agg['solve_rate_post']:.2f} "
                f"newly_solved={run_agg['n_newly_solved']} "
                f"regressed={run_agg['n_regressed']}",
                flush=True,
            )

    print("[uc-kl-flat] all done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
