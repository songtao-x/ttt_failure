"""Until-correct TTT with SDPO using self-generated math feedback.

The code SDPO runner gets rich feedback from execution. This math variant asks
the current model to judge each failed rollout, then uses that generated
critique as the `f` context in the same SDPO objective:

    L_SDPO = sum_t KL( pi_theta(. | x, y_<t) || stopgrad(pi_theta(. | x, f, y_<t)) )

Gold answers remain verifier-only. They are used to decide whether the
until-correct loop stops and whether a rollout is trainable, but they are never
shown to the feedback prompt or the SDPO teacher prompt.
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
from transformers import AutoModelForCausalLM, AutoTokenizer

from ttt.data.loaders import is_code_dataset, load_problems
from ttt.sampling.grade import _grade_one
from ttt.ttt.code_feedback import build_sdpo_suffix
from ttt.ttt.eval_pass import (
    compute_training_metrics_from_rollouts,
    run_post_eval_adaptive,
    write_local_batch_summary,
    write_per_problem_summary,
    write_run_eval_summary,
)
from ttt.ttt.math_feedback import (
    FEEDBACK_MODES,
    generate_math_self_feedback,
)
from ttt.ttt.privileged import splice_privileged_prompt
from ttt.ttt.run_ttt_uc_sdpo import (
    _EMATeacher,
    _clean_stale_problem_state,
    _entropy_series,
    _problems_to_process,
    _reset_lora,
    _sdpo_update,
)
from ttt.utils.degradation import iteration_degraded
from ttt.utils.io import append_jsonl, atomic_write_json

REPO_ROOT = Path(__file__).resolve().parents[2]


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dataset", required=True,
                    help="math dataset; code datasets should use run_ttt_uc_sdpo")
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--config", default=str(REPO_ROOT / "configs/ttt_uc_sdpo_math__4k_p95.yaml"))
    ap.add_argument("--problem-ids", nargs="+", default=None)
    ap.add_argument("--problem-limit", type=int, default=None)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=None)
    ap.add_argument("--source-run", default=None)
    ap.add_argument("--kl-weight", type=float, default=None,
                    help="override kl_loss.weight from config")
    ap.add_argument("--divergence", type=str, default=None,
                    choices=[None, "rkl", "fkl", "jsd"],
                    help="override sdpo.divergence; SDPO paper objective is rkl")
    ap.add_argument("--feedback-temperature", type=float, default=None)
    ap.add_argument("--feedback-top-p", type=float, default=None)
    ap.add_argument("--feedback-max-tokens", type=int, default=None)
    ap.add_argument("--feedback-no-checker-verdict", action="store_true",
                    help="do not tell the self-judge the verifier rejected the rollout")
    ap.add_argument("--feedback-mode", type=str, default=None,
                    choices=[None, "rich", "binary"],
                    help="content of `f`. 'rich' (default) = the model's own "
                         "critique of its rollout. 'binary' = the bare wrong-"
                         "answer verdict and nothing else -- the ablation "
                         "isolating how much of SDPO's lift comes from the "
                         "CONTENT of the feedback rather than from re-prompting "
                         "the teacher at all. The critique is still generated "
                         "in binary mode so per-iteration cost stays matched. "
                         "Overrides sdpo.feedback_mode from the config.")
    ap.add_argument("--teacher-ema", type=float, default=None,
                    help="EMA momentum for the regularized self-teacher "
                         "(arXiv:2601.20802). 0/unset = raw current-policy "
                         "teacher, which has a zero-gradient delta fixed "
                         "point in this single-problem loop. Typical: 0.99")
    ap.add_argument("--max-model-len", type=int, default=None)
    ap.add_argument("--max-new-tokens", type=int, default=None)
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--top-p", type=float, default=None)
    ap.add_argument("--prompt-format", type=str, default=None,
                    choices=[None, "raw", "qwen_chat", "olmo_chat"])
    ap.add_argument("--base-stats", type=str, default=None,
                    help="path to base-model first-correct stats JSON")
    return ap.parse_args()


def _load_base_lookup(path: str | None, tag: str) -> dict[str, dict]:
    if not path:
        return {}
    try:
        base_doc = json.loads(Path(path).read_text())
        base_lookup = base_doc.get("per_problem", {}) or {}
        print(
            f"[{tag}] base stats: {len(base_lookup)} pids from {path}",
            flush=True,
        )
        return base_lookup
    except Exception as e:
        print(
            f"[{tag}] WARN: could not load base stats from {path}: {e}",
            flush=True,
        )
        return {}


def _raw_question_lookup(dataset: str, formatted: list[dict]) -> dict[str, str]:
    raw_lookup = {
        p["id"]: p["problem"]
        for p in load_problems(dataset, prompt_format=None)
    }
    missing_raw = [p["id"] for p in formatted if p["id"] not in raw_lookup]
    if missing_raw:
        print(
            f"[uc-sdpo-math] WARN: {len(missing_raw)} pids have no raw "
            f"question (e.g. {missing_raw[:3]}); falling back to formatted "
            f"prompt for feedback generation",
            flush=True,
        )
    return raw_lookup


def main() -> int:
    args = parse_args()
    if is_code_dataset(args.dataset):
        raise SystemExit(
            f"[uc-sdpo-math] dataset {args.dataset!r} is a code dataset; "
            "use python -m ttt.ttt.run_ttt_uc_sdpo instead."
        )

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
    teacher_ema = (
        float(args.teacher_ema) if args.teacher_ema is not None
        else float(sdpo_cfg.get("teacher_ema", 0.0) or 0.0)
    )
    divergence = (
        str(args.divergence) if args.divergence is not None
        else str(sdpo_cfg.get("divergence", "rkl"))
    )
    feedback_cfg = {
        "temperature": (
            float(args.feedback_temperature)
            if args.feedback_temperature is not None
            else float(sdpo_cfg.get("feedback_temperature", 0.2))
        ),
        "top_p": (
            float(args.feedback_top_p)
            if args.feedback_top_p is not None
            else float(sdpo_cfg.get("feedback_top_p", 0.9))
        ),
        "top_k": int(sdpo_cfg.get("feedback_top_k", -1)),
        "max_new_tokens": (
            int(args.feedback_max_tokens)
            if args.feedback_max_tokens is not None
            else int(sdpo_cfg.get("feedback_max_new_tokens", 384))
        ),
        "seed_offset": int(sdpo_cfg.get("feedback_seed_offset", 900000)),
        "include_checker_verdict": (
            False if args.feedback_no_checker_verdict
            else bool(sdpo_cfg.get("include_checker_verdict", True))
        ),
        "max_problem_chars": int(sdpo_cfg.get("max_problem_chars", 6000)),
        "max_response_chars": int(sdpo_cfg.get("max_response_chars", 8000)),
        "max_feedback_chars": int(sdpo_cfg.get("max_feedback_chars", 1500)),
        "feedback_mode": (
            str(args.feedback_mode) if args.feedback_mode is not None
            else str(sdpo_cfg.get("feedback_mode", "rich"))
        ),
    }
    if feedback_cfg["feedback_mode"] not in FEEDBACK_MODES:
        raise SystemExit(
            f"[uc-sdpo-math] --feedback-mode must be one of {FEEDBACK_MODES}, "
            f"got {feedback_cfg['feedback_mode']!r}"
        )

    kl_cfg = cfg.get("kl_loss", {}) or {}
    kl_weight = (
        float(args.kl_weight) if args.kl_weight is not None
        else float(kl_cfg.get("weight", 0.0))
    )
    kl_chunk = int(kl_cfg.get("chunk_size", 1024))

    run_root = REPO_ROOT / "runs" / args.run_name
    run_root.mkdir(parents=True, exist_ok=True)
    atomic_write_json(run_root / "meta.json", {
        "pipeline": "until_correct_sdpo_math",
        "model": args.model,
        "dataset": args.dataset,
        "k": cfg["loop"]["k"],
        "max_iters": cfg["loop"]["max_iters"],
        "sampling": cfg["sampling"],
        "sdpo": {"divergence": divergence, "teacher_ema": teacher_ema, **feedback_cfg},
        "kl_loss": {**kl_cfg, "weight": kl_weight, "chunk_size": kl_chunk},
        "lora": cfg["lora"],
        "optim": cfg["optim"],
    })

    problems = _problems_to_process(args)
    print(
        f"[uc-sdpo-math] will process {len(problems)} problems "
        f"(D={divergence}, kl_weight={kl_weight}, "
        f"feedback_T={feedback_cfg['temperature']})",
        flush=True,
    )
    if not problems:
        return 0

    raw_lookup = _raw_question_lookup(args.dataset, problems)
    base_lookup = _load_base_lookup(args.base_stats, "uc-sdpo-math")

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
        f"[uc-sdpo-math] self-teacher = "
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
        pid_tag = pid.replace(":", "_").replace("/", "_")
        pdir = run_root / pid_tag
        pdir.mkdir(parents=True, exist_ok=True)
        done_file = pdir / "DONE"
        if done_file.exists():
            print(f"[uc-sdpo-math] skip pid={pid} (already DONE)", flush=True)
            continue

        atomic_write_json(pdir / "problem.json", prob)
        rollouts_file = pdir / "rollouts.jsonl"
        train_log_file = pdir / "train_log.jsonl"
        entropy_dir = pdir / "entropy"
        entropy_dir.mkdir(exist_ok=True)
        adapter_dir = pdir / "adapter"

        _clean_stale_problem_state(rollouts_file, train_log_file, entropy_dir)

        print(f"[uc-sdpo-math] ({p_idx + 1}/{len(problems)}) pid={pid}", flush=True)

        _reset_lora(hf)
        if ema is not None:
            ema.reset(hf)   # teacher == initial (identity) adapter at t=0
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

        raw_problem = raw_lookup.get(pid, prob["problem"])
        solved = False
        degraded_stop = False
        iters_used = 0
        max_teacher_prompt = 0
        max_feedback_prompt = 0

        for it in range(max_iters):
            iters_used = it + 1
            lora_id_counter += 1
            lora_req = LoRARequest(
                lora_name=f"pid_{pid_tag}_it{it}",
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
            step_records: list[dict] = []
            failed_rollouts: list[dict] = []
            failed_texts: list[str] = []
            failed_record_indices: list[int] = []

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
                    failed_rollouts.append({"token_ids": list(o.token_ids)})
                    failed_texts.append(o.text or "")
                    failed_record_indices.append(len(step_records))

                step_records.append(rec)
                step_grades.append(1 if grade else 0)
                step_H_mean.append(H_mean)
                step_top1.append(top1_mean)
                step_texts.append(o.text or "")
                step_n_tokens.append(len(o.token_ids))

            any_correct = any(g == 1 for g in step_grades)
            if any_correct:
                for rec in step_records:
                    append_jsonl(rollouts_file, rec)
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
                    f"[uc-sdpo-math] pid={pid} iter {it + 1}: got "
                    f"{sum(step_grades)}/{k} correct - next problem",
                    flush=True,
                )
                solved = True
                break

            iter_degraded, deg_flags = iteration_degraded(
                step_texts, rollout_n_tokens=step_n_tokens,
            )
            if iter_degraded:
                for rec in step_records:
                    append_jsonl(rollouts_file, rec)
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
                    f"[uc-sdpo-math] pid={pid} iter {it + 1}: degraded "
                    f"({sum(deg_flags)}/{k} rollouts) - early stop, "
                    f"skipping post-eval",
                    flush=True,
                )
                degraded_stop = True
                break

            feedback_statuses: list[str] = []
            try:
                feedbacks, feedback_infos = generate_math_self_feedback(
                    llm,
                    SamplingParams,
                    raw_problem,
                    failed_texts,
                    prompt_format=args.prompt_format,
                    max_new_tokens=feedback_cfg["max_new_tokens"],
                    temperature=feedback_cfg["temperature"],
                    top_p=feedback_cfg["top_p"],
                    top_k=feedback_cfg["top_k"],
                    seed_base=seed_base + feedback_cfg["seed_offset"] + it * k,
                    include_checker_verdict=feedback_cfg["include_checker_verdict"],
                    max_problem_chars=feedback_cfg["max_problem_chars"],
                    max_response_chars=feedback_cfg["max_response_chars"],
                    max_feedback_chars=feedback_cfg["max_feedback_chars"],
                    stop_token_ids=stop_token_ids,
                    lora_request=lora_req,
                    feedback_mode=feedback_cfg["feedback_mode"],
                )
            except Exception as e:
                print(
                    f"[uc-sdpo-math] WARN pid={pid} iter={it}: self-feedback "
                    f"generation failed ({type(e).__name__}: {e}); falling "
                    f"back to generic feedback",
                    flush=True,
                )
                feedbacks = [
                    "Verdict: UNCERTAIN. Feedback: The response was rejected "
                    "by the answer checker; re-check the reasoning and final "
                    "answer carefully."
                    for _ in failed_texts
                ]
                feedback_infos = [
                    {
                        "feedback_prompt_chars": 0,
                        "feedback_chars": len(feedbacks[j]),
                        "feedback_n_tokens": 0,
                        "feedback_finish_reason": "feedback_error",
                    }
                    for j in range(len(failed_texts))
                ]

            for j, (feedback_text, info) in enumerate(zip(feedbacks, feedback_infos)):
                suffix = build_sdpo_suffix(feedback_text)
                teacher_prompt = splice_privileged_prompt(prob["problem"], suffix)
                teacher_prompt_ids = tok(
                    teacher_prompt, add_special_tokens=True,
                )["input_ids"]
                max_teacher_prompt = max(max_teacher_prompt, len(teacher_prompt_ids))
                max_feedback_prompt = max(
                    max_feedback_prompt, int(info.get("feedback_prompt_chars", 0)),
                )
                failed_rollouts[j]["teacher_prompt_ids"] = teacher_prompt_ids

                rec = step_records[failed_record_indices[j]]
                rec["feedback_status"] = "self_feedback"
                rec["feedback_text"] = feedback_text
                rec["feedback_chars"] = info.get("feedback_chars")
                rec["feedback_n_tokens"] = info.get("feedback_n_tokens")
                rec["feedback_finish_reason"] = info.get("feedback_finish_reason")
                rec["teacher_prompt_tokens"] = len(teacher_prompt_ids)
                feedback_statuses.append(str(info.get("feedback_finish_reason")))

            for rec in step_records:
                append_jsonl(rollouts_file, rec)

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
                "feedback_statuses": feedback_statuses,
                "rollout_grades": step_grades,
                "rollout_H_high_mean": step_H_mean,
                "rollout_top1_p_mean": step_top1,
            })
            print(
                f"[uc-sdpo-math] pid={pid} iter {it + 1}/{max_iters} "
                f"all wrong loss={losses['loss']:.4f} "
                f"sdpo={losses['sdpo']:.4f} kl={losses['kl']:.4f} "
                f"(D={divergence}, beta={kl_weight}) fb="
                f"{','.join(feedback_statuses)}",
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
            "max_feedback_prompt_chars": max_feedback_prompt,
        })

        if eval_enabled and degraded_stop:
            print(
                f"[uc-sdpo-math] pid={pid} skipping post-eval (training "
                f"stopped on degradation; saved adapter is suspect)",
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
                lora_name=f"pid_{pid_tag}_post", tag="post",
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
                f"[uc-sdpo-math] pid={pid} base_fci={base_fci} | "
                f"train: solved={train_metrics['solve_train']} "
                f"first_correct@{train_metrics['first_correct_idx_train']} "
                f"of {train_metrics['n_train_samples']} | "
                f"post: solved={post_metrics['solve']} "
                f"first_correct@{post_metrics['first_correct_idx']} "
                f"of {post_metrics['n_samples_taken']}/{max_eval_samples} | "
                f"lift_vs_base={summary.get('lift_vs_base')} "
                f"newly_solved={summary['newly_solved']} "
                f"regressed={summary['regressed']}",
                flush=True,
            )
            batch_buffer.append(summary)
            if len(batch_buffer) >= local_batch_size:
                agg = write_local_batch_summary(run_root, batch_idx, batch_buffer)
                print(
                    f"[uc-sdpo-math] batch_{batch_idx:04d} "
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
            f"[uc-sdpo-math] done pid={pid} solved={solved} "
            f"iters={iters_used}/{max_iters}",
            flush=True,
        )

    if eval_enabled and batch_buffer:
        agg = write_local_batch_summary(run_root, batch_idx, batch_buffer)
        print(
            f"[uc-sdpo-math] batch_{batch_idx:04d} "
            f"(partial, n={agg['n_problems']}) "
            f"solve_train={agg['solve_rate_train']:.2f} "
            f"solve_post={agg['solve_rate_post']:.2f}",
            flush=True,
        )

    if eval_enabled:
        run_agg = write_run_eval_summary(run_root)
        if run_agg["n_problems"]:
            print(
                f"[uc-sdpo-math] run_summary n={run_agg['n_problems']} "
                f"solve_train={run_agg['solve_rate_train']:.2f} "
                f"solve_post={run_agg['solve_rate_post']:.2f} "
                f"newly_solved={run_agg['n_newly_solved']} "
                f"regressed={run_agg['n_regressed']}",
                flush=True,
            )

    print("[uc-sdpo-math] all done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
