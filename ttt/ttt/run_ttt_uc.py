"""Until-correct TTT with the NL objective (single-process batch).

Per-problem loop:
    fresh LoRA + optimizer
    for iter in 0..max_iters-1:
        sample k=4 rollouts with current LoRA       (vLLM, TP=4)
        grade + per-token entropy
        if any rollout is correct: stop and move to next problem
        NL-update on the 4 failed rollouts          (HF + PEFT on GPU 0)
        persist LoRA; next iter's LoRARequest reloads it from disk

Contract: only failed rollouts contribute gradient (all 4 per iter, by
construction: we only reach the update if all were wrong).

Output layout mirrors run_ttt_k8.py.
"""

from __future__ import annotations

# Must precede vLLM (and any import that touches CUDA in the parent).
# vLLM TP=4 multiproc executor fails with "Cannot re-initialize CUDA in
# forked subprocess" without this; force spawn instead of fork.
import os
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
# Reduce fragmentation when HF (training) shares GPU 0 with vLLM shard 0.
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
from ttt.ttt.nl_loss import nl_loss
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
    # float16 storage: entropy ranges ≲ log(vocab) ≈ 12; top1_p ∈ [0,1].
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
    for r in failed:
        toks = prompt_ids + list(r["token_ids"])
        m = [0.0] * len(prompt_ids) + [1.0] * len(r["token_ids"])
        if len(toks) > max_seq_len:
            overflow = len(toks) - max_seq_len
            toks = toks[overflow:]
            m = m[overflow:]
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


def _nl_update(
    hf, optimizer, prompt_ids, failed, max_seq_len, micro_batch,
    prob_clip, max_grad_norm, device,
) -> float:
    hf.train()
    if not failed:
        hf.eval()
        return 0.0

    optimizer.zero_grad(set_to_none=True)
    total_loss, total_items = 0.0, len(failed)
    for start in range(0, len(failed), micro_batch):
        mb_failed = failed[start:start + micro_batch]
        batch = _build_batch(
            mb_failed, prompt_ids, max_seq_len, device,
        )
        out = hf(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
        logits = out.logits[:, :-1, :]
        labels = batch["input_ids"][:, 1:]
        mask = batch["mask"][:, 1:]
        loss, _ = nl_loss(logits, labels, mask, batch["weights"], prob_clip=prob_clip)
        mb_weight = len(mb_failed) / total_items
        (loss * mb_weight).backward()
        total_loss += float(loss.item()) * len(mb_failed)
    torch.nn.utils.clip_grad_norm_(
        [p for p in hf.parameters() if p.requires_grad], max_norm=max_grad_norm,
    )
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    hf.eval()
    return total_loss / total_items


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
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--config", default=str(REPO_ROOT / "configs/ttt_uc.yaml"))
    ap.add_argument("--problem-ids", nargs="+", default=None)
    ap.add_argument("--problem-limit", type=int, default=None)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=None)
    ap.add_argument("--source-run", default=None)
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
                    help="wrap math problems in a chat template "
                         "(qwen_chat: use with base Qwen2.5-7B)")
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

    run_root = REPO_ROOT / "runs" / args.run_name
    run_root.mkdir(parents=True, exist_ok=True)
    atomic_write_json(run_root / "meta.json", {
        "pipeline": "until_correct",
        "model": args.model,
        "dataset": args.dataset,
        "k": cfg["loop"]["k"],
        "max_iters": cfg["loop"]["max_iters"],
        "sampling": cfg["sampling"],
        "nl_loss": cfg["nl_loss"],
        "lora": cfg["lora"],
        "optim": cfg["optim"],
    })

    problems = _problems_to_process(args)
    print(f"[uc] will process {len(problems)} problems", flush=True)
    if not problems:
        return 0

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
    # Stop on Qwen's <|im_end|> in addition to default EOS when using chat template.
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

    eval_cfg = cfg.get("eval", {}) or {}
    eval_enabled = bool(eval_cfg.get("enabled", False))
    max_eval_samples = int(eval_cfg.get("max_eval_samples", 1024))
    eval_batch_size = int(eval_cfg.get("eval_batch_size", 16))
    local_batch_size = int(eval_cfg.get("local_batch_size", 4))
    eval_seed_base = int(eval_cfg.get("seed_base", 500000))
    # per-problem seed window must exceed max_eval_samples to avoid overlap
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
            print(f"[uc] skip pid={pid} (already DONE)", flush=True)
            continue

        atomic_write_json(pdir / "problem.json", prob)
        rollouts_file = pdir / "rollouts.jsonl"
        train_log_file = pdir / "train_log.jsonl"
        entropy_dir = pdir / "entropy"
        entropy_dir.mkdir(exist_ok=True)
        adapter_dir = pdir / "adapter"

        _clean_stale_problem_state(rollouts_file, train_log_file, entropy_dir)

        print(f"[uc] ({p_idx + 1}/{len(problems)}) pid={pid}", flush=True)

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
        prompt_ids = tok(prob["problem"], add_special_tokens=True)["input_ids"]
        hf.save_pretrained(adapter_dir)
        # Co-save tokenizer so vLLM's get_lora_tokenizer(adapter_dir) loads
        # the fast tokenizer instead of falling back to DiaTokenizer (which
        # raises UnicodeEncodeError on lone-surrogate byte tokens).
        tok.save_pretrained(adapter_dir)

        solved = False
        iters_used = 0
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
                if not grade:
                    failed_rollouts.append({"token_ids": list(o.token_ids)})

            any_correct = any(g == 1 for g in step_grades)
            loss_val: float | None = None
            if any_correct:
                append_jsonl(train_log_file, {
                    "iter": it,
                    "n_sampled": k,
                    "n_correct": sum(step_grades),
                    "n_failed": k - sum(step_grades),
                    "loss": None,
                    "stopped": True,
                    "rollout_grades": step_grades,
                    "rollout_H_high_mean": step_H_mean,
                    "rollout_top1_p_mean": step_top1,
                })
                print(
                    f"[uc] pid={pid} iter {it + 1}: got "
                    f"{sum(step_grades)}/{k} correct — next problem",
                    flush=True,
                )
                solved = True
                break

            # Degradation check: if 3 of k rollouts look like collapsed-model
            # output, stop training BEFORE running the NL update so that the
            # last good adapter (saved at end of previous iter) stays on disk.
            iter_degraded, deg_flags = iteration_degraded(step_texts)
            if iter_degraded:
                append_jsonl(train_log_file, {
                    "iter": it,
                    "n_sampled": k,
                    "n_correct": 0,
                    "n_failed": k,
                    "loss": None,
                    "stopped": True,
                    "stop_reason": "degraded",
                    "rollout_grades": step_grades,
                    "rollout_H_high_mean": step_H_mean,
                    "rollout_top1_p_mean": step_top1,
                    "rollout_degraded": deg_flags,
                })
                print(
                    f"[uc] pid={pid} iter {it + 1}: degraded "
                    f"({sum(deg_flags)}/{k} rollouts) — early stop, last "
                    f"good adapter retained",
                    flush=True,
                )
                break

            # All k were wrong → NL update.
            loss_val = _nl_update(
                hf, optimizer, prompt_ids, failed_rollouts,
                max_seq_len, micro_batch, prob_clip, max_grad_norm, device,
            )
            hf.save_pretrained(adapter_dir)
            append_jsonl(train_log_file, {
                "iter": it,
                "n_sampled": k,
                "n_correct": 0,
                "n_failed": k,
                "loss": loss_val,
                "stopped": False,
                "rollout_grades": step_grades,
                "rollout_H_high_mean": step_H_mean,
                "rollout_top1_p_mean": step_top1,
            })
            print(
                f"[uc] pid={pid} iter {it + 1}/{max_iters} all wrong "
                f"loss={loss_val:.4f}",
                flush=True,
            )

        atomic_write_json(pdir / "outcome.json", {
            "pid": pid,
            "solved": solved,
            "iters_used": iters_used,
            "max_iters": max_iters,
            "k": k,
        })

        # POST-EVAL: adaptive sampling with the FINAL adapter, up to
        # max_eval_samples or until first correct. Training-time metrics
        # come from rollouts.jsonl (already written above).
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
            # n_updates = number of "all wrong" iters (i.e., iters that ran NL update).
            # If solved, the final iter broke without updating, so n_updates = iters_used - 1.
            n_updates = (iters_used - 1) if solved else iters_used
            ttt_meta = {
                "iters_used": iters_used, "max_iters": max_iters,
                "k": k, "solved": int(solved),
                "n_updates": n_updates,
            }
            summary = write_per_problem_summary(pdir, train_metrics, post_metrics, ttt_meta)
            print(
                f"[uc] pid={pid} train: solved={train_metrics['solve_train']} "
                f"first_correct@{train_metrics['first_correct_idx_train']} "
                f"of {train_metrics['n_train_samples']} | "
                f"post: solved={post_metrics['solve']} "
                f"first_correct@{post_metrics['first_correct_idx']} "
                f"of {post_metrics['n_samples_taken']}/{max_eval_samples} | "
                f"newly_solved={summary['newly_solved']} regressed={summary['regressed']}",
                flush=True,
            )
            batch_buffer.append(summary)
            if len(batch_buffer) >= local_batch_size:
                agg = write_local_batch_summary(run_root, batch_idx, batch_buffer)
                print(
                    f"[uc] batch_{batch_idx:04d} "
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
            f"[uc] done pid={pid} solved={solved} iters={iters_used}/{max_iters}",
            flush=True,
        )

    # Flush trailing partial batch.
    if eval_enabled and batch_buffer:
        agg = write_local_batch_summary(run_root, batch_idx, batch_buffer)
        print(
            f"[uc] batch_{batch_idx:04d} (partial, n={agg['n_problems']}) "
            f"solve_train={agg['solve_rate_train']:.2f} "
            f"solve_post={agg['solve_rate_post']:.2f}",
            flush=True,
        )

    if eval_enabled:
        run_agg = write_run_eval_summary(run_root)
        if run_agg["n_problems"]:
            print(
                f"[uc] run_summary n={run_agg['n_problems']} "
                f"solve_train={run_agg['solve_rate_train']:.2f} "
                f"solve_post={run_agg['solve_rate_post']:.2f} "
                f"newly_solved={run_agg['n_newly_solved']} "
                f"regressed={run_agg['n_regressed']}",
                flush=True,
            )

    print("[uc] all done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
