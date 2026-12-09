"""Sample N rollouts/problem with vLLM, save completions + top-k logprobs.

Resume-safe: each problem keeps a progress.json; on restart we only sample the
remaining rollouts. Designed for SLURM job arrays where each task picks a
problem-shard via --shard-id / --num-shards.

Output layout::

    runs/<run_name>/<problem_id_prefix>/<problem_id>/
        rollouts.jsonl     # one line per rollout (resume-appendable)
        progress.json      # {completed_rollouts, total_rollouts}
    runs/<run_name>/meta.json   # run-wide config snapshot
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import yaml

from ttt.data.loaders import load_problems
from ttt.utils.io import (
    append_jsonl,
    atomic_write_json,
    problem_dir,
    read_progress,
    write_progress,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="HF model id or path")
    ap.add_argument("--dataset", required=True, help="dataset name (under datasets/)")
    ap.add_argument("--run-name", required=True, help="subdir under runs/")
    ap.add_argument("--config", default=str(REPO_ROOT / "configs/sampling_default.yaml"))
    ap.add_argument("--num-rollouts", type=int, default=None, help="override config")
    ap.add_argument("--max-new-tokens", type=int, default=None, help="override config")
    ap.add_argument("--max-model-len", type=int, default=None,
                    help="override config (must be <= the model's max_position_embeddings)")
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--tensor-parallel-size", type=int, default=None,
                    help="override config")
    ap.add_argument("--problem-limit", type=int, default=None,
                    help="cap problems (for smoke tests)")
    ap.add_argument("--only-problem-id", type=str, default=None,
                    help="restrict to a single problem (used by Phase-3 resample)")
    ap.add_argument("--problem-ids-file", type=str, default=None,
                    help="path to a file with one problem id per line; restrict "
                         "the run to this subset (used for hard-subset sampling)")
    ap.add_argument("--temperature", type=float, default=None,
                    help="override sampling temperature from config")
    ap.add_argument("--top-p", type=float, default=None,
                    help="override sampling top_p from config")
    ap.add_argument("--prompt-format", type=str, default=None,
                    choices=[None, "raw", "qwen_chat", "olmo_chat",
                             "llama_chat"],
                    help="wrap math problems in a chat template "
                         "(qwen_chat: base Qwen2.5-7B; "
                         "olmo_chat: Olmo-3-Instruct; "
                         "llama_chat: Llama-3.x Instruct)")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    # GPU pinning is the caller's responsibility via CUDA_VISIBLE_DEVICES.
    # Do NOT set it from Python — that would clobber shell-set mappings and
    # collapse all workers onto one physical GPU.
    cfg = yaml.safe_load(Path(args.config).read_text())
    num_rollouts = args.num_rollouts or cfg["num_rollouts"]
    max_new = args.max_new_tokens or cfg["max_new_tokens"]
    temperature = args.temperature if args.temperature is not None else cfg["temperature"]
    top_p = args.top_p if args.top_p is not None else cfg["top_p"]

    problems = load_problems(args.dataset, prompt_format=args.prompt_format)
    if args.only_problem_id:
        problems = [p for p in problems if p["id"] == args.only_problem_id]
        if not problems:
            print(f"[rollout] no problem with id={args.only_problem_id} in {args.dataset}", flush=True)
            return 1
    if args.problem_ids_file:
        wanted = {ln.strip() for ln in Path(args.problem_ids_file).read_text().splitlines() if ln.strip()}
        problems = [p for p in problems if p["id"] in wanted]
        missing = wanted - {p["id"] for p in problems}
        print(f"[rollout] problem-ids-file: {len(wanted)} requested, {len(problems)} matched, "
              f"{len(missing)} missing", flush=True)
        if missing:
            print(f"[rollout] missing ids (first 5): {list(missing)[:5]}", flush=True)
        if not problems:
            return 1
    if args.problem_limit:
        problems = problems[: args.problem_limit]
    # shard by index (stable): task k handles indices k, k+num_shards, k+2*num_shards, ...
    shard = problems[args.shard_id :: args.num_shards]
    print(f"[rollout] dataset={args.dataset} problems={len(problems)} "
          f"shard={args.shard_id}/{args.num_shards} this_shard={len(shard)}", flush=True)

    run_root = REPO_ROOT / "runs" / args.run_name
    run_root.mkdir(parents=True, exist_ok=True)
    atomic_write_json(run_root / "meta.json", {
        "model": args.model, "dataset": args.dataset,
        "num_rollouts": num_rollouts, "max_new_tokens": max_new,
        "prompt_format": args.prompt_format,
        "sampling": {
            "temperature": temperature,
            "top_p": top_p,
            "top_k": cfg["top_k"],
            "logprobs_top_k": cfg["logprobs_top_k"],
            "seed_base": cfg["seed_base"],
        },
    })

    # Lazy-import vLLM so --help works without a GPU
    from vllm import LLM, SamplingParams  # noqa: WPS433
    from transformers import AutoTokenizer

    tp = args.tensor_parallel_size if args.tensor_parallel_size else cfg.get("tensor_parallel_size", 1)
    max_model_len = args.max_model_len if args.max_model_len else cfg["max_model_len"]
    # DualChunkFlashAttention (Qwen2.5-*-1M) is incompatible with CUDA graphs.
    enforce_eager = os.environ.get("VLLM_ATTENTION_BACKEND") == "DUAL_CHUNK_FLASH_ATTN"
    llm = LLM(
        model=args.model,
        dtype=cfg["dtype"],
        gpu_memory_utilization=cfg["gpu_memory_utilization"],
        max_model_len=max_model_len,
        tensor_parallel_size=tp,
        enforce_eager=enforce_eager,
    )

    # Stop on the chat format's turn-end token, in addition to default EOS.
    stop_token_ids = None
    if args.prompt_format in ("qwen_chat", "olmo_chat", "llama_chat"):
        tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
        end_tok = ("<|eot_id|>" if args.prompt_format == "llama_chat"
                   else "<|im_end|>")
        end_id = tok.convert_tokens_to_ids(end_tok)
        if isinstance(end_id, int) and end_id != tok.unk_token_id:
            stop_token_ids = [end_id]

    sampling = SamplingParams(
        n=1,
        temperature=temperature,
        top_p=top_p,
        top_k=cfg["top_k"],
        max_tokens=max_new,
        logprobs=cfg["logprobs_top_k"],
        seed=None,  # per-request seed set below for reproducibility/resume
        stop_token_ids=stop_token_ids,
    )

    total_start = time.time()
    for p_idx, prob in enumerate(shard):
        pdir = problem_dir(run_root, prob["id"])
        pdir.mkdir(parents=True, exist_ok=True)
        progress = read_progress(pdir)
        done = int(progress.get("completed_rollouts", 0))
        if done >= num_rollouts:
            continue
        rollouts_file = pdir / "rollouts.jsonl"
        # write problem metadata once
        meta_file = pdir / "problem.json"
        if not meta_file.exists():
            atomic_write_json(meta_file, prob)

        remaining = num_rollouts - done
        # batch in chunks of `flush_every` for resume granularity
        flush_every = int(cfg["flush_every"])
        print(f"[rollout] problem {prob['id']} ({p_idx + 1}/{len(shard)}) "
              f"done={done}/{num_rollouts} remaining={remaining}", flush=True)

        pos = done
        while pos < num_rollouts:
            chunk = min(flush_every, num_rollouts - pos)
            prompts = [prob["problem"]] * chunk
            # seed each request deterministically so we can re-derive which rollout is which
            params_list = []
            for i in range(chunk):
                sp = SamplingParams(
                    n=1,
                    temperature=cfg["temperature"],
                    top_p=cfg["top_p"],
                    top_k=cfg["top_k"],
                    max_tokens=max_new,
                    logprobs=cfg["logprobs_top_k"],
                    seed=cfg["seed_base"] + pos + i,
                )
                params_list.append(sp)
            outputs = llm.generate(prompts, params_list, use_tqdm=False)

            for i, out in enumerate(outputs):
                o = out.outputs[0]
                # serialize top-k logprobs compactly: list[ dict[token_id->logprob] ]
                step_logprobs: list[dict[int, float]] = []
                if o.logprobs:
                    for step in o.logprobs:
                        step_logprobs.append({
                            int(tid): float(lp.logprob) for tid, lp in step.items()
                        })
                record = {
                    "rollout_idx": pos + i,
                    "seed": cfg["seed_base"] + pos + i,
                    "token_ids": list(o.token_ids),
                    "text": o.text,
                    "finish_reason": o.finish_reason,
                    "logprobs_topk": step_logprobs,
                }
                append_jsonl(rollouts_file, record)
            pos += chunk
            write_progress(pdir, pos, num_rollouts)

    elapsed = time.time() - total_start
    print(f"[rollout] shard {args.shard_id} done in {elapsed/3600:.2f}h", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
