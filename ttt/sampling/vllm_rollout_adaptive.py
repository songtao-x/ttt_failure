"""Adaptive 1k->hard->4k sampling pipeline in a single vLLM process.

Three stages, one model load:

  Stage 1  : sample up to ``--stage1-rollouts`` rollouts/problem with vLLM.
             After each ``flush_every`` chunk grade the new rollouts
             (math or code, dispatched by ``ttt.sampling.grade._grade_one``);
             if ``n_correct >= --stop-on-correct``, mark the problem
             early-stopped and move on. Persisted per problem:

                 runs/<run>/<pid>/<pid>/rollouts.jsonl
                 runs/<run>/<pid>/<pid>/progress.json   {completed, total, stopped_early}
                 runs/<run>/grades/<pid>.json           {id, n, n_correct, stopped_early}

  Stage 2  : rank problems by pass@1 ascending; write the top
             ``--hard-top`` ids to ``runs/_hard_sets/<run>__hard.{txt,json}``
             via ``scripts/analyze/_extract_hard_set.py``.

  Stage 3  : on the hard set only, continue sampling to
             ``--stage2-rollouts`` rollouts/problem. Seeds continue the
             stage-1 scheme (``seed_base + rollout_idx``) so the per-pid
             draw is a coherent 4096-sample sequence aligned with how
             the existing ``__hard__4k`` launchers work. At end, regrade
             the hard pids so ``grades/<pid>.json`` reflects n=4096.

Resume-safe: each stage reads ``progress.json`` and ``grades/<pid>.json``;
re-entering is idempotent. Use ``--skip-stage1`` to redo only hard-set
extract + stage 3 against an existing run.

The existing ``ttt.sampling.vllm_rollout`` is left untouched — its
launchers do not check ``stopped_early`` so do not point them at a run
this pipeline produced.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import yaml

from ttt.data.loaders import load_problems
from ttt.sampling.grade import _grade_one
from ttt.utils.io import (
    append_jsonl,
    atomic_write_json,
    problem_dir,
    read_progress,
    write_progress,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _safe_grade(text: str, gold: str, dataset: str | None) -> bool:
    try:
        return _grade_one(text, gold, dataset=dataset)
    except BaseException:
        return False


def _grade_many(
    texts: list[str], gold: str, dataset: str | None, workers: int
) -> list[bool]:
    """Grade in parallel; preserves input order."""
    if not texts:
        return []
    if workers <= 1:
        return [_safe_grade(t, gold, dataset) for t in texts]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {
            ex.submit(_safe_grade, t, gold, dataset): i for i, t in enumerate(texts)
        }
        out = [False] * len(texts)
        for fut in as_completed(futs):
            out[futs[fut]] = fut.result()
    return out


def _read_rollout_texts(rollouts_file: Path) -> list[str]:
    """Return the `text` field of every rollout in `rollouts_file`.

    Tolerates malformed JSON lines: skips them with a stderr warning and
    keeps going, so a single corrupt rollout cannot crash an entire stage.
    Pid 1918 in olympiad_bench had a 4MB line truncated mid-write by a
    crashed sampling run, which caused two consecutive stage-3 retries
    (jobs 5010168, 5016388) to die at the end-of-stage regrade.
    """
    if not rollouts_file.exists():
        return []
    out: list[str] = []
    bad = 0
    for i, ln in enumerate(rollouts_file.read_text().splitlines()):
        if not ln:
            continue
        try:
            out.append(json.loads(ln)["text"])
        except json.JSONDecodeError as e:
            bad += 1
            print(f"[regrade] WARN {rollouts_file}: skipping malformed "
                  f"line {i} (char {e.pos}: {e.msg})", file=sys.stderr,
                  flush=True)
    if bad:
        print(f"[regrade] WARN {rollouts_file}: skipped {bad} malformed "
              f"line(s); kept {len(out)} valid", file=sys.stderr, flush=True)
    return out


def _write_grade(grades_dir: Path, pid: str, n: int, n_correct: int,
                 stopped_early: bool) -> None:
    atomic_write_json(grades_dir / f"{pid}.json", {
        "id": pid,
        "n": n,
        "n_correct": n_correct,
        "stopped_early": stopped_early,
    })


def _write_progress_early(pdir: Path, pos: int) -> None:
    """Mark early-stop: total=pos and stopped_early=true."""
    atomic_write_json(pdir / "progress.json", {
        "completed_rollouts": pos,
        "total_rollouts": pos,
        "stopped_early": True,
    })


def _record_from_output(out, pos_in_chunk: int, base_pos: int,
                        base_seed: int, *,
                        no_logprobs: bool = False,
                        correct: bool | None = None) -> dict:
    o = out.outputs[0]
    rec: dict = {
        "rollout_idx": base_pos + pos_in_chunk,
        "seed": base_seed + base_pos + pos_in_chunk,
        "token_ids": list(o.token_ids),
        "text": o.text,
        "finish_reason": o.finish_reason,
    }
    if not no_logprobs:
        step_logprobs: list[dict] = []
        if o.logprobs:
            for step in o.logprobs:
                step_logprobs.append({
                    int(tid): float(lp.logprob) for tid, lp in step.items()
                })
        rec["logprobs_topk"] = step_logprobs
    if correct is not None:
        rec["correct"] = bool(correct)
    return rec


def _make_params(chunk: int, base_seed: int, pos: int, cfg: dict,
                 max_new: int, temperature: float, top_p: float,
                 stop_token_ids, *, no_logprobs: bool = False,
                 tokenizer=None, eos_token_id=None,
                 boxed_loop_threshold: int | None = 10):
    """Build k SamplingParams; opt every request into the boxed-loop stopper
    via extra_args (V1 plugin reads this in update_state/validate_params).
    tokenizer/eos_token_id are accepted for backwards-compat but unused at
    this layer — the engine-level BoxedLoopStopper loads them from
    vllm_config.
    """
    from vllm import SamplingParams
    from ttt.sampling.stop_on_boxed_loop import EXTRA_ARG_KEY
    logprobs_arg = None if no_logprobs else cfg["logprobs_top_k"]
    extra = ({EXTRA_ARG_KEY: int(boxed_loop_threshold)}
             if boxed_loop_threshold is not None else None)
    return [
        SamplingParams(
            n=1,
            temperature=temperature,
            top_p=top_p,
            top_k=cfg["top_k"],
            max_tokens=max_new,
            logprobs=logprobs_arg,
            seed=base_seed + pos + i,
            stop_token_ids=stop_token_ids,
            extra_args=extra,
        )
        for i in range(chunk)
    ]


def _resume_n_correct(rollouts_file: Path, gold: str, dataset: str | None,
                      cached_n: int, cached_nc: int, workers: int) -> tuple[int, int]:
    """Return (n_present, n_correct) reconciled with grades cache.

    If the cache covers all rollouts on disk, reuse it. If more rollouts
    are on disk than cached (death between chunk-flush and grade-write),
    grade only the tail.
    """
    texts = _read_rollout_texts(rollouts_file)
    n = len(texts)
    if n <= cached_n:
        return n, cached_nc
    tail = texts[cached_n:]
    new_correct = sum(_grade_many(tail, gold, dataset, workers))
    return n, cached_nc + new_correct


def run_stage1(llm, problems, run_root: Path, cfg: dict, args,
               max_new: int, temperature: float, top_p: float,
               stop_token_ids, base_seed: int, *,
               tokenizer=None, eos_token_id=None) -> None:
    flush_every = int(cfg["flush_every"])
    grades_dir = run_root / "grades"
    grades_dir.mkdir(parents=True, exist_ok=True)
    target = args.stage1_rollouts

    for p_idx, prob in enumerate(problems):
        pid = prob["id"]
        pdir = problem_dir(run_root, pid)
        pdir.mkdir(parents=True, exist_ok=True)
        meta_file = pdir / "problem.json"
        if not meta_file.exists():
            atomic_write_json(meta_file, prob)
        rollouts_file = pdir / "rollouts.jsonl"

        progress = read_progress(pdir)
        done = int(progress.get("completed_rollouts", 0))
        stopped_early = bool(progress.get("stopped_early", False))

        cached_n, cached_nc = 0, 0
        gf = grades_dir / f"{pid}.json"
        if gf.exists():
            gj = json.loads(gf.read_text())
            cached_n, cached_nc = int(gj["n"]), int(gj["n_correct"])

        if stopped_early or done >= target:
            print(f"[stage1] pid={pid} ({p_idx+1}/{len(problems)}) skip "
                  f"(done={done} early={stopped_early})", flush=True)
            continue

        # reconcile counts: rollouts on disk may exceed cached grades
        pos, n_correct = _resume_n_correct(
            rollouts_file, prob["gold_answer"], prob.get("dataset"),
            cached_n, cached_nc, args.grade_workers,
        )
        if pos != cached_n:
            _write_grade(grades_dir, pid, pos, n_correct, stopped_early=False)

        if n_correct >= args.stop_on_correct:
            _write_progress_early(pdir, pos)
            _write_grade(grades_dir, pid, pos, n_correct, stopped_early=True)
            print(f"[stage1] pid={pid} ({p_idx+1}/{len(problems)}) "
                  f"already past stop (n_correct={n_correct} at {pos})",
                  flush=True)
            continue

        print(f"[stage1] pid={pid} ({p_idx+1}/{len(problems)}) "
              f"resume from {pos}/{target} n_correct={n_correct}",
              flush=True)

        gold = prob["gold_answer"]
        dataset = prob.get("dataset")
        no_lp = bool(getattr(args, "no_logprobs", False))
        store_grade = bool(getattr(args, "store_per_rollout_grade", False))
        while pos < target:
            chunk = min(flush_every, target - pos)
            params = _make_params(chunk, base_seed, pos, cfg, max_new,
                                  temperature, top_p, stop_token_ids,
                                  no_logprobs=no_lp,
                                  tokenizer=tokenizer,
                                  eos_token_id=eos_token_id)
            outputs = llm.generate([prob["problem"]] * chunk, params,
                                   use_tqdm=False)
            # Grade first so per-rollout `correct` can be embedded in the
            # record at write time (matches stage1 chunk semantics).
            texts = [out.outputs[0].text for out in outputs]
            corrects = _grade_many(texts, gold, dataset, args.grade_workers)
            for i, o in enumerate(outputs):
                rec = _record_from_output(
                    o, i, pos, base_seed,
                    no_logprobs=no_lp,
                    correct=(corrects[i] if store_grade else None),
                )
                append_jsonl(rollouts_file, rec)
            pos += chunk
            n_correct += sum(corrects)
            write_progress(pdir, pos, target)
            _write_grade(grades_dir, pid, pos, n_correct, stopped_early=False)
            print(f"[stage1] pid={pid} pos={pos}/{target} "
                  f"n_correct={n_correct}", flush=True)
            if n_correct >= args.stop_on_correct:
                _write_progress_early(pdir, pos)
                _write_grade(grades_dir, pid, pos, n_correct,
                             stopped_early=True)
                print(f"[stage1] pid={pid} EARLY STOP at {pos} "
                      f"(n_correct={n_correct})", flush=True)
                break


def extract_hard_set(run_root: Path, run_name: str, hard_top: int,
                     out_dir: Path) -> list[str]:
    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "analyze" / "_extract_hard_set.py"),
        "--run-root", str(run_root),
        "--out-dir", str(out_dir),
        "--name", run_name,
        "--frac", "0.0",
        "--top-min", str(hard_top),
        "--small-threshold", "0",
    ]
    print(f"[stage2] {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True, cwd=str(REPO_ROOT))
    hard_txt = out_dir / f"{run_name}__hard.txt"
    pids = [ln.strip() for ln in hard_txt.read_text().splitlines() if ln.strip()]
    return pids


def run_stage3(llm, problems, hard_ids: list[str], run_root: Path, cfg: dict,
               args, max_new: int, temperature: float, top_p: float,
               stop_token_ids, base_seed: int, *,
               tokenizer=None, eos_token_id=None) -> None:
    flush_every = int(cfg["flush_every"])
    by_id = {p["id"]: p for p in problems}
    target = args.stage2_rollouts
    grades_dir = run_root / "grades"
    grades_dir.mkdir(parents=True, exist_ok=True)

    # When the user provides the hard list explicitly (e.g. zerocor sets that
    # never went through stage 2), trust it: skip the "needs >=64 rollouts and
    # n_correct < stop_on_correct" gate that's only meaningful for the
    # default top-K selection on a fresh stage 1.
    trust_list = bool(getattr(args, "hard_list_file", None))
    no_lp = bool(getattr(args, "no_logprobs", False))
    store_grade = bool(getattr(args, "store_per_rollout_grade", False))

    for h_idx, pid in enumerate(hard_ids):
        prob = by_id.get(pid)
        if prob is None:
            print(f"[stage3] WARN pid={pid} not in dataset; skip",
                  flush=True)
            continue
        pdir = problem_dir(run_root, pid)
        rollouts_file = pdir / "rollouts.jsonl"
        progress = read_progress(pdir)
        done = int(progress.get("completed_rollouts", 0))

        gf = grades_dir / f"{pid}.json"
        if not trust_list:
            # Gate: only promote to 4k if the problem has completed >= 64
            # rollouts and still has < stop_on_correct correct. Problems
            # the model already solves easily are not worth the 4k spend.
            if gf.exists():
                gj = json.loads(gf.read_text())
                n_have = int(gj.get("n", 0))
                n_correct = int(gj.get("n_correct", 0))
                if n_have < 64:
                    print(f"[stage3] pid={pid} skip: only {n_have} rollouts "
                          f"so far (<64)", flush=True)
                    continue
                if n_correct >= args.stop_on_correct:
                    print(f"[stage3] pid={pid} skip: n_correct={n_correct} "
                          f">= {args.stop_on_correct} (not hard enough for 4k)",
                          flush=True)
                    continue
            else:
                print(f"[stage3] pid={pid} skip: no grades file (stage-1 "
                      f"hasn't graded this pid yet)", flush=True)
                continue

        if progress.get("stopped_early", False):
            print(f"[stage3] WARN pid={pid} was early-stopped at {done} "
                  f"yet selected as hard — unexpected. Continuing anyway.",
                  flush=True)

        if done >= target:
            print(f"[stage3] pid={pid} already at {done}/{target}; skip",
                  flush=True)
            continue

        print(f"[stage3] pid={pid} ({h_idx+1}/{len(hard_ids)}) "
              f"continue {done} -> {target}", flush=True)

        pos = done
        gold = prob["gold_answer"]
        dataset = prob.get("dataset")
        while pos < target:
            chunk = min(flush_every, target - pos)
            params = _make_params(chunk, base_seed, pos, cfg, max_new,
                                  temperature, top_p, stop_token_ids,
                                  no_logprobs=no_lp,
                                  tokenizer=tokenizer,
                                  eos_token_id=eos_token_id)
            outputs = llm.generate([prob["problem"]] * chunk, params,
                                   use_tqdm=False)
            # Per-chunk grade so `correct` can be embedded per rollout and
            # the cumulative count tracked incrementally (no end-of-job
            # blocking regrade for the new rollouts).
            texts = [out.outputs[0].text for out in outputs]
            corrects = _grade_many(texts, gold, dataset, args.grade_workers)
            for i, out in enumerate(outputs):
                append_jsonl(
                    rollouts_file,
                    _record_from_output(
                        out, i, pos, base_seed,
                        no_logprobs=no_lp,
                        correct=(corrects[i] if store_grade else None),
                    ),
                )
            pos += chunk
            write_progress(pdir, pos, target)
            print(f"[stage3] pid={pid} pos={pos}/{target} "
                  f"chunk_correct={sum(corrects)}", flush=True)

        # Update aggregate grade. For runs where every rollout carries
        # `correct`, we could sum from disk; safest is to read all texts and
        # regrade. With no_logprobs + slim records, `text` is still present.
        texts = _read_rollout_texts(rollouts_file)
        corrects = _grade_many(texts, prob["gold_answer"],
                               prob.get("dataset"), args.grade_workers)
        n_correct = sum(corrects)
        _write_grade(grades_dir, pid, len(texts), n_correct,
                     stopped_early=False)
        print(f"[stage3] pid={pid} regrade: n={len(texts)} "
              f"n_correct={n_correct}", flush=True)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="HF model id or path")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--config",
                    default=str(REPO_ROOT / "configs/sampling_default.yaml"))
    ap.add_argument("--run-root", type=str, default=None,
                    help="override per-run output dir; default: runs/<run-name>")
    ap.add_argument("--hard-sets-dir", type=str, default=None,
                    help="override hard-set output dir; default: runs/_hard_sets")
    ap.add_argument("--stage1-rollouts", type=int, default=1024)
    ap.add_argument("--stop-on-correct", type=int, default=2)
    ap.add_argument("--hard-top", type=int, default=30)
    ap.add_argument("--stage2-rollouts", type=int, default=4096)
    ap.add_argument("--max-new-tokens", type=int, default=None)
    ap.add_argument("--max-model-len", type=int, default=None)
    ap.add_argument("--tensor-parallel-size", type=int, default=None)
    ap.add_argument("--problem-limit", type=int, default=None)
    ap.add_argument("--problem-ids", nargs="*", default=None,
                    help="restrict sampling to these problem ids (applied "
                         "before --problem-limit and sharding). Use to "
                         "re-sample only the pids that went through TTT.")
    ap.add_argument("--problem-ids-file", type=str, default=None,
                    help="path to a .txt of problem ids (one per line) to "
                         "restrict sampling to. Same effect as --problem-ids "
                         "but survives lists too long for a command line. "
                         "Merged with --problem-ids when both are given.")
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--top-p", type=float, default=None)
    ap.add_argument("--seed-base", type=int, default=None,
                    help="override seed_base from the config; rollout seeds are "
                         "seed_base + rollout_idx, so this re-samples the same "
                         "problems on a fresh stream (seed-replicate studies).")
    ap.add_argument("--top-k", type=int, default=None,
                    help="override top_k from config (-1 disables). "
                         "Exists so launchers can pin the FULL sampling "
                         "envelope instead of inheriting the mutable "
                         "configs/sampling_default.yaml.")
    ap.add_argument("--prompt-format", type=str, default=None,
                    choices=[None, "raw", "qwen_chat", "qwen_thinking_chat",
                             "olmo_chat", "llama_chat"])
    ap.add_argument("--grade-workers", type=int, default=16)
    ap.add_argument("--shard-id", type=int, default=0,
                    help="stage-1 problem shard id (this task handles "
                         "problems[shard_id::num_shards])")
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--skip-stage1", action="store_true",
                    help="skip stage 1; run hard-extract + stage 3 only")
    ap.add_argument("--skip-stage2", action="store_true",
                    help="skip hard-set extraction (and stage 3); use for "
                         "array tasks running stage 1 on their shard only")
    ap.add_argument("--skip-stage3", action="store_true",
                    help="run stage 1 + hard-extract only (no 4k continuation)")
    ap.add_argument("--hard-list-file", type=str, default=None,
                    help="path to a .txt of pids (one per line) used as the "
                         "stage-3 hard set, bypassing top-K extraction. "
                         "Useful for zero-correct continuation jobs.")
    ap.add_argument("--no-logprobs", action="store_true",
                    help="don't request or store logprobs_topk in rollout "
                         "records. ~60x smaller files; entropy can be "
                         "recomputed at training time via teacher-forcing.")
    ap.add_argument("--store-per-rollout-grade", action="store_true",
                    help="embed a `correct` boolean in each rollout record "
                         "at sampling time (in addition to the aggregate "
                         "grades/<pid>.json file).")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    max_new = args.max_new_tokens or cfg["max_new_tokens"]
    temperature = (args.temperature if args.temperature is not None
                   else cfg["temperature"])
    top_p = args.top_p if args.top_p is not None else cfg["top_p"]
    # cfg is the single source of top_k for both SamplingParams and the
    # run's meta record, so overriding it here covers every downstream read.
    if args.top_k is not None:
        cfg["top_k"] = args.top_k
    # cfg is the single source of seed_base for both SamplingParams and the
    # run's meta record, so override it here to cover every downstream read.
    if args.seed_base is not None:
        cfg["seed_base"] = int(args.seed_base)
    base_seed = cfg["seed_base"]

    all_problems = load_problems(args.dataset, prompt_format=args.prompt_format)
    if args.problem_ids_file:
        pf = Path(args.problem_ids_file)
        if not pf.is_absolute():
            pf = REPO_ROOT / pf
        from_file = [ln.strip() for ln in pf.read_text().splitlines() if ln.strip()]
        args.problem_ids = sorted(set(from_file) | set(args.problem_ids or []))
        print(f"[pipeline] problem-ids-file {pf} -> {len(from_file)} ids",
              flush=True)
    if args.problem_ids:
        want = set(args.problem_ids)
        all_problems = [p for p in all_problems if str(p["id"]) in want]
        missing = want - {str(p["id"]) for p in all_problems}
        if missing:
            print(f"[pipeline] WARN: {len(missing)} requested pids not found "
                  f"in {args.dataset}: {sorted(missing)}", flush=True)
        if not all_problems:
            print("[pipeline] FATAL: --problem-ids matched no problems",
                  flush=True)
            return 3
    if args.problem_limit:
        all_problems = all_problems[: args.problem_limit]
    if args.num_shards > 1:
        stage1_problems = all_problems[args.shard_id :: args.num_shards]
    else:
        stage1_problems = all_problems
    print(f"[pipeline] dataset={args.dataset} total_problems={len(all_problems)} "
          f"shard={args.shard_id}/{args.num_shards} "
          f"stage1_problems={len(stage1_problems)} "
          f"model={args.model} run={args.run_name}", flush=True)

    run_root = (Path(args.run_root) if args.run_root
                else REPO_ROOT / "runs" / args.run_name)
    if not run_root.is_absolute():
        run_root = REPO_ROOT / run_root
    hard_sets_dir = (Path(args.hard_sets_dir) if args.hard_sets_dir
                     else REPO_ROOT / "runs" / "_hard_sets")
    if not hard_sets_dir.is_absolute():
        hard_sets_dir = REPO_ROOT / hard_sets_dir
    run_root.mkdir(parents=True, exist_ok=True)
    hard_sets_dir.mkdir(parents=True, exist_ok=True)
    print(f"[pipeline] run_root={run_root}", flush=True)
    print(f"[pipeline] hard_sets_dir={hard_sets_dir}", flush=True)
    # Resolved before meta.json is written so the run records the values it
    # actually ran with. max_model_len especially: vLLM caps generation at
    # min(prompt_len + max_tokens, max_model_len), so a run whose meta omits it
    # cannot be checked for silent clipping after the fact. dtype and
    # gpu_memory_utilization still come from the mutable config file, so record
    # them too -- otherwise editing that file makes past runs unattributable.
    tp = (args.tensor_parallel_size if args.tensor_parallel_size
          else cfg.get("tensor_parallel_size", 1))
    max_model_len = (args.max_model_len if args.max_model_len
                     else cfg["max_model_len"])

    atomic_write_json(run_root / "meta.json", {
        "model": args.model,
        "dataset": args.dataset,
        "pipeline": "adaptive_hardset",
        "stage1_rollouts": args.stage1_rollouts,
        "stop_on_correct": args.stop_on_correct,
        "hard_top": args.hard_top,
        "stage2_rollouts": args.stage2_rollouts,
        "max_new_tokens": max_new,
        "prompt_format": args.prompt_format,
        "sampling": {
            "temperature": temperature,
            "top_p": top_p,
            "top_k": cfg["top_k"],
            "logprobs_top_k": cfg["logprobs_top_k"],
            "seed_base": base_seed,
        },
        "engine": {
            "max_model_len": max_model_len,
            "tensor_parallel_size": tp,
            "dtype": cfg["dtype"],
            "gpu_memory_utilization": cfg["gpu_memory_utilization"],
            "no_logprobs": bool(getattr(args, "no_logprobs", False)),
        },
        # num_shards only: every array task writes this same meta.json, so a
        # per-task shard_id here would just record whichever task raced last.
        "num_shards": args.num_shards,
    })

    from vllm import LLM
    from transformers import AutoTokenizer
    enforce_eager = os.environ.get("VLLM_ATTENTION_BACKEND") == \
        "DUAL_CHUNK_FLASH_ATTN"
    from ttt.sampling.stop_on_boxed_loop import BoxedLoopStopper
    llm = LLM(
        model=args.model,
        dtype=cfg["dtype"],
        gpu_memory_utilization=cfg["gpu_memory_utilization"],
        max_model_len=max_model_len,
        tensor_parallel_size=tp,
        enforce_eager=enforce_eager,
        logits_processors=[BoxedLoopStopper],
    )

    # Always load tokenizer: needed for boxed-loop logits processor and
    # (when chat-format) for the im_end stop token id.
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    eos_token_id = tok.eos_token_id
    stop_token_ids = None
    if args.prompt_format in ("qwen_chat", "qwen_thinking_chat", "olmo_chat"):
        im_end_id = tok.convert_tokens_to_ids("<|im_end|>")
        if isinstance(im_end_id, int) and im_end_id != tok.unk_token_id:
            stop_token_ids = [im_end_id]
            # Prefer im_end as the "force EOS" target for chat-format models.
            eos_token_id = im_end_id
    elif args.prompt_format == "llama_chat":
        # Llama-3.x ends an assistant turn with <|eot_id|>, not the
        # <|end_of_text|> that tok.eos_token_id may report. Without this the
        # model runs past the turn boundary and keeps writing.
        eot_id = tok.convert_tokens_to_ids("<|eot_id|>")
        if isinstance(eot_id, int) and eot_id != tok.unk_token_id:
            stop_token_ids = [eot_id]
            eos_token_id = eot_id

    t0 = time.time()
    if not args.skip_stage1:
        print(f"[pipeline] STAGE 1: up to {args.stage1_rollouts}/problem, "
              f"early-stop at {args.stop_on_correct} correct", flush=True)
        run_stage1(llm, stage1_problems, run_root, cfg, args, max_new,
                   temperature, top_p, stop_token_ids, base_seed,
                   tokenizer=tok, eos_token_id=eos_token_id)
        print(f"[pipeline] stage 1 done in "
              f"{(time.time() - t0) / 3600:.2f}h", flush=True)

    if args.skip_stage2:
        print("[pipeline] --skip-stage2 set; exiting after stage 1 shard",
              flush=True)
        return 0

    if args.hard_list_file:
        hl = Path(args.hard_list_file)
        if not hl.is_absolute():
            hl = REPO_ROOT / hl
        hard_ids = [ln.strip() for ln in hl.read_text().splitlines() if ln.strip()]
        print(f"[pipeline] STAGE 2: read {len(hard_ids)} pids from "
              f"{hl} (top-K extraction bypassed)", flush=True)
    else:
        print(f"[pipeline] STAGE 2: extract top-{args.hard_top} hardest",
              flush=True)
        hard_ids = extract_hard_set(run_root, args.run_name, args.hard_top,
                                    hard_sets_dir)

    if args.skip_stage3:
        print("[pipeline] --skip-stage3 set; exiting after hard-extract",
              flush=True)
        return 0

    t1 = time.time()
    print(f"[pipeline] STAGE 3: continue {len(hard_ids)} hard problems "
          f"to {args.stage2_rollouts}/problem", flush=True)
    run_stage3(llm, all_problems, hard_ids, run_root, cfg, args, max_new,
               temperature, top_p, stop_token_ids, base_seed,
               tokenizer=tok, eos_token_id=eos_token_id)
    print(f"[pipeline] stage 3 done in "
          f"{(time.time() - t1) / 3600:.2f}h", flush=True)
    print(f"[pipeline] all stages done in "
          f"{(time.time() - t0) / 3600:.2f}h", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
