"""Offline re-score of existing code rollouts with the CURRENT grader.

Grading is offline (no GPU / no re-sampling): reads the per-shard
`*__rollouts.jsonl` written by the wholeset_avg8 eval, re-runs
`grade_code_one` on each stored `text`, and recomputes avg@k / pass@k per
dataset. Use it after a grader change (e.g. the LCB functional arg-passing fix)
to measure the impact without re-generating.

Parallel via threads (each grade spawns its own subprocess, so the parent is
I/O-bound and the GIL is released during subprocess waits).

Usage (CPU only):
    python scripts/eval/rescore_rollouts.py \
        --dataset livecodebench_v5 \
        --glob 'runs/_quick_eval/wholeset_lcb__*__16k_chat__shard*of*__rollouts.jsonl' \
        --k 8 --workers 16 --grade-timeout 8 \
        --out runs/_quick_eval/wholeset_lcb__REGRADE__stats.json
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from ttt.data.loaders import load_problems          # noqa: E402
from ttt.sampling.grade_code import grade_code_one    # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True,
                    help="dataset name for grading + gold lookup")
    ap.add_argument("--glob", action="append", required=True,
                    help="glob for per-shard *__rollouts.jsonl (repeatable)")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--grade-timeout", type=float, default=8.0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    gold = {str(p["id"]): p["gold_answer"] for p in load_problems(args.dataset)}

    files: list[str] = []
    for g in args.glob:
        p = g if Path(g).is_absolute() else str(REPO_ROOT / g)
        files.extend(sorted(glob.glob(p)))
    if not files:
        print(f"[rescore] no files matched {args.glob}"); return 1
    recs = []
    for f in files:
        with open(f) as fh:
            for line in fh:
                try:
                    recs.append(json.loads(line))
                except Exception:
                    continue
    print(f"[rescore] {args.dataset}: {len(recs)} rollouts from {len(files)} files; "
          f"regrading with timeout={args.grade_timeout}s workers={args.workers}", flush=True)

    def regrade(r):
        pid = str(r["pid"])
        if pid not in gold:
            return (pid, bool(r.get("correct")), bool(r.get("correct")))
        new = bool(grade_code_one(r["text"], gold[pid], args.dataset,
                                  timeout=args.grade_timeout))
        return (pid, bool(r.get("correct")), new)

    new_by_pid: dict[str, list[bool]] = {}
    old_by_pid: dict[str, list[bool]] = {}
    done = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for pid, old, new in ex.map(regrade, recs):
            new_by_pid.setdefault(pid, []).append(new)
            old_by_pid.setdefault(pid, []).append(old)
            done += 1
            if done % 200 == 0:
                print(f"[rescore] {done}/{len(recs)}", flush=True)

    def stats(by_pid):
        n = len(by_pid)
        avg = sum(sum(c[:args.k]) / args.k for c in by_pid.values()) / n
        pas = sum(1 for c in by_pid.values() if any(c[:args.k])) / n
        return n, avg, pas

    n, old_avg, old_pas = stats(old_by_pid)
    _, new_avg, new_pas = stats(new_by_pid)
    flipped = sum(1 for pid in new_by_pid
                  if any(new_by_pid[pid]) and not any(old_by_pid[pid]))
    print("=" * 70)
    print(f"[rescore] {args.dataset}  n_problems={n}  k={args.k}")
    print(f"[rescore]   OLD  avg@{args.k}={old_avg:.4f}  pass@{args.k}={old_pas:.4f}")
    print(f"[rescore]   NEW  avg@{args.k}={new_avg:.4f}  pass@{args.k}={new_pas:.4f}")
    print(f"[rescore]   delta avg={new_avg-old_avg:+.4f}  pass={new_pas-old_pas:+.4f}  "
          f"problems 0/8 -> >=1: {flipped}")

    out = {"dataset": args.dataset, "n_problems": n, "k": args.k,
           "old": {f"avg@{args.k}": round(old_avg, 4), f"pass@{args.k}": round(old_pas, 4)},
           "new": {f"avg@{args.k}": round(new_avg, 4), f"pass@{args.k}": round(new_pas, 4)},
           "problems_flipped_0_to_pass": flipped}
    if args.out:
        outp = Path(args.out) if Path(args.out).is_absolute() else REPO_ROOT / args.out
        outp.parent.mkdir(parents=True, exist_ok=True)
        outp.write_text(json.dumps(out, indent=2))
        print(f"[rescore] wrote {outp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
