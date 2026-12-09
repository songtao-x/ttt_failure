"""Token-level predictive entropy from stored top-k logprobs.

H_t = -sum_v p(v) log p(v) over the stored top-k vocab slice. This is an
*upper-bound-friendly* approximation: the tail mass is unknown, so we add a
"tail bucket" with the remaining probability concentrated at one token (lower
bound on true entropy) OR smeared uniformly over (V - k) tokens (upper bound).
Both are written.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

from ttt.utils.io import atomic_write_json


def entropy_from_topk(topk: dict[int, float], vocab_size: int = 152064) -> dict:
    """Compute step entropy bounds from {token_id: logprob} top-k slice.

    Returns both lower- and upper-bound estimates of H_t and the top-1 prob.
    """
    if not topk:
        return {"H_low": 0.0, "H_high": 0.0, "top1_p": 1.0}
    lps = np.array(list(topk.values()), dtype=np.float64)
    ps = np.exp(lps)
    p_head = float(np.clip(ps.sum(), 0.0, 1.0))
    # kept-slice entropy (nats)
    head_H = float(-(ps * lps).sum())
    tail_mass = max(0.0, 1.0 - p_head)
    tail_slots = max(1, vocab_size - len(topk))
    if tail_mass > 0:
        # upper: uniform tail over all unseen tokens
        H_high = head_H + tail_mass * (math.log(tail_slots) - math.log(tail_mass))
        # lower: all tail mass on a single unseen token
        H_low = head_H - tail_mass * math.log(tail_mass)
    else:
        H_high = head_H
        H_low = head_H
    top1_p = float(ps.max())
    return {"H_low": H_low, "H_high": H_high, "top1_p": top1_p, "p_head": p_head}


def entropies_for_rollout(topks: list[dict[int, float]], vocab_size: int) -> dict:
    Hs_low = np.zeros(len(topks), dtype=np.float32)
    Hs_high = np.zeros(len(topks), dtype=np.float32)
    top1 = np.zeros(len(topks), dtype=np.float32)
    for i, tk in enumerate(topks):
        r = entropy_from_topk(tk, vocab_size=vocab_size)
        Hs_low[i] = r["H_low"]
        Hs_high[i] = r["H_high"]
        top1[i] = r["top1_p"]
    return {"H_low": Hs_low, "H_high": Hs_high, "top1_p": top1}


def _iter_rollouts(run_root: Path):
    for rf in run_root.rglob("rollouts.jsonl"):
        pdir = rf.parent
        with rf.open() as f:
            for line in f:
                yield pdir, json.loads(line)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-root", required=True)
    ap.add_argument("--vocab-size", type=int, default=152064,
                    help="Qwen2.5-7B vocab size")
    ap.add_argument("--only-incorrect", action="store_true",
                    help="only process rollouts flagged incorrect in grades/")
    args = ap.parse_args()

    run_root = Path(args.run_root)
    out_dir = run_root / "entropy"
    out_dir.mkdir(parents=True, exist_ok=True)

    # per-problem aggregate: mean H curve over rollouts (truncated/aligned at length)
    per_problem_stats: dict[str, dict] = {}

    pid_cache: dict[Path, str] = {}
    for pdir, r in _iter_rollouts(run_root):
        # Read pid from problem.json — pdir.name only gives the leaf, which is
        # wrong for datasets whose IDs contain "/" (e.g. math_500's
        # "test/algebra/1234.json"). Cache per pdir to avoid re-reading.
        pid = pid_cache.get(pdir)
        if pid is None:
            pmeta = json.loads((pdir / "problem.json").read_text())
            pid = pmeta["id"]
            pid_cache[pdir] = pid
        if args.only_incorrect:
            gfile = run_root / "grades" / f"{pid}.json"
            if not gfile.exists():
                continue
            g = json.loads(gfile.read_text())
            if r["rollout_idx"] not in set(g.get("incorrect_idx", [])):
                continue

        e = entropies_for_rollout(r["logprobs_topk"], args.vocab_size)

        out_file = out_dir / f"{pid}__{r['rollout_idx']}.npz"
        out_file.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out_file,
            H_low=e["H_low"], H_high=e["H_high"], top1_p=e["top1_p"],
        )

        stats = per_problem_stats.setdefault(pid, {"lengths": [], "mean_H_high": []})
        stats["lengths"].append(int(len(e["H_high"])))
        stats["mean_H_high"].append(float(e["H_high"].mean() if len(e["H_high"]) else 0.0))

    atomic_write_json(out_dir / "summary.json", per_problem_stats)
    return 0


if __name__ == "__main__":
    sys.exit(main())
