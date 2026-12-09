"""Entropy vs token position, split by rollout correctness.

Aggregates mean H_high per token position separately for correct and
incorrect rollouts and saves a side-by-side plot + raw arrays.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from ttt.analysis.entropy import entropies_for_rollout
from ttt.utils.io import atomic_write_json


def _grow(arr: np.ndarray, n: int) -> np.ndarray:
    if n <= len(arr):
        return arr
    out = np.zeros(n, dtype=arr.dtype)
    out[: len(arr)] = arr
    return out


def _iter_rollouts(run_root: Path):
    for rf in run_root.rglob("rollouts.jsonl"):
        # Read pid from problem.json — pdir.name only gives the leaf, which
        # mismatches grade keys when dataset IDs contain "/" (e.g. math_500).
        pmeta_file = rf.parent / "problem.json"
        if pmeta_file.exists():
            pid = json.loads(pmeta_file.read_text())["id"]
        else:
            pid = rf.parent.name
        with rf.open() as f:
            for line in f:
                yield pid, json.loads(line)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-root", required=True)
    ap.add_argument("--vocab-size", type=int, default=152064)
    ap.add_argument(
        "--min-count",
        type=int,
        default=10,
        help="mask positions with fewer surviving rollouts (reduces tail noise)",
    )
    args = ap.parse_args()

    run_root = Path(args.run_root)
    grades_dir = run_root / "grades"
    if not grades_dir.exists():
        print(f"[entropy_by_grade] missing {grades_dir}", file=sys.stderr)
        return 1

    correct: dict[str, set[int]] = {}
    incorrect: dict[str, set[int]] = {}
    # rglob to pick up nested grade files for datasets with "/"-bearing IDs.
    for gf in grades_dir.rglob("*.json"):
        g = json.loads(gf.read_text())
        pid = str(g["id"])
        correct[pid] = set(g.get("correct_idx", []))
        incorrect[pid] = set(g.get("incorrect_idx", []))

    sum_c = np.zeros(0, dtype=np.float64)
    cnt_c = np.zeros(0, dtype=np.int64)
    sum_i = np.zeros(0, dtype=np.float64)
    cnt_i = np.zeros(0, dtype=np.int64)
    n_c = n_i = 0

    for pid, r in _iter_rollouts(run_root):
        ridx = r["rollout_idx"]
        if ridx in correct.get(pid, ()):
            bucket = "c"
        elif ridx in incorrect.get(pid, ()):
            bucket = "i"
        else:
            continue

        e = entropies_for_rollout(r["logprobs_topk"], args.vocab_size)
        h = e["H_high"].astype(np.float64)
        n = len(h)
        if n == 0:
            continue

        if bucket == "c":
            sum_c = _grow(sum_c, n)
            cnt_c = _grow(cnt_c, n)
            sum_c[:n] += h
            cnt_c[:n] += 1
            n_c += 1
        else:
            sum_i = _grow(sum_i, n)
            cnt_i = _grow(cnt_i, n)
            sum_i[:n] += h
            cnt_i[:n] += 1
            n_i += 1

    mean_c = np.where(cnt_c >= args.min_count, sum_c / np.maximum(cnt_c, 1), np.nan)
    mean_i = np.where(cnt_i >= args.min_count, sum_i / np.maximum(cnt_i, 1), np.nan)

    out_dir = run_root / "entropy"
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_dir / "by_grade.npz",
        mean_correct=mean_c,
        count_correct=cnt_c,
        mean_incorrect=mean_i,
        count_incorrect=cnt_i,
    )
    atomic_write_json(
        out_dir / "by_grade_meta.json",
        {"n_correct": n_c, "n_incorrect": n_i, "min_count": args.min_count},
    )

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plots_dir = run_root / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(
        np.arange(len(mean_c)), mean_c,
        label=f"correct (n={n_c})", color="tab:green", linewidth=1,
    )
    ax.plot(
        np.arange(len(mean_i)), mean_i,
        label=f"incorrect (n={n_i})", color="tab:red", linewidth=1,
    )
    ax.set_xlabel("token index")
    ax.set_ylabel("mean H_t (upper bound, nats)")
    ax.set_title("Entropy vs length, split by correctness")
    ax.legend()
    fig.tight_layout()
    fig.savefig(plots_dir / "entropy_vs_length_by_grade.png", dpi=120)
    plt.close(fig)

    print(
        f"[entropy_by_grade] correct={n_c}, incorrect={n_i}, "
        f"max_len_c={len(mean_c)}, max_len_i={len(mean_i)}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
