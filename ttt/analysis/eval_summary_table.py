"""Aggregate per-problem eval_summary.json files into per-run tables.

For each run root under ``runs/`` (or a user-supplied root) that contains
``<pid>/eval_summary.json`` files, write:

  <run_root>/eval_summary_table.tsv   -- per-problem rows
  <run_root>/eval_summary_table.json  -- rows + aggregate stats

Columns: pid, first_correct_idx_train, first_correct_idx_post,
lift_first_correct_idx, solve_train, solve_post, ttt_solved.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

from ttt.utils.io import atomic_write_json, load_json


COLUMNS = [
    "pid",
    "first_correct_idx_train",
    "first_correct_idx_post",
    "lift_first_correct_idx",
    "solve_train",
    "solve_post",
    "ttt_solved",
]


def _row_from_eval_summary(d: dict[str, Any]) -> dict[str, Any]:
    train = d.get("train") or {}
    post = d.get("post") or {}
    ttt = d.get("ttt") or {}
    return {
        "pid": d.get("pid"),
        "first_correct_idx_train": train.get("first_correct_idx_train"),
        "first_correct_idx_post": post.get("first_correct_idx"),
        "lift_first_correct_idx": d.get("lift_first_correct_idx"),
        "solve_train": train.get("solve_train"),
        "solve_post": post.get("solve"),
        "ttt_solved": ttt.get("solved"),
    }


def _aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    lifts = [r["lift_first_correct_idx"] for r in rows
             if r["lift_first_correct_idx"] is not None]
    solve_train = [r["solve_train"] for r in rows if r["solve_train"] is not None]
    solve_post = [r["solve_post"] for r in rows if r["solve_post"] is not None]
    return {
        "n_problems": n,
        "n_with_lift": len(lifts),
        "mean_lift": (sum(lifts) / len(lifts)) if lifts else None,
        "n_lift_positive": sum(1 for x in lifts if x > 0),
        "n_lift_zero": sum(1 for x in lifts if x == 0),
        "n_lift_negative": sum(1 for x in lifts if x < 0),
        "solve_train_rate": (sum(solve_train) / len(solve_train)) if solve_train else None,
        "solve_post_rate": (sum(solve_post) / len(solve_post)) if solve_post else None,
    }


def collect_run(run_root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for summary in sorted(run_root.glob("*/eval_summary.json")):
        d = load_json(summary)
        if d is None:
            continue
        row = _row_from_eval_summary(d)
        if row["pid"] is None:
            row["pid"] = summary.parent.name
        rows.append(row)
    rows.sort(key=lambda r: str(r["pid"]))
    return rows


def write_tsv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, delimiter="\t")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r[k]) for k in COLUMNS})


def process_run(run_root: Path) -> dict[str, Any] | None:
    rows = collect_run(run_root)
    if not rows:
        return None
    agg = _aggregate(rows)
    out_json = run_root / "eval_summary_table.json"
    out_tsv = run_root / "eval_summary_table.tsv"
    atomic_write_json(out_json, {"run_root": str(run_root), "rows": rows, "aggregate": agg})
    write_tsv(out_tsv, rows)
    return {"run_root": str(run_root), "n_rows": len(rows), "aggregate": agg,
            "tsv": str(out_tsv), "json": str(out_json)}


def iter_run_roots(runs_root: Path) -> list[Path]:
    return sorted(p for p in runs_root.iterdir() if p.is_dir() and not p.name.startswith("_"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs-root", type=Path, required=True,
                    help="Parent directory containing per-run subdirectories.")
    ap.add_argument("--run", type=Path, default=None,
                    help="Process only this single run directory (overrides --runs-root scan).")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    targets = [args.run] if args.run is not None else iter_run_roots(args.runs_root)
    n_processed = 0
    for run_root in targets:
        if not run_root.is_dir():
            if not args.quiet:
                print(f"skip (not a dir): {run_root}", file=sys.stderr)
            continue
        result = process_run(run_root)
        if result is None:
            if not args.quiet:
                print(f"skip (no eval_summary.json): {run_root.name}", file=sys.stderr)
            continue
        n_processed += 1
        agg = result["aggregate"]
        if not args.quiet:
            ml = agg["mean_lift"]
            ml_s = f"{ml:+.2f}" if ml is not None else "NA"
            print(f"{run_root.name}: n={result['n_rows']:>3}  mean_lift={ml_s:>6}  "
                  f"+/0/-={agg['n_lift_positive']}/{agg['n_lift_zero']}/{agg['n_lift_negative']}")
    if not args.quiet:
        print(f"processed {n_processed} run(s)", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
