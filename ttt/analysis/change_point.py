"""Detect the 'confident drop-down point' t* in a failed rollout's entropy curve.

Hypothesis: at t*, entropy collapses because the model commits to an (incorrect)
final trajectory. Tokens after t* are the mask region for the NL objective.

Algorithm:
    - Smooth H_t with a rolling-mean window W.
    - Compute z-score of change Δ_t = smoothed(t) - smoothed(t - W).
    - t* = first index where Δ_t < z_threshold (default -2.0) AND smoothed
      H stays below its pre-drop baseline for ≥ W tokens after.
    - Fallback: argmin of smoothed H.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from ttt.utils.io import atomic_write_json


def detect_tstar(
    H: np.ndarray,
    window: int = 32,
    z_threshold: float = -2.0,
) -> dict:
    n = len(H)
    if n < 2 * window:
        # too short to detect; mask nothing
        return {"t_star": n, "method": "too_short", "drop_z": 0.0}

    # rolling mean
    kernel = np.ones(window) / window
    smoothed = np.convolve(H, kernel, mode="same")
    # first-difference over window
    delta = np.full_like(smoothed, fill_value=0.0)
    delta[window:] = smoothed[window:] - smoothed[:-window]
    # z-score of delta
    mu, sigma = float(delta.mean()), float(delta.std() + 1e-8)
    z = (delta - mu) / sigma

    candidates = np.where(z < z_threshold)[0]
    if len(candidates) == 0:
        t_star = int(np.argmin(smoothed))
        return {"t_star": t_star, "method": "argmin_fallback", "drop_z": float(z.min())}

    # pick earliest candidate that stays low for at least `window` tokens after
    for t in candidates:
        tail = smoothed[t : t + window]
        if len(tail) and tail.mean() < smoothed[: max(1, t)].mean():
            return {"t_star": int(t), "method": "z_threshold", "drop_z": float(z[t])}

    t = int(candidates[0])
    return {"t_star": t, "method": "z_threshold_first", "drop_z": float(z[t])}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-root", required=True)
    ap.add_argument("--window", type=int, default=32)
    ap.add_argument("--z-threshold", type=float, default=-2.0)
    args = ap.parse_args()

    run_root = Path(args.run_root)
    ent_dir = run_root / "entropy"
    out_dir = run_root / "change_points"
    out_dir.mkdir(parents=True, exist_ok=True)

    per_rollout: list[dict] = []
    # rglob to pick up nested pids (e.g. math_500's "test/algebra/1234.json").
    for npz_path in ent_dir.rglob("*.npz"):
        if "__" not in npz_path.name:
            continue
        rel_no_ext = str(npz_path.relative_to(ent_dir).with_suffix(""))
        pid, roll_idx = rel_no_ext.rsplit("__", 1)
        data = np.load(npz_path)
        H = data["H_high"]
        res = detect_tstar(H, window=args.window, z_threshold=args.z_threshold)
        res.update({"problem_id": pid, "rollout_idx": int(roll_idx), "length": int(len(H))})
        per_rollout.append(res)

    atomic_write_json(out_dir / "rollouts.json", per_rollout)

    # per-problem summary
    by_pid: dict[str, list[dict]] = {}
    for r in per_rollout:
        by_pid.setdefault(r["problem_id"], []).append(r)
    summary = {
        pid: {
            "n_rollouts": len(rs),
            "mean_tstar": float(np.mean([r["t_star"] for r in rs])),
            "mean_length": float(np.mean([r["length"] for r in rs])),
            "frac_fallback": float(np.mean([r["method"] == "argmin_fallback" for r in rs])),
        }
        for pid, rs in by_pid.items()
    }
    atomic_write_json(out_dir / "summary.json", summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
