"""Aggregate analysis outputs into a single report JSON + simple plots."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from ttt.utils.io import atomic_write_json


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-root", required=True)
    ap.add_argument("--plots", action="store_true")
    args = ap.parse_args()

    run_root = Path(args.run_root)
    report: dict = {
        "run_root": str(run_root),
        "summary": json.loads((run_root / "summary.json").read_text())
            if (run_root / "summary.json").exists() else None,
        "entropy_summary": json.loads((run_root / "entropy" / "summary.json").read_text())
            if (run_root / "entropy" / "summary.json").exists() else None,
        "change_point_summary": json.loads((run_root / "change_points" / "summary.json").read_text())
            if (run_root / "change_points" / "summary.json").exists() else None,
        "diversity": json.loads((run_root / "diversity.json").read_text())
            if (run_root / "diversity.json").exists() else None,
    }
    atomic_write_json(run_root / "report.json", report)

    if args.plots:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plots_dir = run_root / "plots"
        plots_dir.mkdir(parents=True, exist_ok=True)

        # pooled entropy-vs-position, incorrect rollouts only
        ent_dir = run_root / "entropy"
        if ent_dir.exists():
            by_pos: dict[int, list[float]] = {}
            for npz in ent_dir.glob("*__*.npz"):
                data = np.load(npz)
                for i, v in enumerate(data["H_high"]):
                    by_pos.setdefault(i, []).append(float(v))
            if by_pos:
                xs = sorted(by_pos)
                means = [float(np.mean(by_pos[x])) for x in xs]
                fig, ax = plt.subplots(figsize=(8, 4))
                ax.plot(xs, means)
                ax.set_xlabel("token index")
                ax.set_ylabel("mean H_t (upper bound, nats)")
                ax.set_title("Entropy vs length (pooled)")
                fig.tight_layout()
                fig.savefig(plots_dir / "entropy_vs_length.png", dpi=120)
                plt.close(fig)

    return 0


if __name__ == "__main__":
    sys.exit(main())
