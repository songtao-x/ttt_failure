"""Diversity across 1024 rollouts per problem.

Metrics:
    - distinct-n: |unique n-grams| / |all n-grams|
    - self-BLEU (mean pairwise BLEU-4) — sampled pairs for cost
    - token-level Jaccard across rollouts
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from ttt.utils.io import atomic_write_json


def distinct_n(token_seqs: list[list[int]], n: int) -> float:
    total, unique = 0, set()
    for seq in token_seqs:
        for i in range(len(seq) - n + 1):
            total += 1
            unique.add(tuple(seq[i : i + n]))
    return len(unique) / max(1, total)


def ngram_counts(seq: list[int], n: int) -> Counter:
    return Counter(tuple(seq[i : i + n]) for i in range(len(seq) - n + 1))


def bleu_like(ref: list[int], hyp: list[int], n_max: int = 4) -> float:
    """Fast BLEU-ish: geometric mean of clipped n-gram precision, no brevity penalty."""
    import math as _m
    precisions = []
    for n in range(1, n_max + 1):
        ref_c = ngram_counts(ref, n)
        hyp_c = ngram_counts(hyp, n)
        if not hyp_c:
            return 0.0
        overlap = sum(min(hyp_c[g], ref_c.get(g, 0)) for g in hyp_c)
        total = sum(hyp_c.values())
        precisions.append(overlap / max(1, total))
    if any(p == 0 for p in precisions):
        return 0.0
    return _m.exp(sum(_m.log(p) for p in precisions) / len(precisions))


def problem_diversity(token_seqs: list[list[int]], pair_sample: int = 200) -> dict:
    d1 = distinct_n(token_seqs, 1)
    d2 = distinct_n(token_seqs, 2)
    d4 = distinct_n(token_seqs, 4)

    idxs = list(range(len(token_seqs)))
    rng = random.Random(0)
    pairs = [rng.sample(idxs, 2) for _ in range(min(pair_sample, len(idxs) * (len(idxs) - 1) // 2))]
    self_bleu = []
    for a, b in pairs:
        self_bleu.append(bleu_like(token_seqs[a], token_seqs[b]))
    return {
        "distinct_1": d1,
        "distinct_2": d2,
        "distinct_4": d4,
        "self_bleu_mean": float(np.mean(self_bleu)) if self_bleu else None,
        "self_bleu_std": float(np.std(self_bleu)) if self_bleu else None,
        "n_rollouts": len(token_seqs),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-root", required=True)
    ap.add_argument("--only-incorrect", action="store_true")
    ap.add_argument("--pair-sample", type=int, default=200)
    args = ap.parse_args()

    run_root = Path(args.run_root)
    out: dict[str, dict] = {}
    for pfile in run_root.rglob("problem.json"):
        pdir = pfile.parent
        # Read pid from problem.json — pdir.name only gives the leaf, which
        # mismatches grade-file lookups when the dataset's IDs contain "/".
        pid = json.loads(pfile.read_text())["id"]
        rf = pdir / "rollouts.jsonl"
        if not rf.exists():
            continue

        keep: set[int] | None = None
        if args.only_incorrect:
            gfile = run_root / "grades" / f"{pid}.json"
            if not gfile.exists():
                continue
            keep = set(json.loads(gfile.read_text()).get("incorrect_idx", []))

        token_seqs: list[list[int]] = []
        with rf.open() as f:
            for line in f:
                r = json.loads(line)
                if keep is not None and r["rollout_idx"] not in keep:
                    continue
                token_seqs.append(r["token_ids"])
        if not token_seqs:
            continue
        out[pid] = problem_diversity(token_seqs, pair_sample=args.pair_sample)

    atomic_write_json(run_root / "diversity.json", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
