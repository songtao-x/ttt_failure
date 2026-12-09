"""Answer diversity: base (iter-0) vs TTT-trained (late-iter), Olympiad.

For each problem we bucket rollouts by TTT iter and read the final boxed answer
of each rollout. "base" = iter 0 (untrained policy inside the tune run); "ttt" =
the last `--late-iters` iters reached for that problem. Per bucket we measure how
spread-out the *answer distribution* is:

    n_with_ans      : rollouts that produced a parseable answer
    n_unique        : distinct answer strings
    distinct_ratio  : n_unique / n_with_ans  (sample-size sensitive)
    H_ans           : Shannon entropy of the answer histogram (nats)
    eff_n           : exp(H_ans) = effective number of distinct answers
    top_share       : fraction on the single most common answer (mode collapse)

Raw counts and distinct_ratio are biased by N (more samples -> more chances to
see new answers), and the two buckets rarely have equal N. So every metric is
*also* reported on a matched sub-sample: both buckets are randomly down-sampled
to min(N_base, N_ttt) tokens, repeated `--matched-trials` times and averaged.
That matched column is the apples-to-apples diversity comparison.

Optionally `--base-run` folds in an external (e.g. 8k) base run as a robustness
check, pooled per problem and matched-sampled the same way.

CPU only. Reads rollouts.jsonl text fields; no model load.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from ttt.utils.io import atomic_write_json


# --- balanced \boxed{...} extractor (matches analyze_ttt_rollouts.py) ---
def extract_answer(text: str | None) -> str | None:
    if not text:
        return None
    last = None
    i = 0
    while True:
        m = re.search(r"\\boxed\{", text[i:])
        if not m:
            break
        start = i + m.end()
        depth = 1
        j = start
        while j < len(text) and depth > 0:
            if text[j] == "{":
                depth += 1
            elif text[j] == "}":
                depth -= 1
            j += 1
        if depth == 0:
            last = text[start : j - 1]
        i = j
    if last is not None:
        return last.strip()
    m = re.search(r"(?:Final\s+)?Answer\s*[:=]\s*(.+?)(?:\n|$)", text)
    return m.group(1).strip() if m else None


def hist_entropy(counts: list[int]) -> float:
    """Shannon entropy (nats) of a histogram given its bucket counts."""
    total = sum(counts)
    if total <= 0:
        return 0.0
    h = 0.0
    for c in counts:
        if c <= 0:
            continue
        p = c / total
        h -= p * math.log(p)
    return h


def diversity_metrics(answers: list[str]) -> dict:
    """Full-sample diversity metrics for a list of answer strings."""
    n = len(answers)
    if n == 0:
        return {"n_with_ans": 0, "n_unique": 0, "distinct_ratio": None,
                "H_ans": None, "eff_n": None, "top_share": None}
    hist = Counter(answers)
    counts = list(hist.values())
    h = hist_entropy(counts)
    return {
        "n_with_ans": n,
        "n_unique": len(hist),
        "distinct_ratio": len(hist) / n,
        "H_ans": h,
        "eff_n": math.exp(h),
        "top_share": max(counts) / n,
    }


def matched_metrics(answers: list[str], sample_n: int, trials: int, seed: int) -> dict:
    """Mean diversity metrics over `trials` random down-samples to `sample_n`."""
    if sample_n <= 0 or len(answers) < sample_n:
        # not enough data to match: fall back to full sample (one trial)
        m = diversity_metrics(answers)
        return {f"m_{k}": v for k, v in m.items()}
    rng = random.Random(seed)
    acc: dict[str, list[float]] = defaultdict(list)
    for _ in range(trials):
        sub = rng.sample(answers, sample_n)
        m = diversity_metrics(sub)
        for k, v in m.items():
            if v is not None:
                acc[k].append(float(v))
    return {f"m_{k}": (float(np.mean(v)) if v else None) for k, v in acc.items()}


def _iter_answers(pdir: Path) -> dict[int, list[str]]:
    """pid dir -> {iter: [answers...]} (only rollouts with a parseable answer)."""
    rf = pdir / "rollouts.jsonl"
    by_iter: dict[int, list[str]] = defaultdict(list)
    if not rf.exists():
        return by_iter
    with rf.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except Exception:
                continue
            it = int(r.get("iter", -1))
            if it < 0:
                continue
            a = extract_answer(r.get("text"))
            if a is not None:
                by_iter[it].append(a)
    return by_iter


def _external_base_answers(base_run: Path, pid: str) -> list[str]:
    """Pool every parseable answer from an external base run for one pid."""
    # base runs are hash-sharded as <run>/<pid[:2]>/<pid>/rollouts.jsonl
    rf = base_run / pid[:2] / pid / "rollouts.jsonl"
    if not rf.exists():
        rf = base_run / pid / "rollouts.jsonl"
    out: list[str] = []
    if not rf.exists():
        return out
    with rf.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except Exception:
                continue
            a = extract_answer(r.get("text"))
            if a is not None:
                out.append(a)
    return out


def analyze_run(run_root: Path, late_iters: int, trials: int, seed: int,
                base_run: Path | None) -> dict:
    pdirs = sorted(d for d in run_root.iterdir()
                   if d.is_dir() and not d.name.startswith(".")
                   and (d / "rollouts.jsonl").exists())
    per_problem = []
    for pdir in pdirs:
        by_iter = _iter_answers(pdir)
        if 0 not in by_iter:
            continue
        max_iter = max(by_iter)
        base_ans = by_iter[0]
        late_keys = [it for it in by_iter if it > max_iter - late_iters]
        ttt_ans = [a for it in late_keys for a in by_iter[it]]
        if not base_ans or not ttt_ans:
            continue
        match_n = min(len(base_ans), len(ttt_ans))
        row = {
            "pid": pdir.name,
            "max_iter": max_iter,
            "base": {**diversity_metrics(base_ans),
                     **matched_metrics(base_ans, match_n, trials, seed)},
            "ttt": {**diversity_metrics(ttt_ans),
                    **matched_metrics(ttt_ans, match_n, trials, seed)},
            "match_n": match_n,
        }
        if base_run is not None:
            ext = _external_base_answers(base_run, pdir.name)
            if ext:
                ext_n = min(len(ext), match_n) if match_n else len(ext)
                row["base8k"] = {**diversity_metrics(ext),
                                 **matched_metrics(ext, ext_n, trials, seed)}
        per_problem.append(row)
    return {"run": run_root.name, "n_problems": len(per_problem),
            "per_problem": per_problem}


def _agg(per_problem: list[dict], bucket: str, key: str) -> float | None:
    vals = [p[bucket][key] for p in per_problem
            if bucket in p and p[bucket].get(key) is not None]
    return float(np.mean(vals)) if vals else None


def _fmt(v, d=3):
    return f"{v:.{d}f}" if isinstance(v, (int, float)) else "n/a"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True,
                    help="tune__* run roots (each has <pid>/rollouts.jsonl)")
    ap.add_argument("--out", required=True, help="output dir")
    ap.add_argument("--late-iters", type=int, default=1,
                    help="pool the last N iters as the 'ttt' bucket")
    ap.add_argument("--matched-trials", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--base-run", default=None,
                    help="optional external base run root (robustness check)")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    base_run = Path(args.base_run) if args.base_run else None

    results = []
    md = ["# Answer diversity: base (iter-0) vs TTT (late-iter)", "",
          f"late-iters pooled for TTT bucket: {args.late_iters}; "
          f"matched sub-sample trials: {args.matched_trials}", "",
          "Matched columns (m_*) down-sample both buckets to equal N "
          "per problem, averaged over trials — that is the fair comparison.", "",
          "| run | n_prob | bucket | eff_n (full) | eff_n (matched) | "
          "H_ans (matched) | distinct (matched) | top_share (matched) |",
          "|" + "|".join(["---"] * 8) + "|"]

    for r in args.runs:
        rp = Path(r)
        if not rp.exists():
            print(f"[skip] {r} missing", file=sys.stderr)
            continue
        print(f"[run] {rp.name}", flush=True)
        res = analyze_run(rp, args.late_iters, args.matched_trials, args.seed, base_run)
        results.append(res)
        pp = res["per_problem"]
        buckets = ["base", "ttt"] + (["base8k"] if base_run else [])
        for b in buckets:
            md.append(
                f"| {rp.name[:40]} | {res['n_problems']} | {b} | "
                f"{_fmt(_agg(pp, b, 'eff_n'))} | {_fmt(_agg(pp, b, 'm_eff_n'))} | "
                f"{_fmt(_agg(pp, b, 'm_H_ans'))} | {_fmt(_agg(pp, b, 'm_distinct_ratio'))} | "
                f"{_fmt(_agg(pp, b, 'm_top_share'))} |")
        # console delta
        be, te = _agg(pp, "base", "m_eff_n"), _agg(pp, "ttt", "m_eff_n")
        print(f"   matched eff_n  base={_fmt(be)} -> ttt={_fmt(te)}"
              + (f"  (Δ={te-be:+.3f})" if (be and te) else ""), flush=True)

    atomic_write_json(out_dir / "answer_diversity.json", results)
    (out_dir / "answer_diversity.md").write_text("\n".join(md) + "\n")
    print(f"[done] wrote {out_dir/'answer_diversity.json'} and .md", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
