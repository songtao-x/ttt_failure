"""Grade rollouts with math-verify, split into correct/incorrect, compute pass@K.

Expects the layout produced by vllm_rollout.py. Writes:

    runs/<run>/grades/<problem_id>.json
    runs/<run>/summary.json      # per-dataset aggregate + pass@K
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

from ttt.data.loaders import is_code_dataset
from ttt.sampling.grade_code import grade_code_one
from ttt.utils.io import atomic_write_json

REPO_ROOT = Path(__file__).resolve().parents[2]


def pass_at_k(n_correct: int, n: int, k: int) -> float:
    """Unbiased pass@K from (Chen et al., HumanEval)."""
    if n - n_correct < k:
        return 1.0
    # 1 - C(n-c,k)/C(n,k)
    return 1.0 - math.comb(n - n_correct, k) / math.comb(n, k)


def _normalize_math_gold(gold: str) -> str:
    """Strip MATH-500 idioms that confuse math_verify's parser.

    - "\\!" thin-spaces inside thousands separators (e.g. "11,\\! 111,\\! 100")
    - thousands commas, applied repeatedly for chains ("11,111,111,100" -> "11111111100")

    Without this, parse() reads commas as tuple separators and silently keeps
    only the last group (gold "11,\\!111,\\!100" parses to 100).
    """
    import re
    g = gold.replace("\\!", "")
    for _ in range(4):
        g = re.sub(r"(\d),\s*(\d{3})", r"\1\2", g)
    return g.strip()


def _boxed_contents(text: str) -> list[str]:
    """Brace-matched contents of every \\boxed{...} in text (in order)."""
    import re
    out = []
    for m in re.finditer(r"\\boxed\{", text):
        i = m.end()
        depth, j = 1, i
        while j < len(text) and depth:
            depth += (text[j] == "{") - (text[j] == "}")
            j += 1
        out.append(text[i:j - 1])
    return out


def _lenient_norm(s: str) -> str:
    s = s.strip().strip("$")
    for tok in ("\\%", "%", "\\left", "\\right", "\\ ", "\\,", "\\!"):
        s = s.replace(tok, "")
    return s.replace("\\dfrac", "\\frac").replace(" ", "").rstrip(".").strip()


def _split_top(s: str) -> list[str]:
    """Split on commas at bracket/brace/paren depth 0."""
    parts, depth, cur = [], 0, []
    for ch in s:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    parts.append("".join(cur))
    return [p for p in (p.strip() for p in parts) if p]


def _grade_math_lenient(pred_text: str, gold: str) -> bool:
    """Fallback for gold formats math_verify mishandles (2026-07 audit):
    percent answers (gold "$8 \\%$" vs \\boxed{8\\%} graded wrong), tuple-set
    answers ("(1,1006),(3,331),(11,31)"), and multi-part answers
    ("$\\sqrt{2}-1$,$\\frac{3-\\sqrt{2}}{7}$"). Zerocor pids 2276/2341/2460/
    2336 were fake-hard purely due to these (base actually solves >=98%).

    Conservative: EVERY top-level comma part of the gold must match some
    pred element; single-part golds match only against the LAST \\boxed
    (mirroring math_verify's primary semantics).
    """
    boxed = [_lenient_norm(b) for b in _boxed_contents(pred_text)]
    boxed = [b for b in boxed if b]
    if not boxed:
        return False
    # _normalize_math_gold first: strips thousands separators so golds like
    # "11,\!111,\!100" (math_500) don't get mis-split into 3 "parts".
    gold_parts = _split_top(_lenient_norm(_normalize_math_gold(gold)))
    if not gold_parts:
        return False

    def eq(g: str, e: str) -> bool:
        if g == e:
            return True
        try:
            from math_verify import parse, verify
            gp = parse(r"\boxed{" + g + "}")
            ep = parse(r"\boxed{" + e + "}")
            return bool(gp) and bool(ep) and bool(verify(gp, ep))
        except Exception:
            return False

    def exact_match(elems: list[str]) -> bool:
        # Bijection required: same count, each gold part consumes a distinct
        # element. "All parts present" alone accepts SUPERSETS — e.g. gold
        # {8,32,44,68,80} was matched by a wrong answer enumerating
        # {8,20,32,44,56,68,80,92} (2453 audit, 2026-07).
        if len(elems) != len(gold_parts):
            return False
        avail = list(elems)
        for g in gold_parts:
            hit = next((i for i, e in enumerate(avail) if eq(g, e)), None)
            if hit is None:
                return False
            avail.pop(hit)
        return True

    if len(gold_parts) == 1:
        b = boxed[-1]
        return eq(gold_parts[0], b) or exact_match(_split_top(b))

    # multi-part gold: either one boxed whose top-level elements match
    # exactly, or the last k boxed taken as one element each.
    for b in boxed:
        if exact_match(_split_top(b)):
            return True
    k = len(gold_parts)
    return len(boxed) >= k and exact_match(boxed[-k:])


def _grade_one(pred_text: str, gold: str, dataset: str | None = None) -> bool:
    """Grade one rollout.

    Math datasets: math_verify on the gold answer string, plus a lenient
    normalization fallback for percent / tuple-set / multi-part golds.
    Code datasets: subprocess execution against test cases (gold is JSON).
    Dispatches on the ``dataset`` arg when provided; otherwise treats as math.
    """
    if dataset is not None and is_code_dataset(dataset):
        return grade_code_one(pred_text, gold, dataset)
    try:
        from math_verify import parse, verify
    except Exception as e:
        raise RuntimeError(
            "math_verify not installed. `pip install math-verify`."
        ) from e
    try:
        # math_verify only treats input as math if it sees \boxed{} or $...$;
        # bare LaTeX golds like "\sqrt{5}" or "7\pi" parse to [] or to a stripped
        # value (e.g. "7\pi" -> 7). Always wrap gold to force math context.
        gold_parsed = parse(r"\boxed{" + _normalize_math_gold(gold) + "}")
        if not gold_parsed:
            raise ValueError("gold parse empty after normalization")
        if bool(verify(gold_parsed, parse(pred_text))):
            return True
    except Exception:
        # legacy fallback: exact-string match on last \boxed{...} or last number
        import re
        m = re.findall(r"\\boxed\{([^}]+)\}", pred_text)
        pred = (m[-1] if m else pred_text).strip()
        if pred.strip() == gold.strip():
            return True
    return _grade_math_lenient(pred_text, gold)


def grade_problem(pdir: Path) -> dict:
    prob = json.loads((pdir / "problem.json").read_text())
    gold = prob["gold_answer"]
    dataset = prob.get("dataset")
    rollouts_file = pdir / "rollouts.jsonl"
    if not rollouts_file.exists():
        return {"id": prob["id"], "n": 0, "n_correct": 0, "correct_idx": [], "incorrect_idx": []}

    correct_idx: list[int] = []
    incorrect_idx: list[int] = []
    with rollouts_file.open() as f:
        for line in f:
            r = json.loads(line)
            is_correct = _grade_one(r["text"], gold, dataset=dataset)
            (correct_idx if is_correct else incorrect_idx).append(r["rollout_idx"])

    return {
        "id": prob["id"],
        "n": len(correct_idx) + len(incorrect_idx),
        "n_correct": len(correct_idx),
        "correct_idx": correct_idx,
        "incorrect_idx": incorrect_idx,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-root", required=True, help="runs/<run_name>")
    ap.add_argument("--k-values", nargs="+", type=int,
                    default=[1, 4, 16, 64, 256, 1024])
    args = ap.parse_args()

    run_root = Path(args.run_root)
    grades_dir = run_root / "grades"
    grades_dir.mkdir(parents=True, exist_ok=True)

    per_problem: list[dict] = []
    for meta_file in run_root.rglob("problem.json"):
        pdir = meta_file.parent
        grade = grade_problem(pdir)
        atomic_write_json(grades_dir / f"{grade['id']}.json", grade)
        per_problem.append(grade)

    summary: dict = {
        "num_problems": len(per_problem),
        "pass_at_k": {},
        "per_problem_n": [p["n"] for p in per_problem],
    }
    for k in args.k_values:
        vals = [pass_at_k(p["n_correct"], p["n"], k) for p in per_problem if p["n"] >= k]
        summary["pass_at_k"][str(k)] = {
            "num_problems_eligible": len(vals),
            "mean": (sum(vals) / len(vals)) if vals else None,
        }
    atomic_write_json(run_root / "summary.json", summary)

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
