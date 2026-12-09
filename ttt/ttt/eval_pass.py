"""Post-TTT evaluation pass.

Design:
  - No separate pre-eval. Training already produced graded rollouts (in
    rollouts.jsonl); training-time metrics ("samples to first correct under
    online TTT", "n_correct out of training budget") are computed from that
    file.
  - Post-eval samples with the FINAL trained adapter, in batches of
    `eval_batch_size` for vLLM throughput, stopping as soon as a correct
    rollout is observed OR `max_samples` (e.g. 1024) is reached.

Outputs (per problem dir):
  post_eval.jsonl       up to max_samples post-TTT rollouts (or fewer if
                        first correct came earlier)
  eval_summary.json     train + post metrics + lift / newly_solved flags

Per local batch of `local_batch_size` problems:
  batches/batch_NNNN.json
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np

from ttt.sampling.grade import _grade_one
from ttt.utils.io import append_jsonl, atomic_write_json


def compute_training_metrics_from_rollouts(rollouts_file: Path) -> dict:
    """Read training rollouts.jsonl and compute online-TTT metrics.

    Rollouts must already have "grade" set by the runner. Order in the file
    is the order they were sampled (UC: iter*k+i; K8: step*k+i), so the first
    grade==1 entry is the first-correct-under-online-TTT.
    """
    if not rollouts_file.exists():
        return {
            "n_train_samples": 0,
            "first_correct_idx_train": None,
            "n_correct_train": 0,
            "solve_train": 0,
        }
    grades: list[int] = []
    with rollouts_file.open() as f:
        for line in f:
            r = json.loads(line)
            grades.append(int(r.get("grade", 0)))
    n = len(grades)
    fci = next((i + 1 for i, g in enumerate(grades) if g == 1), None)
    return {
        "n_train_samples": n,
        "first_correct_idx_train": fci,        # 1-indexed; None if never correct
        "n_correct_train": sum(grades),
        "solve_train": 1 if any(g == 1 for g in grades) else 0,
    }


def run_post_eval_adaptive(
    llm, SamplingParams, LoRARequest,
    prompt: str, gold_answer: str, pdir: Path,
    sampling_cfg: dict,
    max_samples: int, eval_batch_size: int, seed_base: int,
    adapter_dir: Optional[Path], lora_int_id: Optional[int],
    lora_name: str, tag: str = "post",
    dataset: Optional[str] = None,
    stop_token_ids: Optional[list] = None,
) -> dict:
    """Sample with the trained adapter until first-correct or max_samples.

    Sampling is done in batches of size eval_batch_size for vLLM throughput.
    As soon as any rollout in a batch grades correct, the loop exits — the
    "first_correct_idx" is that rollout's 1-indexed global position.
    """
    lora_req = None
    if adapter_dir is not None and lora_int_id is not None:
        lora_req = LoRARequest(
            lora_name=lora_name,
            lora_int_id=lora_int_id,
            lora_path=str(adapter_dir),
        )

    out_file = pdir / f"{tag}_eval.jsonl"

    n_done = 0
    first_correct_idx: Optional[int] = None
    n_correct = 0
    n_tokens_all: list[int] = []

    # Resume an interrupted post-eval: recover counters from any rollouts
    # already on disk instead of restarting from scratch. Seeds are a pure
    # function of rollout_idx, so continuing at n_done is bit-consistent.
    if out_file.exists():
        kept: list[str] = []
        for line in out_file.read_text().splitlines():
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except Exception:
                continue
            kept.append(line)
            idx = int(r.get("rollout_idx", n_done))
            n_done = max(n_done, idx + 1)
            n_tokens_all.append(int(r.get("n_tokens", 0)))
            if int(r.get("grade", 0)) == 1:
                n_correct += 1
                if first_correct_idx is None:
                    first_correct_idx = idx + 1
        # rewrite cleanly (drop any blank/corrupt trailing line)
        out_file.write_text("".join(l + "\n" for l in kept))
        if first_correct_idx is not None or n_done >= max_samples:
            return {
                "tag": tag,
                "n_samples_taken": n_done,
                "max_samples": max_samples,
                "first_correct_idx": first_correct_idx,
                "n_correct": n_correct,
                "solve": 1 if first_correct_idx is not None else 0,
                "mean_n_tokens": float(np.mean(n_tokens_all)) if n_tokens_all else 0.0,
            }

    while n_done < max_samples and first_correct_idx is None:
        batch_n = min(eval_batch_size, max_samples - n_done)
        params_list = [
            SamplingParams(
                n=1,
                temperature=sampling_cfg["temperature"],
                top_p=sampling_cfg["top_p"],
                top_k=sampling_cfg["top_k"],
                max_tokens=sampling_cfg["max_new_tokens"],
                seed=seed_base + n_done + i,
                stop_token_ids=stop_token_ids,
            )
            for i in range(batch_n)
        ]
        outputs = llm.generate(
            [prompt] * batch_n, params_list,
            use_tqdm=False, lora_request=lora_req,
        )
        for i, out in enumerate(outputs):
            o = out.outputs[0]
            grade = 1 if _grade_one(o.text, gold_answer, dataset=dataset) else 0
            n_tokens_all.append(len(o.token_ids))
            r = {
                "rollout_idx": n_done + i,
                "seed": seed_base + n_done + i,
                "text": o.text,
                "n_tokens": len(o.token_ids),
                "finish_reason": o.finish_reason,
                "grade": grade,
            }
            append_jsonl(out_file, r)
            if grade == 1:
                n_correct += 1
                if first_correct_idx is None:
                    first_correct_idx = n_done + i + 1
        n_done += batch_n

    return {
        "tag": tag,
        "n_samples_taken": n_done,
        "max_samples": max_samples,
        "first_correct_idx": first_correct_idx,    # 1-indexed; None if never
        "n_correct": n_correct,
        "solve": 1 if first_correct_idx is not None else 0,
        "mean_n_tokens": float(np.mean(n_tokens_all)) if n_tokens_all else 0.0,
    }


def write_per_problem_summary(
    pdir: Path, train: dict, post: dict, ttt_meta: dict,
    base: Optional[dict] = None,
) -> dict:
    """Write per-problem summary combining base, training-time and post-eval metrics.

    ``base`` is the optional base-model 4k-sampling record for this pid (same
    schema as ``ttt.sampling.grade`` output extended with ``first_correct_idx``
    and ``solve``). When provided, the summary includes a ``base`` block plus
    ``lift_vs_base`` and ``lift_post_vs_base``. The main TTT-quality signal is
    ``lift_vs_base`` (base FCI - train FCI): positive means online TTT found a
    correct rollout in FEWER samples than the base model did at the same iter
    index. ``post`` lift stays as a secondary reference.
    """
    summary = {
        "pid": pdir.name,
        "base": base,
        "train": train,
        "post": post,
        "ttt": ttt_meta,
        "newly_solved": int(post["solve"] == 1 and train["solve_train"] == 0),
        "regressed": int(post["solve"] == 0 and train["solve_train"] == 1),
    }
    fci_t = train["first_correct_idx_train"]
    fci_p = post["first_correct_idx"]
    fci_b = base.get("first_correct_idx") if base else None

    if fci_t is not None and fci_p is not None:
        summary["lift_first_correct_idx"] = fci_t - fci_p
    else:
        summary["lift_first_correct_idx"] = None

    if fci_b is not None and fci_t is not None:
        summary["lift_vs_base"] = fci_b - fci_t
    else:
        summary["lift_vs_base"] = None

    if fci_b is not None and fci_p is not None:
        summary["lift_post_vs_base"] = fci_b - fci_p
    else:
        summary["lift_post_vs_base"] = None

    atomic_write_json(pdir / "eval_summary.json", summary)
    return summary


def write_local_batch_summary(
    run_root: Path, batch_idx: int, summaries: list[dict],
) -> dict:
    if not summaries:
        return {}
    batch_dir = run_root / "batches"
    batch_dir.mkdir(parents=True, exist_ok=True)

    fci_train = [s["train"]["first_correct_idx_train"] for s in summaries]
    fci_post = [s["post"]["first_correct_idx"] for s in summaries]
    fci_base = [
        (s["base"] or {}).get("first_correct_idx") for s in summaries
    ]
    lifts_vs_base = [s.get("lift_vs_base") for s in summaries]
    lifts_post_vs_base = [s.get("lift_post_vs_base") for s in summaries]
    solved_train = [s["train"]["solve_train"] for s in summaries]
    solved_post = [s["post"]["solve"] for s in summaries]
    solved_base = [
        (s["base"] or {}).get("solve", 0) for s in summaries
    ]
    n_train = [s["train"]["n_train_samples"] for s in summaries]
    n_post = [s["post"]["n_samples_taken"] for s in summaries]

    def _mean_or_none(xs: list) -> Optional[float]:
        valid = [x for x in xs if x is not None]
        return float(np.mean(valid)) if valid else None

    agg = {
        "batch_idx": batch_idx,
        "problems": [s["pid"] for s in summaries],
        "n_problems": len(summaries),
        "solve_rate_base": float(np.mean(solved_base)) if any(
            (s["base"] is not None) for s in summaries
        ) else None,
        "solve_rate_train": float(np.mean(solved_train)),
        "solve_rate_post": float(np.mean(solved_post)),
        "n_newly_solved": sum(s["newly_solved"] for s in summaries),
        "n_regressed": sum(s["regressed"] for s in summaries),
        "mean_first_correct_idx_base_solved_only": _mean_or_none(fci_base),
        "mean_first_correct_idx_train_solved_only": _mean_or_none(fci_train),
        "mean_first_correct_idx_post_solved_only": _mean_or_none(fci_post),
        "mean_lift_vs_base": _mean_or_none(lifts_vs_base),
        "mean_lift_post_vs_base": _mean_or_none(lifts_post_vs_base),
        "n_with_lift_vs_base": sum(
            1 for x in lifts_vs_base if x is not None
        ),
        "n_unsolved_train": sum(1 for x in fci_train if x is None),
        "n_unsolved_post": sum(1 for x in fci_post if x is None),
        "mean_train_samples": float(np.mean(n_train)),
        "mean_post_samples": float(np.mean(n_post)),
    }
    atomic_write_json(batch_dir / f"batch_{batch_idx:04d}.json", agg)
    return agg


def write_run_eval_summary(run_root: Path) -> dict:
    """Aggregate every per-problem eval_summary.json under run_root.

    Walks each immediate subdirectory of run_root, loads its eval_summary.json
    if present, and writes a single run-level eval_summary.json containing
    per-pid {train.{first_correct_idx, solved}, post.{first_correct_idx,
    solved}, lift_first_correct_idx} plus aggregate solve rates.
    """
    per_problem: dict[str, dict] = {}
    for pdir in sorted(run_root.iterdir()):
        if not pdir.is_dir():
            continue
        f = pdir / "eval_summary.json"
        if not f.exists():
            continue
        s = json.loads(f.read_text())
        per_problem[s["pid"]] = {
            "base": {
                "first_correct_idx": (s.get("base") or {}).get("first_correct_idx"),
                "n_correct": (s.get("base") or {}).get("n_correct"),
                "n": (s.get("base") or {}).get("n"),
                "solved": int((s.get("base") or {}).get("solve", 0)),
            } if s.get("base") is not None else None,
            "train": {
                "first_correct_idx": s["train"]["first_correct_idx_train"],
                "solved": int(s["train"]["solve_train"]),
            },
            "post": {
                "first_correct_idx": s["post"]["first_correct_idx"],
                "solved": int(s["post"]["solve"]),
            },
            "lift_first_correct_idx": s["lift_first_correct_idx"],
            "lift_vs_base": s.get("lift_vs_base"),
            "lift_post_vs_base": s.get("lift_post_vs_base"),
            "newly_solved": int(s["newly_solved"]),
            "regressed": int(s["regressed"]),
        }

    n = len(per_problem)
    if n == 0:
        agg = {"n_problems": 0, "per_problem": {}}
        atomic_write_json(run_root / "eval_summary.json", agg)
        return agg

    solved_train = [v["train"]["solved"] for v in per_problem.values()]
    solved_post = [v["post"]["solved"] for v in per_problem.values()]
    solved_base = [
        v["base"]["solved"] for v in per_problem.values() if v["base"] is not None
    ]
    lifts = [v["lift_first_correct_idx"] for v in per_problem.values()
             if v["lift_first_correct_idx"] is not None]
    lifts_vs_base = [
        v["lift_vs_base"] for v in per_problem.values()
        if v["lift_vs_base"] is not None
    ]
    lifts_post_vs_base = [
        v["lift_post_vs_base"] for v in per_problem.values()
        if v["lift_post_vs_base"] is not None
    ]
    newly = sum(v["newly_solved"] for v in per_problem.values())
    regr = sum(v["regressed"] for v in per_problem.values())

    agg = {
        "n_problems": n,
        "solve_rate_base": (
            float(np.mean(solved_base)) if solved_base else None
        ),
        "solve_rate_train": float(np.mean(solved_train)),
        "solve_rate_post": float(np.mean(solved_post)),
        "n_solved_base": int(sum(solved_base)) if solved_base else None,
        "n_solved_train": int(sum(solved_train)),
        "n_solved_post": int(sum(solved_post)),
        "n_with_base": len(solved_base),
        "n_newly_solved": newly,
        "n_regressed": regr,
        "mean_lift_first_correct_idx": float(np.mean(lifts)) if lifts else None,
        "mean_lift_vs_base": (
            float(np.mean(lifts_vs_base)) if lifts_vs_base else None
        ),
        "mean_lift_post_vs_base": (
            float(np.mean(lifts_post_vs_base)) if lifts_post_vs_base else None
        ),
        "n_with_lift": len(lifts),
        "n_with_lift_vs_base": len(lifts_vs_base),
        "n_with_lift_post_vs_base": len(lifts_post_vs_base),
        "per_problem": per_problem,
    }
    atomic_write_json(run_root / "eval_summary.json", agg)
    return agg
