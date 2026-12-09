"""Load Countdown cases and require agreement between the two verifiers."""

import json
from pathlib import PurePath

from ttt.utils.degradation import iteration_degraded as text_guard

from .countdown_rules import grade_response
from .independent_verifier import response_check


def load_problems(payload: bytes) -> list[dict]:
    problems = []
    seen = set()
    for line in payload.splitlines():
        if not line.strip():
            continue
        case = json.loads(line)
        pid = case["id"]
        if not isinstance(pid, str) or PurePath(pid).name != pid or pid in {"", ".", ".."}:
            raise ValueError("Countdown IDs must be single path components")
        if pid in seen:
            raise ValueError(f"Duplicate Countdown problem ID {pid!r}")
        seen.add(pid)
        problems.append({
            "id": pid,
            "problem": case["prompt"],
            "gold_answer": json.dumps({"nums": case["nums"], "target": case["target"]}),
            "dataset": "countdown_hard",
            **({"prompt_token_ids": case["prompt_token_ids"]} if "prompt_token_ids" in case else {}),
        })
    return problems


def grade_one(text, gold, *, dataset):
    if dataset != "countdown_hard":
        raise ValueError(dataset)
    problem = json.loads(gold)
    result = grade_response(text, problem["nums"], problem["target"])["correct"]
    independent = response_check(text, problem["nums"], problem["target"])["correct"]
    if result != independent:
        raise RuntimeError("Independent Countdown verifiers disagree")
    return result


def iteration_degraded(texts, *, rollout_n_tokens=None):
    return text_guard(texts, rollout_n_tokens=rollout_n_tokens,
                      min_n_tokens=0, min_len=1, min_ok_ratio=.9, threshold=3)
