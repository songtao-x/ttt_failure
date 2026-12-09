"""Privileged-context construction for OPSD (arXiv:2607.05184).

In privileged-context on-policy self-distillation a single checkpoint plays
both roles: the teacher sees `x + c` where `c` is privileged information the
student never gets, and supervises the student's own on-policy rollout at the
token level. This module builds `c` from what this project actually stores in
`problem.json`, which is only `problem` + `gold_answer` -- there are NO
reference solution traces anywhere in the run tree.

That limitation is a feature here. The paper finds the damage from privileged
OPSD scales with how much context the teacher gets: "final-answer-only context
causes milder damage, while full-solution context causes substantially more."
Answer-only is therefore both (a) the only variant implementable from this
project's data and (b) the well-behaved one, which makes it a fair baseline
rather than a strawman.

Per-domain `c`:
  * math (olympiad_bench, aime_*, math_500, ...) -- `gold_answer` is a short
    LaTeX final answer, used verbatim.
  * code (codeforces, livecodebench_*) -- `gold_answer` is a JSON blob
    {"kind", "test_cases", "rating", "tags", "time_limit"}, i.e. the grader's
    hidden tests, not an "answer". The paper explicitly admits environmental
    feedback as privileged information, so we expose a few example test cases
    plus the problem tags. THIS MUST BE TRUNCATED: on the codeforces zerocor
    hard set `gold_answer` ranges from 149 chars (1002_B3) to 1.9 MB (1347_E),
    and pasting the large ones verbatim would blow past max_model_len and
    silently truncate the *problem* instead.
"""

from __future__ import annotations

import json

CODE_DATASETS = ("codeforces", "livecodebench", "humaneval", "mbpp")

# Rendered as an extra user-turn suffix inside the existing chat template,
# immediately before the assistant turn. Keeping it inside the user turn (as
# opposed to a new system message) means the teacher prompt differs from the
# student prompt by a contiguous inserted span, which keeps the completion
# tokens byte-identical between the two prompts.
MATH_PRIV_TEMPLATE = (
    "\n\nHint (for your reference only): the correct final answer is "
    "{answer}."
)

CODE_PRIV_TEMPLATE = (
    "\n\nHint (for your reference only): this problem is categorised as "
    "{tags}. Your solution must satisfy these example tests:\n{tests}"
)


def is_code_dataset(dataset: str) -> bool:
    d = (dataset or "").lower()
    return any(d.startswith(c) for c in CODE_DATASETS)


def _truncate(s: str, budget: int) -> str:
    s = str(s)
    if len(s) <= budget:
        return s
    return s[:budget] + f"... [{len(s) - budget} chars elided]"


def build_privileged_suffix(
    problem: dict,
    dataset: str,
    *,
    max_test_cases: int = 3,
    max_chars_per_field: int = 300,
    max_total_chars: int = 2000,
) -> str:
    """Return the privileged span `c` to splice into the teacher prompt.

    Returns "" when no usable privileged information exists, in which case the
    caller degenerates to vanilla (non-privileged) on-policy self-distillation
    for that problem -- which is still a valid, and per the paper *better
    behaved*, baseline. Never raises: a malformed gold_answer must not kill a
    12-hour array job.
    """
    gold = problem.get("gold_answer")
    if gold is None:
        return ""

    if not is_code_dataset(dataset):
        answer = _truncate(str(gold).strip(), max_chars_per_field)
        if not answer:
            return ""
        return MATH_PRIV_TEMPLATE.format(answer=answer)

    # --- code: parse the grader blob, expose a few examples + tags ---
    try:
        blob = json.loads(gold) if isinstance(gold, str) else gold
    except (json.JSONDecodeError, TypeError, ValueError):
        return ""
    if not isinstance(blob, dict):
        return ""

    tags = blob.get("tags") or []
    if isinstance(tags, str):
        tags = [tags]
    tags_str = ", ".join(str(t) for t in tags[:8]) if tags else "unspecified"

    cases = blob.get("test_cases") or []
    if not isinstance(cases, list):
        cases = []
    rendered: list[str] = []
    for i, tc in enumerate(cases[:max_test_cases]):
        if not isinstance(tc, dict):
            continue
        inp = _truncate(tc.get("input", ""), max_chars_per_field)
        outp = _truncate(tc.get("output", ""), max_chars_per_field)
        rendered.append(
            f"Example {i + 1}:\nInput:\n{inp}\nExpected output:\n{outp}"
        )

    if not rendered and not tags:
        return ""
    tests_str = "\n".join(rendered) if rendered else "(none available)"
    suffix = CODE_PRIV_TEMPLATE.format(tags=tags_str, tests=tests_str)
    # Hard ceiling: even 3 truncated cases can be large for interactive or
    # multi-line-heavy problems.
    return _truncate(suffix, max_total_chars)


def splice_privileged_prompt(prompt: str, suffix: str) -> str:
    """Insert `suffix` at the end of the user turn of an already-formatted prompt.

    The prompts stored in problem.json are fully rendered chat strings ending
    in "<|im_end|>\\n<|im_start|>assistant\\n" (see data/loaders.py). We insert
    before the FINAL "<|im_end|>" so the hint lands inside the user message
    rather than after the assistant header -- otherwise the model would read it
    as the start of its own reply and simply copy the answer out.

    Falls back to plain concatenation for raw (non-chat) prompts, which have no
    <|im_end|> marker.
    """
    if not suffix:
        return prompt
    marker = "<|im_end|>\n<|im_start|>assistant\n"
    idx = prompt.rfind(marker)
    if idx == -1:
        return prompt + suffix
    return prompt[:idx] + suffix + prompt[idx:]
