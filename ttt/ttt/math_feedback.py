"""Self-generated math feedback for the SDPO math baseline.

The code SDPO baseline gets rich feedback from an executable judge. Math tasks
in this project only expose a scalar verifier result, so this module asks the
current model to act as a lightweight judge over its own rollout. The generated
critique is then used as the `f` context for SDPO's self-teacher.

No gold answer or reference solution is included in the feedback prompt. The
optional checker verdict is the same one-bit signal already used by the
until-correct loop to decide whether a rollout is trainable.

BINARY MODE (`feedback_mode="binary"`, added 2026-08-25) is the math twin of the
code ablation in `code_feedback.py`: `f` collapses to the bare verdict, i.e. the
same single bit vanilla TTT already trains on, delivered through SDPO's
machinery. It answers "is SDPO's lift the CONTENT of the self-critique, or just
the act of re-prompting a stopgrad teacher with a longer context?"

Three properties to state when reporting it, all mirroring the code arm:
  * The critique is STILL GENERATED and still logged (`feedback_*` fields,
    `feedback_mode`), it is simply not rendered into `f`. That keeps the
    per-iteration GPU cost matched between the arms, so neither buys extra
    iterations inside the same 12h walltime -- the arms differ in the
    information the teacher sees, not in how far they get.
  * `f` is CONSTANT. The until-correct loop trains only on failed rollouts, so
    the "correct" branch is dead code here.
  * The loss is still nonzero: the teacher prompt carries the feedback suffix
    while the student's does not, so the two distributions differ by context
    even when the suffix says nothing.
"""

from __future__ import annotations

import re
from typing import Callable

from ttt.data.loaders import apply_prompt_format


MATH_SELF_FEEDBACK_TEMPLATE = """You are reviewing a proposed solution to a math problem.

Problem:
{problem}

Proposed response:
{response}

{checker_verdict}
Based only on the problem and proposed response, evaluate the response as a judge.
Check whether the final answer follows from the reasoning. Identify the first
likely mathematical mistake, missing condition, or unsupported leap. Keep the
feedback concise and actionable. Do not write a complete correct solution. Do
not guess hidden answers.

Respond exactly in this format:
Verdict: {verdict_options}
Feedback: <2-6 concise sentences>"""

_CHAT_MARK_RE = re.compile(r"<\|im_(?:start|end)\|>")

# The whole of `f` in binary mode. Phrased as the code arm's BINARY_FEEDBACK
# with "program" -> "solution", so the two datasets' binary arms carry the same
# information in the same shape and stay comparable; it is deliberately NOT the
# rich path's UNCERTAIN fallback, because the one bit the until-correct loop
# actually holds is "this rollout was graded wrong", not "unknown".
BINARY_FEEDBACK = "Verdict: WRONG ANSWER. Your solution did not solve the problem."

FEEDBACK_MODES = ("rich", "binary")


def _truncate_middle(text: str, max_chars: int) -> str:
    """Cap long text while preserving both setup and final-answer tail."""
    text = str(text)
    if max_chars <= 0:
        return ""
    if len(text) <= max_chars:
        return text
    marker = f"\n... [{len(text) - max_chars} chars elided] ...\n"
    if max_chars <= len(marker) + 8:
        return text[-max_chars:]
    keep = max_chars - len(marker)
    head = keep // 2
    tail = keep - head
    return text[:head] + marker + text[-tail:]


def _truncate_head(text: str, max_chars: int) -> str:
    text = str(text)
    if max_chars <= 0:
        return ""
    if len(text) <= max_chars:
        return text
    return text[:max_chars]


def build_math_self_feedback_instruction(
    problem: str,
    response: str,
    *,
    include_checker_verdict: bool = True,
    max_problem_chars: int = 6000,
    max_response_chars: int = 8000,
) -> str:
    """Return the raw user instruction for the self-feedback generation call."""
    checker_verdict = ""
    verdict_options = "CORRECT, INCORRECT, or UNCERTAIN"
    if include_checker_verdict:
        checker_verdict = (
            "The answer checker marked this response incorrect.\n\n"
        )
        verdict_options = "INCORRECT or UNCERTAIN"
    return MATH_SELF_FEEDBACK_TEMPLATE.format(
        problem=_truncate_middle(problem, max_problem_chars).strip(),
        response=_truncate_middle(response, max_response_chars).strip(),
        checker_verdict=checker_verdict,
        verdict_options=verdict_options,
    )


def build_math_self_feedback_prompt(
    problem: str,
    response: str,
    *,
    prompt_format: str | None,
    formatter: Callable[..., str] = apply_prompt_format,
    include_checker_verdict: bool = True,
    max_problem_chars: int = 6000,
    max_response_chars: int = 8000,
) -> str:
    """Build the model-facing feedback prompt in the requested chat format."""
    instruction = build_math_self_feedback_instruction(
        problem,
        response,
        include_checker_verdict=include_checker_verdict,
        max_problem_chars=max_problem_chars,
        max_response_chars=max_response_chars,
    )
    # This is a judge prompt, not a math-solving prompt. The code-template branch
    # is the project-local "plain chat wrapper" and does not append a boxed-answer
    # instruction to the user turn.
    return formatter(instruction, prompt_format, is_code=True)


def sanitize_math_self_feedback(
    text: str,
    *,
    max_total_chars: int = 1500,
) -> str:
    """Clean and cap one generated critique before it becomes SDPO feedback."""
    cleaned = _CHAT_MARK_RE.sub("", str(text or "")).strip()
    if not cleaned:
        cleaned = (
            "Verdict: UNCERTAIN. Feedback: The self-judge did not return "
            "usable feedback; re-check the reasoning and final answer."
        )
    return _truncate_head(cleaned, max_total_chars).strip()


def generate_math_self_feedback(
    llm,
    SamplingParams,
    raw_problem: str,
    responses: list[str],
    *,
    prompt_format: str | None,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int,
    seed_base: int,
    include_checker_verdict: bool,
    max_problem_chars: int,
    max_response_chars: int,
    max_feedback_chars: int,
    stop_token_ids=None,
    lora_request=None,
    feedback_mode: str = "rich",
) -> tuple[list[str], list[dict]]:
    """Generate one self-feedback string per rollout response.

    ``feedback_mode="binary"`` still runs the generation (cost parity, see the
    module docstring) but replaces every rendered critique with
    ``BINARY_FEEDBACK``. The generated text's stats stay in the returned info
    dicts under ``feedback_*``, so a binary run remains inspectable.
    """
    if feedback_mode not in FEEDBACK_MODES:
        raise ValueError(
            f"feedback_mode must be one of {FEEDBACK_MODES}, got {feedback_mode!r}"
        )
    if not responses:
        return [], []

    prompts = [
        build_math_self_feedback_prompt(
            raw_problem,
            response,
            prompt_format=prompt_format,
            include_checker_verdict=include_checker_verdict,
            max_problem_chars=max_problem_chars,
            max_response_chars=max_response_chars,
        )
        for response in responses
    ]
    params = [
        SamplingParams(
            n=1,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            max_tokens=max_new_tokens,
            seed=seed_base + i,
            stop_token_ids=stop_token_ids,
        )
        for i in range(len(prompts))
    ]

    kwargs = {"use_tqdm": False}
    if lora_request is not None:
        kwargs["lora_request"] = lora_request
    outputs = llm.generate(prompts, params, **kwargs)
    if len(outputs) != len(prompts):
        raise RuntimeError(
            f"expected {len(prompts)} feedback outputs, got {len(outputs)}"
        )

    feedbacks: list[str] = []
    infos: list[dict] = []
    for prompt, out in zip(prompts, outputs):
        gen = out.outputs[0]
        critique = sanitize_math_self_feedback(
            gen.text or "", max_total_chars=max_feedback_chars,
        )
        feedback = BINARY_FEEDBACK if feedback_mode == "binary" else critique
        feedbacks.append(feedback)
        infos.append({
            "feedback_prompt_chars": len(prompt),
            "feedback_chars": len(feedback),
            # what the judge actually produced, kept in both modes so a binary
            # run can still be audited against its rich twin
            "critique_chars": len(critique),
            "feedback_mode": feedback_mode,
            "feedback_n_tokens": len(getattr(gen, "token_ids", []) or []),
            "feedback_finish_reason": getattr(gen, "finish_reason", None),
        })
    return feedbacks, infos
