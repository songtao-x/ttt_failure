import pytest

from ttt.ttt.math_feedback import (
    build_math_self_feedback_prompt,
    build_math_self_feedback_instruction,
    generate_math_self_feedback,
    sanitize_math_self_feedback,
)


def test_math_self_feedback_instruction_is_label_free_but_can_include_verdict():
    prompt = build_math_self_feedback_instruction(
        problem="Find x if x + 1 = 3.",
        response="We have x = 5, so the answer is \\boxed{5}.",
        include_checker_verdict=True,
    )

    assert "Find x if x + 1 = 3." in prompt
    assert "\\boxed{5}" in prompt
    assert "answer checker marked this response incorrect" in prompt
    assert "reference answer" not in prompt.lower()
    assert "\\boxed{2}" not in prompt


def test_math_self_feedback_instruction_truncates_long_rollout_with_tail():
    prompt = build_math_self_feedback_instruction(
        problem="short problem",
        response="start " + ("middle " * 100) + "final answer \\boxed{17}",
        max_response_chars=80,
    )

    assert "start" in prompt
    assert "chars elided" in prompt
    assert "final answer \\boxed{17}" in prompt


def test_math_self_feedback_chat_prompt_does_not_request_boxed_answer():
    for prompt_format in ("qwen_chat", "olmo_chat"):
        prompt = build_math_self_feedback_prompt(
            "Find x if x + 1 = 3.",
            "We have x = 5, so the answer is \\boxed{5}.",
            prompt_format=prompt_format,
        )

        assert "<|im_start|>user" in prompt
        assert "Verdict: INCORRECT or UNCERTAIN" in prompt
        assert "Please reason step by step" not in prompt
        assert "put your final answer" not in prompt


def test_sanitize_math_self_feedback_provides_capped_fallback():
    feedback = sanitize_math_self_feedback("", max_total_chars=60)

    assert feedback.startswith("Verdict: UNCERTAIN.")
    assert len(feedback) <= 60


def test_generate_math_self_feedback_rejects_output_count_mismatch():
    class ShortLLM:
        def generate(self, prompts, params, **kwargs):
            return []

    def sampling_params(**kwargs):
        return kwargs

    with pytest.raises(RuntimeError, match="expected 2 feedback outputs"):
        generate_math_self_feedback(
            ShortLLM(),
            sampling_params,
            "Find x.",
            ["bad response 1", "bad response 2"],
            prompt_format="raw",
            max_new_tokens=32,
            temperature=0.2,
            top_p=0.9,
            top_k=-1,
            seed_base=10,
            include_checker_verdict=True,
            max_problem_chars=1000,
            max_response_chars=1000,
            max_feedback_chars=200,
        )
