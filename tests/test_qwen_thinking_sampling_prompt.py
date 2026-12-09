"""Offline prompt compatibility checks for Qwen3-4B-Thinking-2507 sampling.

Set TTT_THINKING_TOKENIZER to a local checkpoint to require native-template
validation. Without it, an unavailable cached tokenizer skips only those tests.
No model weights or vLLM engine are loaded.
"""

from __future__ import annotations

import os
import sys

import pytest

from ttt.data.loaders import apply_prompt_format
from ttt.sampling.vllm_rollout_adaptive import parse_args


MODEL_ID = "Qwen/Qwen3-4B-Thinking-2507"
MATH_QUESTION = r"Find the positive integer x such that x^{2} = 4."
CODE_QUESTION = "Return the sum of two integers in a single Python code block."
BOXED_INSTRUCTION = (
    "Please reason step by step, and put your final answer within\\boxed{}."
)


@pytest.fixture(scope="module")
def thinking_tokenizer():
    from transformers import AutoTokenizer

    explicit_path = os.environ.get("TTT_THINKING_TOKENIZER")
    try:
        return AutoTokenizer.from_pretrained(
            explicit_path or MODEL_ID,
            local_files_only=True,
            trust_remote_code=False,
        )
    except OSError:
        if explicit_path:
            raise
        pytest.skip("Thinking tokenizer unavailable in the local HF cache")


@pytest.mark.parametrize("is_code", [False, True], ids=["math", "code"])
def test_legacy_qwen_prompt_unchanged(is_code):
    question = CODE_QUESTION if is_code else MATH_QUESTION
    user_content = question if is_code else question + "\n" + BOXED_INSTRUCTION
    expected = (
        "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
        "<|im_start|>user\n" + user_content + "<|im_end|>\n"
        "<|im_start|>assistant\n"
    )
    assert apply_prompt_format(question, "qwen_chat", is_code=is_code) == expected


@pytest.mark.parametrize("is_code", [False, True], ids=["math", "code"])
def test_thinking_prompt_preserves_content_and_opens_reasoning(is_code):
    question = CODE_QUESTION if is_code else MATH_QUESTION
    legacy = apply_prompt_format(question, "qwen_chat", is_code=is_code)
    thinking = apply_prompt_format(question, "qwen_thinking_chat", is_code=is_code)
    assert thinking == legacy + "<think>\n"
    assert thinking.endswith("<|im_start|>assistant\n<think>\n")
    assert "</think>" not in thinking


@pytest.mark.parametrize("is_code", [False, True], ids=["math", "code"])
def test_thinking_prompt_matches_native_template(thinking_tokenizer, is_code):
    question = CODE_QUESTION if is_code else MATH_QUESTION
    user_content = question if is_code else question + "\n" + BOXED_INSTRUCTION
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": user_content},
    ]
    ours = apply_prompt_format(question, "qwen_thinking_chat", is_code=is_code)
    native = thinking_tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
    )
    assert ours == native
    # vLLM tokenizes string prompts with add_special_tokens=True; verify it
    # produces exactly the native template's tokens without an extra BOS/EOS.
    assert thinking_tokenizer(ours, add_special_tokens=True)["input_ids"] == (
        thinking_tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True,
        )
    )


def test_adaptive_sampler_accepts_thinking_prompt(monkeypatch):
    monkeypatch.setattr(sys, "argv", [
        "vllm_rollout_adaptive", "--model", MODEL_ID,
        "--dataset", "olympiad_bench", "--run-name", "thinking_test",
        "--prompt-format", "qwen_thinking_chat",
    ])
    assert parse_args().prompt_format == "qwen_thinking_chat"


def test_thinking_tokenizer_has_chat_stop_token(thinking_tokenizer):
    im_end = thinking_tokenizer.convert_tokens_to_ids("<|im_end|>")
    assert isinstance(im_end, int) and im_end != thinking_tokenizer.unk_token_id
    assert thinking_tokenizer.eos_token_id == im_end
