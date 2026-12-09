"""Verify our hand-rolled chat templates render to the same tokens as each
model's official tokenizer.apply_chat_template().

Loaders.py keeps Python f-string templates (QWEN_CHAT_*, OLMO_CHAT_*) because
the sampling pipeline feeds plain text to ``llm.generate()`` and never invokes
the tokenizer's chat templating itself. If our literal template ever drifts
from what the model's tokenizer would produce, the model gets an unintended
prompt and silently degrades (the symptom that motivated this test: Olmo-3
emitting MMLU-style fragments on AIME because no template was applied at all).

This test asserts byte-identity on the formatted string and tokenizer-id
identity for both math and code variants. Network-hits HF on first run; cached
afterwards. Skips cleanly if a model can't be fetched.
"""

from __future__ import annotations

import pytest

from ttt.data.loaders import apply_prompt_format

# ---- fixtures ----------------------------------------------------------------

MATH_Q = (
    "Find the number of ordered pairs of positive integers (a, b) such that "
    "a + b = 1000 and neither a nor b contains the digit 0."
)
CODE_Q = (
    "You are an expert Python programmer. Solve the following problem. "
    "Wrap your final answer in a single ```python ... ``` code block.\n\n"
    "Given a list of integers, return the maximum subarray sum."
)

# The math template carries an extra "Please reason step by step ... \boxed{}"
# instruction inside the user turn. The official tokenizer doesn't know about
# that; to compare apples-to-apples, we replay the same composed user content.
MATH_USER_CONTENT = (
    MATH_Q + "\n"
    "Please reason step by step, and put your final answer within\\boxed{}."
)

# Llama-3.x needs two documented normalisations before the comparison is
# meaningful -- see the llama_chat block in loaders.py:
#   tpl_kwargs  pins date_string, because the official template builds the
#               "Today Date:" line from strftime_now() and would otherwise
#               render a different prompt every day.
#   strip_bos   our template omits <|begin_of_text|> on purpose: vLLM prepends
#               BOS itself when it tokenizes a string prompt, so keeping the
#               template's own BOS would double it.
LLAMA_DATE = {"date_string": "26 Jul 2024"}

CASES = [
    # (prompt_format, model_id, is_code, raw_question, user_content, tpl_kwargs, strip_bos)
    ("qwen_chat", "Qwen/Qwen2.5-7B",         False, MATH_Q, MATH_USER_CONTENT, {}, False),
    ("qwen_chat", "Qwen/Qwen2.5-7B",         True,  CODE_Q, CODE_Q,            {}, False),
    ("olmo_chat", "allenai/Olmo-3-7B-Instruct", False, MATH_Q, MATH_USER_CONTENT, {}, False),
    ("olmo_chat", "allenai/Olmo-3-7B-Instruct", True,  CODE_Q, CODE_Q,            {}, False),
    # unsloth mirror, not meta-llama: the Meta repos are gated and this account
    # is not on the authorised list, so the gated id would skip instead of test.
    ("llama_chat", "unsloth/Llama-3.2-3B-Instruct", False, MATH_Q, MATH_USER_CONTENT, LLAMA_DATE, True),
    ("llama_chat", "unsloth/Llama-3.2-3B-Instruct", True,  CODE_Q, CODE_Q,            LLAMA_DATE, True),
]


# ---- helpers -----------------------------------------------------------------

def _load_tok(model_id: str):
    """Try to load the tokenizer; skip the test if not reachable."""
    try:
        from transformers import AutoTokenizer
    except ImportError:
        pytest.skip("transformers not installed")
    try:
        return AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"cannot fetch tokenizer {model_id}: {e}")


# ---- the actual test ---------------------------------------------------------

@pytest.mark.parametrize(
    "fmt,model_id,is_code,question,user_content,tpl_kwargs,strip_bos", CASES,
    ids=[f"{c[0]}-{'code' if c[2] else 'math'}" for c in CASES])
def test_template_matches_tokenizer(fmt, model_id, is_code, question,
                                    user_content, tpl_kwargs, strip_bos):
    """Our template string and the official chat-template must produce the same
    rendered text AND the same token id sequence for a fixed (system, user)."""
    ours = apply_prompt_format(question, fmt, is_code=is_code)

    tok = _load_tok(model_id)
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user",   "content": user_content},
    ]
    official = tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, **tpl_kwargs,
    )
    if strip_bos:
        assert official.startswith(tok.bos_token), (
            f"{model_id}: expected the official template to emit a leading "
            f"{tok.bos_token!r}; strip_bos is no longer the right adjustment"
        )
        official = official[len(tok.bos_token):]

    if ours != official:
        # Print a small diff snippet to aid debugging without dumping all 1KB
        import difflib
        diff = "\n".join(difflib.ndiff(
            ours.splitlines(keepends=True),
            official.splitlines(keepends=True),
        ))
        pytest.fail(f"rendered text mismatch ({fmt}, is_code={is_code}):\n{diff}")

    ours_ids     = tok(ours,     add_special_tokens=False)["input_ids"]
    official_ids = tok(official, add_special_tokens=False)["input_ids"]
    assert ours_ids == official_ids, (
        f"token id sequence mismatch ({fmt}, is_code={is_code}); "
        f"len ours={len(ours_ids)} official={len(official_ids)}"
    )



def test_llama_chat_yields_exactly_one_bos():
    """The vLLM path tokenizes our template string with add_special_tokens=True.

    That prepends BOS. If our template also carried the <|begin_of_text|> that
    the official Jinja template emits, every prompt would start with a doubled
    BOS -- an off-distribution prefix on 100% of rollouts that no grade or log
    would ever reveal. Assert our string yields exactly one, and that the
    unadjusted official string is in fact the trap it looks like.
    """
    tok = _load_tok("unsloth/Llama-3.2-3B-Instruct")
    bos = tok.bos_token_id

    ours = apply_prompt_format(MATH_Q, "llama_chat")
    ours_ids = tok(ours, add_special_tokens=True)["input_ids"]
    assert ours_ids[0] == bos
    assert ours_ids[1] != bos, "doubled BOS: the template re-added <|begin_of_text|>"

    official = tok.apply_chat_template(
        [{"role": "system", "content": "You are a helpful assistant."},
         {"role": "user", "content": MATH_USER_CONTENT}],
        tokenize=False, add_generation_prompt=True, date_string="26 Jul 2024",
    )
    official_ids = tok(official, add_special_tokens=True)["input_ids"]
    assert official_ids[:2] == [bos, bos], (
        "apply_chat_template output no longer doubles BOS under "
        "add_special_tokens=True; revisit whether llama_chat should still "
        "omit the leading <|begin_of_text|>"
    )


def test_llama_chat_turn_end_token():
    """<|eot_id|> is what the rollout scripts pass as stop_token_ids."""
    tok = _load_tok("unsloth/Llama-3.2-3B-Instruct")
    eot = tok.convert_tokens_to_ids("<|eot_id|>")
    assert isinstance(eot, int) and eot != tok.unk_token_id
    assert tok.eos_token_id == eot, (
        "Llama's eos_token is no longer <|eot_id|>; the stop-token wiring in "
        "ttt/sampling/vllm_rollout*.py assumes it is"
    )
    assert apply_prompt_format(MATH_Q, "llama_chat").count("<|eot_id|>") == 2


def test_llama_chat_date_is_pinned():
    """The prompt must not depend on the day the job was submitted."""
    ours = apply_prompt_format(MATH_Q, "llama_chat")
    assert "Today Date: 26 Jul 2024" in ours
    assert "Cutting Knowledge Date: December 2023" in ours


# ---- standalone CLI: human-readable side-by-side diff ------------------------

if __name__ == "__main__":
    import textwrap
    import difflib

    for fmt, model_id, is_code, question, user_content, tpl_kwargs, strip_bos in CASES:
        label = f"{fmt} / {'code' if is_code else 'math'} / {model_id}"
        print("=" * 78)
        print(label)
        print("=" * 78)
        ours = apply_prompt_format(question, fmt, is_code=is_code)
        try:
            tok = _load_tok.__wrapped__(model_id) if hasattr(_load_tok, "__wrapped__") else None
        except Exception:
            tok = None
        if tok is None:
            from transformers import AutoTokenizer
            try:
                tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
            except Exception as e:
                print(f"  SKIP (cannot fetch tokenizer): {e}")
                continue
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user",   "content": user_content},
        ]
        official = tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, **tpl_kwargs,
        )
        if strip_bos and official.startswith(tok.bos_token):
            official = official[len(tok.bos_token):]
        match = "MATCH" if ours == official else "MISMATCH"
        print(f"text equality: {match}")
        if ours != official:
            for line in difflib.ndiff(
                ours.splitlines(keepends=True),
                official.splitlines(keepends=True),
            ):
                print("  " + line.rstrip())
        ids_a = tok(ours,     add_special_tokens=False)["input_ids"]
        ids_b = tok(official, add_special_tokens=False)["input_ids"]
        print(f"token-id equality: {'MATCH' if ids_a == ids_b else 'MISMATCH'} "
              f"(len ours={len(ids_a)}, official={len(ids_b)})")
        print("--- ours (first 300 chars) ---")
        print(textwrap.shorten(ours.replace("\n", "\\n"), 300))
        print()
