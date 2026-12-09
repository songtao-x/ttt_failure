"""Unified dataset loader returning {id, problem, gold_answer, dataset} records.

Each dataset has its own idiosyncratic schema; we normalize here so the sampler
is dataset-agnostic.

For math datasets, gold_answer is a plain string answer.
For code datasets, gold_answer is a JSON-encoded dict carrying everything the
code grader needs (test cases, entry_point, function_name, starter_code, etc.).
The grader dispatches on dataset name.
"""

from __future__ import annotations

import base64
import json
import pickle
import re
import zlib
from pathlib import Path
from typing import Iterator

from datasets import load_from_disk

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = REPO_ROOT / "datasets"

CODE_PROMPT_HEADER = (
    "You are an expert Python programmer. Solve the following problem. "
    "Wrap your final answer in a single ```python ... ``` code block.\n\n"
)

# Chat-template wrapper for the base Qwen2.5-7B (and other Qwen-family base
# models). Required because the base model has no built-in instruction tuning
# but its tokenizer recognizes <|im_start|>/<|im_end|>; without the template the
# base model rarely emits \boxed{} reliably.
QWEN_CHAT_MATH_TEMPLATE = (
    "<|im_start|>system\n"
    "You are a helpful assistant.<|im_end|>\n"
    "<|im_start|>user\n"
    "{question}\n"
    "Please reason step by step, and put your final answer within\\boxed{{}}.<|im_end|>\n"
    "<|im_start|>assistant\n"
)

# Code variant: no \boxed{} hint — the CODE_PROMPT_HEADER already tells the
# model to wrap its answer in a ```python ... ``` block, so we just chat-wrap
# the existing code prompt without injecting math-specific instructions.
QWEN_CHAT_CODE_TEMPLATE = (
    "<|im_start|>system\n"
    "You are a helpful assistant.<|im_end|>\n"
    "<|im_start|>user\n"
    "{question}<|im_end|>\n"
    "<|im_start|>assistant\n"
)

# Olmo-3-Instruct uses the same <|im_start|>/<|im_end|> tokenizer markers as
# Qwen, but its default chat template (when no system message is supplied)
# injects a function-calling system prompt that derails math problems. Pass an
# explicit "You are a helpful assistant." system message to bypass that branch
# and put the model in plain math-solving mode.
OLMO_CHAT_MATH_TEMPLATE = (
    "<|im_start|>system\n"
    "You are a helpful assistant.<|im_end|>\n"
    "<|im_start|>user\n"
    "{question}\n"
    "Please reason step by step, and put your final answer within\\boxed{{}}.<|im_end|>\n"
    "<|im_start|>assistant\n"
)

OLMO_CHAT_CODE_TEMPLATE = (
    "<|im_start|>system\n"
    "You are a helpful assistant.<|im_end|>\n"
    "<|im_start|>user\n"
    "{question}<|im_end|>\n"
    "<|im_start|>assistant\n"
)

# Llama-3.x Instruct chat format, written out by hand instead of calling
# tokenizer.apply_chat_template. Two deliberate differences from that call,
# both verified against unsloth/Llama-3.2-3B-Instruct's shipped template:
#
#  1. NO <|begin_of_text|>. The Jinja template emits bos_token itself, but vLLM
#     tokenizes string prompts with add_special_tokens=True and prepends BOS
#     too -- feeding apply_chat_template output to vLLM gives every prompt a
#     DOUBLED BOS ([128000, 128000, ...]). Omitting it here yields exactly one.
#
#  2. The "Today Date:" line is PINNED, not today's date. The template builds it
#     from strftime_now(), so an identical run submitted a day later would carry
#     a different prompt. 26 Jul 2024 is the template's own hardcoded fallback
#     (used when strftime_now is unavailable), so this is Meta's default rather
#     than an invented value.
#
# The "Cutting Knowledge Date / Today Date" preamble is KEPT even though it is
# irrelevant to a math problem: Llama-3.2-Instruct was tuned with it present in
# every system block. Dropping it would put the prompt off-distribution, which
# risks UNDERSTATING what the model can solve -- the wrong direction for a
# baseline whose whole job is to be a conservative ceiling.
#
# Result: identical to apply_chat_template(..., date_string="26 Jul 2024")
# with the leading BOS removed. tests/test_chat_templates.py asserts exactly
# that, plus the one-BOS and <|eot_id|> properties the rollout scripts rely on.
LLAMA_CHAT_PREAMBLE = (
    "<|start_header_id|>system<|end_header_id|>\n\n"
    "Cutting Knowledge Date: December 2023\n"
    "Today Date: 26 Jul 2024\n\n"
    "You are a helpful assistant.<|eot_id|>"
)

LLAMA_CHAT_MATH_TEMPLATE = (
    LLAMA_CHAT_PREAMBLE
    + "<|start_header_id|>user<|end_header_id|>\n\n"
    "{question}\n"
    "Please reason step by step, and put your final answer within\\boxed{{}}.<|eot_id|>"
    "<|start_header_id|>assistant<|end_header_id|>\n\n"
)

LLAMA_CHAT_CODE_TEMPLATE = (
    LLAMA_CHAT_PREAMBLE
    + "<|start_header_id|>user<|end_header_id|>\n\n"
    "{question}<|eot_id|>"
    "<|start_header_id|>assistant<|end_header_id|>\n\n"
)


def apply_prompt_format(question: str, prompt_format: str | None,
                        *, is_code: bool = False) -> str:
    """Wrap a question in a prompt template.

    prompt_format=None -> raw question (default; matches RL-tuned models).
    prompt_format="qwen_chat" -> Qwen chat template. Math: appends a
        \\boxed{} instruction. Code: plain chat wrap (the code prompt
        already carries its own ```python answer-format instruction).
    prompt_format="qwen_thinking_chat" -> Same system/user content as
        qwen_chat, with Qwen3-Thinking-2507's native <think> assistant prefix.
    prompt_format="olmo_chat" -> Olmo-3-Instruct chat template (same im_start
        markers as Qwen but ships with a function-calling default system
        prompt that we override).
    prompt_format="llama_chat" -> Llama-3.x Instruct header-token template
        (<|start_header_id|>/<|eot_id|>), with a fixed system message so the
        prompt does not carry Meta's date-stamped default preamble.
    """
    if prompt_format is None or prompt_format == "raw":
        return question
    if prompt_format in ("qwen_chat", "qwen_thinking_chat"):
        tpl = QWEN_CHAT_CODE_TEMPLATE if is_code else QWEN_CHAT_MATH_TEMPLATE
        prompt = tpl.format(question=question)
        if prompt_format == "qwen_thinking_chat":
            prompt += "<think>\n"
        return prompt
    if prompt_format == "olmo_chat":
        tpl = OLMO_CHAT_CODE_TEMPLATE if is_code else OLMO_CHAT_MATH_TEMPLATE
        return tpl.format(question=question)
    if prompt_format == "llama_chat":
        tpl = LLAMA_CHAT_CODE_TEMPLATE if is_code else LLAMA_CHAT_MATH_TEMPLATE
        return tpl.format(question=question)
    raise ValueError(f"unknown prompt_format: {prompt_format!r}")

DATASETS = [
    "aime_2024", "aime_2025", "aime_2026", "aime_all", "hmmt_feb_2025",
    "math_500", "gsm8k", "minerva", "gpqa_diamond", "olympiad_bench",
    "livecodebench_v5", "livecodebench_v1", "humaneval_plus", "codeforces",
]

CODE_DATASETS = {"livecodebench_v5", "livecodebench_v1", "humaneval_plus", "codeforces"}


def is_code_dataset(name: str) -> bool:
    return name in CODE_DATASETS


def _decode_lcb_tests(blob: str) -> list[dict]:
    """LiveCodeBench private_test_cases is a base64+zlib+pickle blob in some
    releases, a plain JSON string in others. Try both.
    """
    if not blob:
        return []
    if isinstance(blob, list):
        return blob
    try:
        return json.loads(blob)
    except Exception:
        pass
    try:
        return json.loads(pickle.loads(zlib.decompress(base64.b64decode(blob.encode()))))
    except Exception:
        return []


def _format_lcb_prompt(question: str, starter_code: str | None) -> str:
    parts = [CODE_PROMPT_HEADER, question.strip()]
    if starter_code:
        parts.append("\n\nUse the following starter code:\n```python\n" + starter_code.strip() + "\n```")
    return "".join(parts)


def _format_codeforces_prompt(row: dict) -> str:
    """Render a Codeforces row as a stdin/stdout coding prompt."""
    parts = [CODE_PROMPT_HEADER]
    title = row.get("title")
    if title:
        parts.append(f"# {title}\n\n")
    parts.append((row.get("description") or "").strip())
    inp = (row.get("input_format") or "").strip()
    out = (row.get("output_format") or "").strip()
    if inp:
        parts.append("\n\n## Input\n" + inp)
    if out:
        parts.append("\n\n## Output\n" + out)
    examples = row.get("examples") or []
    for i, ex in enumerate(examples, 1):
        parts.append(f"\n\n## Example {i}\nInput:\n```\n"
                     + str(ex.get("input", "")).strip()
                     + "\n```\nOutput:\n```\n"
                     + str(ex.get("output", "")).strip() + "\n```")
    note = (row.get("note") or "").strip()
    if note:
        parts.append("\n\n## Note\n" + note)
    parts.append(
        "\n\nRead from stdin and write to stdout. "
        "Wrap your final program in a single ```python ... ``` code block."
    )
    return "".join(parts)


def _format_humaneval_prompt(prompt: str) -> str:
    return (
        CODE_PROMPT_HEADER
        + "Complete the following function. Return the full function definition.\n\n"
        + "```python\n" + prompt.strip() + "\n```"
    )


def _strip_gsm8k_answer(ans: str) -> str:
    # GSM8K stores "reasoning #### final_number". Keep the number.
    m = re.search(r"####\s*(.+)", ans)
    return (m.group(1) if m else ans).strip().replace(",", "")


def _load_rows(dataset_name: str):
    """Return an iterable of (i, row) for a dataset, merging AIME-2025 I+II."""
    if dataset_name == "aime_2025":
        parts = []
        for sub in ("aime_2025", "aime_2025_ii"):
            d = DATA_ROOT / sub
            if d.exists():
                parts.append(load_from_disk(str(d)))
        if not parts:
            raise FileNotFoundError(f"{DATA_ROOT}/aime_2025[_ii] not found.")
        i = 0
        for ds in parts:
            for row in ds:
                yield i, row
                i += 1
        return
    ds_dir = DATA_ROOT / dataset_name
    if not ds_dir.exists():
        raise FileNotFoundError(f"{ds_dir} not found. Run ttt.data.download_datasets.")
    ds = load_from_disk(str(ds_dir))
    for i, row in enumerate(ds):
        yield i, row


def load_problems(dataset_name: str, prompt_format: str | None = None) -> list[dict]:
    """Load problems and (optionally) wrap math problems in a prompt template.

    For code datasets, the existing CODE_PROMPT_HEADER wrapping applies and
    prompt_format is ignored. For math datasets, prompt_format="qwen_chat"
    wraps each question in the Qwen chat template.
    """
    if dataset_name == "aime_all":
        merged: list[dict] = []
        for year, source in (
            ("2024", "aime_2024"),
            ("2025", "aime_2025"),
            ("2026", "aime_2026"),
        ):
            for rec in load_problems(source, prompt_format=prompt_format):
                merged.append({
                    **rec,
                    "id": f"{year}:{rec['id']}",
                    "dataset": "aime_all",
                })
        return merged

    out: list[dict] = []
    is_code = is_code_dataset(dataset_name)
    for i, row in _load_rows(dataset_name):
        if dataset_name.startswith("aime_2024"):
            problem = row.get("problem") or row.get("Problem") or row["question"]
            gold = row.get("answer") or row.get("Answer") or row.get("final_answer")
            pid = str(row.get("id", row.get("ID", i)))
        elif dataset_name.startswith("aime_2025"):
            problem = row.get("question") or row.get("problem")
            gold = row.get("answer") or row.get("Answer")
            pid = str(row.get("id", i))
        elif dataset_name == "aime_2026":
            problem = row.get("problem") or row.get("question")
            gold = row.get("answer")
            pid = str(row.get("problem_idx", row.get("id", i)))
        elif dataset_name == "hmmt_feb_2025":
            problem = row.get("problem") or row.get("question")
            gold = row.get("answer")
            pid = str(row.get("problem_idx", row.get("id", i)))
        elif dataset_name == "math_500":
            problem = row["problem"]
            gold = row["answer"]
            pid = str(row.get("unique_id", row.get("id", i)))
        elif dataset_name == "gsm8k":
            problem = row["question"]
            gold = _strip_gsm8k_answer(row["answer"])
            pid = str(i)
        elif dataset_name == "minerva":
            problem = row.get("problem") or row.get("question")
            gold = row.get("answer") or row.get("solution")
            pid = str(row.get("id", i))
        elif dataset_name == "gpqa_diamond":
            problem = row.get("Question") or row.get("question")
            gold = row.get("Correct Answer") or row.get("answer")
            pid = str(row.get("Record ID", row.get("id", i)))
        elif dataset_name == "olympiad_bench":
            problem = row.get("question") or row.get("problem")
            ans = row.get("final_answer") or row.get("answer")
            if isinstance(ans, list):
                gold = ans[0] if ans else ""
            else:
                gold = ans
            pid = str(row.get("id", i))
        elif dataset_name == "humaneval_plus":
            base_prompt = row["prompt"]
            problem = _format_humaneval_prompt(base_prompt)
            entry_point = row["entry_point"]
            # evalplus packs both base + plus tests; we evaluate against both.
            gold_obj = {
                "kind": "humaneval_plus",
                "prompt": base_prompt,
                "entry_point": entry_point,
                "test": row.get("test", ""),
                "base_input": row.get("base_input"),
                "plus_input": row.get("plus_input"),
                "atol": row.get("atol", 0),
            }
            gold = json.dumps(gold_obj, ensure_ascii=False)
            pid = str(row.get("task_id", row.get("id", i))).replace("/", "_")
        elif dataset_name in ("livecodebench_v5", "livecodebench_v1"):
            question = row.get("question_content") or row.get("question") or row.get("problem")
            starter = row.get("starter_code", "") or ""
            problem = _format_lcb_prompt(question, starter)
            md = row.get("metadata") or "{}"
            if isinstance(md, str):
                try:
                    md = json.loads(md)
                except Exception:
                    md = {}
            tests = []
            tests.extend(_decode_lcb_tests(row.get("public_test_cases", "")))
            tests.extend(_decode_lcb_tests(row.get("private_test_cases", "")))
            gold_obj = {
                "kind": "livecodebench",
                "function_name": md.get("func_name") or md.get("function_name"),
                "starter_code": starter,
                "test_cases": tests,
                "difficulty": row.get("difficulty"),
            }
            gold = json.dumps(gold_obj, ensure_ascii=False)
            pid = str(row.get("question_id", row.get("task_id", i))).replace("/", "_")
        elif dataset_name == "codeforces":
            problem = _format_codeforces_prompt(row)
            tests = list(row.get("official_tests") or [])
            if not tests:
                tests = list(row.get("examples") or [])
            gold_obj = {
                "kind": "codeforces",
                "test_cases": [
                    {"input": t.get("input", ""), "output": t.get("output", "")}
                    for t in tests
                ],
                "rating": row.get("rating"),
                "tags": list(row.get("tags") or []),
                "time_limit": row.get("time_limit"),
            }
            gold = json.dumps(gold_obj, ensure_ascii=False)
            pid = str(row.get("id", i)).replace("/", "_")
        else:
            raise ValueError(f"unknown dataset {dataset_name}")

        if problem is None or gold is None:
            raise ValueError(
                f"[{dataset_name}] row {i} missing problem/gold; columns={list(row)}"
            )
        problem_text = problem.strip() if isinstance(problem, str) else problem
        if isinstance(problem_text, str):
            problem_text = apply_prompt_format(problem_text, prompt_format, is_code=is_code)
        out.append({
            "id": pid,
            "problem": problem_text,
            "gold_answer": gold if isinstance(gold, str) else str(gold).strip(),
            "dataset": dataset_name,
        })
    return out


def iter_all() -> Iterator[dict]:
    for name in DATASETS:
        yield from load_problems(name)
