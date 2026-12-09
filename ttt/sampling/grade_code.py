"""Code-execution grader for HumanEval+ and LiveCodeBench v5.

Each rollout is graded by running the extracted Python code against the
problem's test cases in a subprocess with a timeout. A rollout is correct
iff every test case passes.

This is a deliberately simple harness: subprocess + Popen, no Docker, no
multiprocessing.Pool. Suitable for a single-GPU TTT loop where grading
throughput is dominated by sampling, not execution.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import textwrap
from typing import Any

DEFAULT_TIMEOUT_S = 8.0


def _extract_code(text: str, entry_point: str | None = None) -> str:
    """Return the last fenced code block; fall back to the function def.

    Preference order:
      1. The last ```python (or ```py / ```python3) tagged block — the format
         the prompt explicitly asks for.
      2. The last *bare* ``` ... ``` block (no language tag). Models that
         emit a correct program inside an untagged fence shouldn't be graded
         wrong on a formatting technicality; for stdin/stdout problems the
         block content runs identically regardless of the tag.
      3. The ``entry_point`` def regex (functional problems).
      4. Raw text (last resort — almost always a SyntaxError, i.e. wrong).
    """
    blocks = re.findall(r"```(?:python3?|py)\s*\n(.*?)```", text, re.DOTALL)
    if blocks:
        return blocks[-1].strip()
    # Bare fence fallback: opening ``` with no (or unknown) language tag.
    bare = re.findall(r"```[^\S\n]*\n(.*?)```", text, re.DOTALL)
    if bare:
        return bare[-1].strip()
    if entry_point:
        m = re.search(
            rf"(def\s+{re.escape(entry_point)}\b.*?)(?=\n\S|\Z)",
            text, re.DOTALL,
        )
        if m:
            return m.group(1).strip()
    return text.strip()


def _outputs_match(got: str, exp: str, *, rel_tol: float = 1e-6,
                   abs_tol: float = 1e-6) -> bool:
    """Competitive-judge style comparison: presentation- and float-tolerant.

    Tolerates (matching standard ICPC/Codeforces ``wcmp``/``rcmp`` checkers):
      - CRLF vs LF, trailing whitespace on each line,
      - trailing blank lines / a missing or extra final newline,
      - token-wise numeric equality within abs/rel tolerance (problems whose
        statement allows an answer "within 1e-6" otherwise false-negative on
        exact-string compare).

    Does NOT handle problems with multiple valid answers (special judge) —
    that is inherently problem-specific and out of scope here.
    """
    def norm(s: str) -> list[str]:
        lines = [ln.rstrip() for ln in s.replace("\r\n", "\n").split("\n")]
        while lines and lines[-1] == "":
            lines.pop()
        return lines

    g, e = norm(got), norm(exp)
    if g == e:
        return True
    if len(g) != len(e):
        return False
    for lg, le in zip(g, e):
        tg, te = lg.split(), le.split()
        if len(tg) != len(te):
            return False
        for a, b in zip(tg, te):
            if a == b:
                continue
            try:
                fa, fb = float(a), float(b)
            except ValueError:
                return False
            if abs(fa - fb) > max(abs_tol, rel_tol * abs(fb)):
                return False
    return True


def _run_python(script: str, stdin: str = "", timeout: float = DEFAULT_TIMEOUT_S) -> tuple[bool, str, str]:
    # Write the script to a temp file rather than passing via `-c`. LCB harnesses
    # embed the entire test-case JSON as a string literal — large problems blow
    # past the OS argv limit ("Argument list too long") and any unusual chars
    # require fragile escaping in the -c path.
    import os, tempfile
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(script)
        fname = f.name
    try:
        proc = subprocess.run(
            [sys.executable, "-I", fname],
            input=stdin, capture_output=True, text=True, timeout=timeout,
        )
        return proc.returncode == 0, proc.stdout, proc.stderr
    except subprocess.TimeoutExpired:
        return False, "", "TIMEOUT"
    except Exception as e:
        return False, "", f"{type(e).__name__}: {e}"
    finally:
        try:
            os.unlink(fname)
        except OSError:
            pass


# ---------- HumanEval+ ----------

_HUMANEVAL_HARNESS = textwrap.dedent("""
    import sys, json, signal
    {code}
    {test}
    try:
        check({entry_point})
        print("OK")
    except Exception as e:
        print("FAIL:", type(e).__name__, str(e)[:200])
        sys.exit(1)
""")


def _grade_humaneval(pred_text: str, gold: dict, timeout: float) -> bool:
    code = _extract_code(pred_text, entry_point=gold.get("entry_point"))
    test_src = gold.get("test", "")
    entry_point = gold["entry_point"]
    if not test_src:
        return False
    script = _HUMANEVAL_HARNESS.format(
        code=code, test=test_src, entry_point=entry_point,
    )
    ok, out, _ = _run_python(script, timeout=timeout)
    return ok and out.strip().endswith("OK")


# ---------- LiveCodeBench ----------

_LCB_FUNCTIONAL_HARNESS = textwrap.dedent("""
    import sys, json, inspect, math
    from typing import List, Tuple, Dict, Set, Optional
    from contextlib import suppress
    {code}
    _cases = json.loads({cases_json!r})
    _fname = {fname!r}

    # Resolve _fname: prefer a top-level function; fall back to a method on
    # any class in globals() (LCB v5 uses 'class Solution: def <fname>(self,...)'
    # starter code, so the function isn't a top-level name).
    _fn = globals().get(_fname)
    if _fn is None:
        for _name, _val in list(globals().items()):
            if inspect.isclass(_val) and hasattr(_val, _fname):
                try:
                    _fn = getattr(_val(), _fname)
                    break
                except Exception:
                    continue
    if _fn is None:
        print("MISSING_FN")
        sys.exit(1)

    def _parse_arg(s):
        try:
            return json.loads(s)
        except Exception:
            return s

    for tc in _cases:
        inp = tc["input"]
        exp = tc["output"]
        # LCB functional inputs are one JSON-encoded positional arg PER LINE
        # (e.g. "[2,4,8,3,9]\\n5" = two args: a list and an int). A SINGLE line
        # is a SINGLE argument: "[1,2,3]" -> fn([1,2,3]), NOT fn(1,2,3). The old
        # harness ran json.loads on the whole string and, when it was a top-level
        # list, spread its elements as positional args -> "takes 2 positional
        # arguments but N were given" for single-list-arg functions.
        if isinstance(inp, str):
            lines = inp.split("\\n")
            while lines and lines[-1].strip() == "":
                lines.pop()
            args = [_parse_arg(ln) for ln in lines]
        elif isinstance(inp, (list, tuple)):
            args = list(inp)
        else:
            args = [inp]
        try:
            got = _fn(*args)
        except Exception as e:
            print("EXC:", type(e).__name__, str(e)[:200])
            sys.exit(1)
        if isinstance(got, tuple):  # functions returning a tuple vs list-typed gold
            got = list(got)
        if isinstance(exp, str):
            try:
                exp_v = json.loads(exp)
            except Exception:
                exp_v = exp
        else:
            exp_v = exp
        if got != exp_v:
            print("MISMATCH")
            sys.exit(1)
    print("OK")
""")


def _grade_lcb_functional(code: str, fname: str, cases: list[dict], timeout: float) -> bool:
    script = _LCB_FUNCTIONAL_HARNESS.format(
        code=code, cases_json=json.dumps(cases), fname=fname,
    )
    ok, out, _ = _run_python(script, timeout=timeout)
    return ok and out.strip().endswith("OK")


def _grade_lcb_stdin(code: str, cases: list[dict], timeout: float) -> bool:
    for tc in cases:
        ok, out, _ = _run_python(code, stdin=tc.get("input", ""), timeout=timeout)
        if not ok:
            return False
        if not _outputs_match(out, str(tc.get("output", ""))):
            return False
    return True


def _grade_livecodebench(pred_text: str, gold: dict, timeout: float) -> bool:
    code = _extract_code(pred_text)
    cases = gold.get("test_cases") or []
    if not cases:
        return False
    fname = gold.get("function_name")
    # If any case carries a "testtype" key, infer per-case kind; else use fname presence.
    types = {tc.get("testtype") for tc in cases if isinstance(tc, dict)}
    if "functional" in types and fname:
        return _grade_lcb_functional(code, fname, cases, timeout)
    if "stdin" in types:
        return _grade_lcb_stdin(code, cases, timeout)
    if fname:
        return _grade_lcb_functional(code, fname, cases, timeout)
    return _grade_lcb_stdin(code, cases, timeout)


# ---------- Public API ----------

def grade_code_one(
    pred_text: str, gold_answer: str, dataset: str, *,
    timeout: float = DEFAULT_TIMEOUT_S,
) -> bool:
    try:
        gold: Any = json.loads(gold_answer) if isinstance(gold_answer, str) else gold_answer
    except Exception:
        return False
    if not isinstance(gold, dict):
        return False
    if dataset == "humaneval_plus" or gold.get("kind") == "humaneval_plus":
        return _grade_humaneval(pred_text, gold, timeout)
    if dataset == "livecodebench_v5" or gold.get("kind") == "livecodebench":
        return _grade_livecodebench(pred_text, gold, timeout)
    if dataset == "codeforces" or gold.get("kind") == "codeforces":
        code = _extract_code(pred_text)
        cases = gold.get("test_cases") or []
        if not cases:
            return False
        cleaned = [
            {"input": str(tc.get("input", "")).replace("\r\n", "\n"),
             "output": str(tc.get("output", "")).replace("\r\n", "\n")}
            for tc in cases
        ]
        cf_timeout = max(timeout, float(gold.get("time_limit") or 0) + 1.0)
        return _grade_lcb_stdin(code, cleaned, cf_timeout)
    raise ValueError(f"grade_code_one: unknown dataset {dataset!r}")
