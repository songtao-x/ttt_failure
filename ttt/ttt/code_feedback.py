"""Rich execution feedback for code rollouts -- the `f` of SDPO.

SDPO (arXiv:2601.20802, "Reinforcement Learning via Self-Distillation") needs
an environment that returns *tokens*, not a scalar:

    L_SDPO = sum_t KL( pi_theta(. | x, y_<t) || stopgrad(pi_theta(. | x, f, y_<t)) )

`f` is "rich feedback (e.g. runtime errors, judge evaluations)". This project's
grader (`ttt/sampling/grade_code.py`) is boolean by design -- it runs the
extracted program against the hidden tests and returns pass/fail, discarding
stdout/stderr. That single bit is exactly the "credit-assignment bottleneck"
SDPO exists to remove, so this module re-runs the failing rollout with the
diagnostics kept and renders them as the feedback string.

WHY CODE AND NOT MATH. SDPO has two feedback sources. (1) Rich environment
output -- what this module produces. (2) The fallback for scalar-only RLVR
environments: "successful attempts sampled in the current batch as feedback
for failed attempts on the same question". Source (2) is structurally
unavailable in this project's until-correct loop, which *stops* the moment any
rollout in the iteration is graded correct -- every training step therefore
sees k-for-k failures and never has a success to condition on. Math datasets
here expose nothing but the grade, so they have neither source and SDPO
degenerates. Code problems carry executable tests, which is the whole reason
the SDPO baseline is set up on code.

WHAT IS AND ISN'T LEAKED. The feedback is the same information a real judge
returns to a real contestant, and it is derived from the same `gold_answer`
test blob the loop already reads in order to grade. Unlike OPSD-privileged
(ttt/ttt/privileged.py), no gold *answer* or reference solution is handed over:
`f` reports what the model's own program did (its stderr, its wrong stdout) and
the expected output only for the single first failing case. That is more
supervision than vanilla TTT's 1 bit and less than the privileged teacher's
oracle context -- state it that way when reporting, and see the SUPERVISION
LADDER note in run_ttt_uc_sdpo.py.

Everything is size-capped. On the codeforces zerocor set `gold_answer` reaches
1.9 MB (pid 1347_E) and a single test's stdout can be megabytes; rendering one
verbatim would push the actual problem out of max_model_len.

BINARY MODE (`feedback_mode="binary"`, added 2026-08-24) is the ablation that
answers "how much of SDPO's lift comes from the CONTENT of `f`, and how much
from merely re-prompting the teacher with 'you were wrong, try again'?". It
renders the single bit the project's grader already emits -- the same generic
`Verdict: WRONG ANSWER.` sentence the rich renderer falls back to when it has
no diagnosis -- and drops every diagnostic field. Everything else about the arm
is byte-identical to the rich one, so the two differ in exactly one variable.

Two properties of binary mode worth stating when reporting it:
  * `f` is CONSTANT across rollouts, iterations and problems. The teacher
    prompt is still != the student prompt (the suffix is there), so the loss is
    not identically zero the way it is with an empty `f`, but the feedback
    carries no information the student does not already have.
  * Only the "incorrect" branch ever fires. The until-correct loop stops the
    instant any rollout grades correct, and feedback is built only for failed
    rollouts, so a "Verdict: ACCEPTED" string would be dead code.
Binary mode still RUNS the diagnosis (it just does not render it): that keeps
`feedback_status` populated for the collapse detector -- the drift to ~100%
`syntax_error` that exposed the kl=0 degeneracy -- and keeps the per-iteration
CPU cost matched to the rich arm, so neither arm gets more iterations per
12h walltime than the other.
"""

from __future__ import annotations

import json
import re

from ttt.data.loaders import is_code_dataset
from ttt.sampling.grade_code import (
    DEFAULT_TIMEOUT_S,
    _extract_code,
    _outputs_match,
    _run_python,
)

# Rendered as an extra user-turn suffix, spliced in by
# ttt.ttt.privileged.splice_privileged_prompt so the teacher prompt differs
# from the student prompt by a single contiguous inserted span (which keeps the
# completion tokens byte-identical between the two prompts -- required for the
# logit alignment in run_ttt_uc_sdpo.py).
#
# Wording follows the paper's template ("The following is feedback from your
# unsuccessful earlier attempt: <environment_output>. Correctly solve the
# original question.").
SDPO_FEEDBACK_TEMPLATE = (
    "\n\nThe following is feedback from your unsuccessful earlier attempt:\n"
    "{feedback}\n"
    "Correctly solve the original question."
)

# The whole of `f` in binary mode. Deliberately the SAME sentence the rich
# renderer emits when it has nothing to report (`no_tests` / unknown status),
# so binary mode is exactly "rich mode with the diagnostics stripped" rather
# than a differently-worded prompt -- the arms must differ in information
# content, not in phrasing.
BINARY_FEEDBACK = "Verdict: WRONG ANSWER. Your program did not solve the problem."

FEEDBACK_MODES = ("rich", "binary")

# Sentinel for the functional-harness diagnosis line. The rollout's own program
# is free to print anything, so the harness marks its verdict and we read the
# LAST marked line.
_MARK = "__SDPO_DIAG__"

_TRACEBACK_FILE_RE = re.compile(r'File "[^"]*"')

_FUNCTIONAL_DIAG_HARNESS = '''
import sys, json, inspect, math
from typing import List, Tuple, Dict, Set, Optional
from contextlib import suppress
{code}
_cases = json.loads({cases_json!r})
_fname = {fname!r}
_MARK = {mark!r}

def _emit(d):
    print(_MARK + json.dumps(d, default=repr))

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
    _emit({{"status": "missing_function", "n_passed": 0, "fname": _fname}})
    sys.exit(0)

def _parse_arg(s):
    try:
        return json.loads(s)
    except Exception:
        return s

_n_passed = 0
for _i, tc in enumerate(_cases):
    inp = tc["input"]
    exp = tc["output"]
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
        import traceback
        _emit({{"status": "runtime_error", "n_passed": _n_passed, "case": _i,
                "input": str(inp), "exc": type(e).__name__ + ": " + str(e),
                "traceback": traceback.format_exc()}})
        sys.exit(0)
    if isinstance(got, tuple):
        got = list(got)
    if isinstance(exp, str):
        try:
            exp_v = json.loads(exp)
        except Exception:
            exp_v = exp
    else:
        exp_v = exp
    if got != exp_v:
        _emit({{"status": "wrong_output", "n_passed": _n_passed, "case": _i,
                "input": str(inp), "expected": str(exp_v), "got": str(got)}})
        sys.exit(0)
    _n_passed += 1

_emit({{"status": "all_passed", "n_passed": _n_passed}})
'''

_HUMANEVAL_DIAG_HARNESS = '''
import sys, traceback
{code}
{test}
_MARK = {mark!r}
try:
    check({entry_point})
    print(_MARK + '{{"status": "all_passed", "n_passed": 1}}')
except Exception as e:
    import json
    print(_MARK + json.dumps({{"status": "runtime_error", "n_passed": 0,
                              "exc": type(e).__name__ + ": " + str(e),
                              "traceback": traceback.format_exc()}}))
'''


def _sanitize_paths(s: str) -> str:
    """Rewrite sandbox temp paths in tracebacks to a stable `solution.py`.

    `_run_python` executes the rollout from a NamedTemporaryFile, so raw
    tracebacks read `File "/home/.../tmpd3yoijrv.py", line 2`. That path is
    noise the teacher would have to condition on, and it changes every run,
    which would make otherwise-identical feedback strings tokenise differently.
    """
    return _TRACEBACK_FILE_RE.sub('File "solution.py"', s)


def _tail(s: str, budget: int) -> str:
    """Keep the LAST `budget` chars -- tracebacks put the cause at the end."""
    s = str(s)
    if len(s) <= budget:
        return s
    return f"... [{len(s) - budget} chars elided] " + s[-budget:]


def _head(s: str, budget: int) -> str:
    s = str(s)
    if len(s) <= budget:
        return s
    return s[:budget] + f" ... [{len(s) - budget} chars elided]"


def _read_diag(stdout: str) -> dict | None:
    for line in reversed(stdout.splitlines()):
        if line.startswith(_MARK):
            try:
                return json.loads(line[len(_MARK):])
            except json.JSONDecodeError:
                return None
    return None


def _diagnose_stdin(
    code: str, cases: list[dict], timeout: float, *, max_cases: int,
) -> dict:
    """Run stdin/stdout cases until the first failure, keeping diagnostics.

    Mirrors `grade_code._grade_lcb_stdin` case-for-case (same comparison via
    `_outputs_match`, same short-circuit) so the reported failure is the one
    the grader actually tripped on.
    """
    n_total = len(cases)
    for i, tc in enumerate(cases[:max_cases]):
        inp = str(tc.get("input", ""))
        exp = str(tc.get("output", ""))
        ok, out, err = _run_python(code, stdin=inp, timeout=timeout)
        if not ok:
            if err == "TIMEOUT":
                return {"status": "timeout", "n_passed": i, "n_total": n_total,
                        "case": i, "input": inp, "timeout_s": timeout}
            return {"status": "runtime_error", "n_passed": i,
                    "n_total": n_total, "case": i, "input": inp,
                    "stderr": err, "stdout": out}
        if not _outputs_match(out, exp):
            return {"status": "wrong_output", "n_passed": i,
                    "n_total": n_total, "case": i, "input": inp,
                    "expected": exp, "got": out}
    return {"status": "all_passed", "n_passed": min(n_total, max_cases),
            "n_total": n_total}


def _diagnose_functional(
    code: str, fname: str, cases: list[dict], timeout: float,
) -> dict:
    script = _FUNCTIONAL_DIAG_HARNESS.format(
        code=code, cases_json=json.dumps(cases), fname=fname, mark=_MARK,
    )
    ok, out, err = _run_python(script, timeout=timeout)
    diag = _read_diag(out)
    if diag is not None:
        diag.setdefault("n_total", len(cases))
        return diag
    if err == "TIMEOUT":
        return {"status": "timeout", "n_passed": 0, "n_total": len(cases),
                "timeout_s": timeout}
    # No verdict line: the program died before/while the harness ran, so the
    # subprocess stderr is the whole story (import error, top-level exception).
    return {"status": "runtime_error", "n_passed": 0, "n_total": len(cases),
            "stderr": err, "stdout": out}


def _diagnose_humaneval(code: str, gold: dict, timeout: float) -> dict:
    test_src = gold.get("test", "")
    if not test_src:
        return {"status": "no_tests", "n_passed": 0, "n_total": 0}
    script = _HUMANEVAL_DIAG_HARNESS.format(
        code=code, test=test_src, entry_point=gold["entry_point"], mark=_MARK,
    )
    ok, out, err = _run_python(script, timeout=timeout)
    diag = _read_diag(out)
    if diag is not None:
        diag.setdefault("n_total", 1)
        return diag
    if err == "TIMEOUT":
        return {"status": "timeout", "n_passed": 0, "n_total": 1,
                "timeout_s": timeout}
    return {"status": "runtime_error", "n_passed": 0, "n_total": 1,
            "stderr": err, "stdout": out}


def diagnose_code_rollout(
    pred_text: str, gold_answer: str, dataset: str, *,
    timeout: float = DEFAULT_TIMEOUT_S, max_cases: int = 32,
) -> dict:
    """Re-run a rollout's program against the tests, keeping the diagnostics.

    Returns a status dict; never raises (a malformed gold blob or a pathological
    rollout must not kill a 12-hour array job -- the caller degrades to a
    generic feedback string).
    """
    try:
        gold = json.loads(gold_answer) if isinstance(gold_answer, str) else gold_answer
    except Exception:
        return {"status": "no_tests", "n_passed": 0, "n_total": 0}
    if not isinstance(gold, dict):
        return {"status": "no_tests", "n_passed": 0, "n_total": 0}

    is_humaneval = dataset == "humaneval_plus" or gold.get("kind") == "humaneval_plus"
    code = _extract_code(
        pred_text, entry_point=gold.get("entry_point") if is_humaneval else None,
    )
    if not code.strip():
        return {"status": "no_code", "n_passed": 0, "n_total": 0}

    # Cheap in-process gate: a program that will not compile has no runtime
    # story worth collecting, and the SyntaxError message is better feedback
    # than the subprocess traceback would be.
    try:
        compile(code, "<solution>", "exec")
    except SyntaxError as e:
        return {"status": "syntax_error", "n_passed": 0, "n_total": 0,
                "exc": f"SyntaxError: {e.msg} (line {e.lineno})"}
    except Exception as e:  # ValueError on embedded null bytes, etc.
        return {"status": "syntax_error", "n_passed": 0, "n_total": 0,
                "exc": f"{type(e).__name__}: {e}"}

    if is_humaneval:
        return _diagnose_humaneval(code, gold, timeout)

    cases = gold.get("test_cases") or []
    if not cases:
        return {"status": "no_tests", "n_passed": 0, "n_total": 0}

    if dataset == "codeforces" or gold.get("kind") == "codeforces":
        cleaned = [
            {"input": str(tc.get("input", "")).replace("\r\n", "\n"),
             "output": str(tc.get("output", "")).replace("\r\n", "\n")}
            for tc in cases
        ]
        cf_timeout = max(timeout, float(gold.get("time_limit") or 0) + 1.0)
        return _diagnose_stdin(code, cleaned, cf_timeout, max_cases=max_cases)

    # LiveCodeBench: functional vs stdin, decided exactly as the grader does.
    fname = gold.get("function_name")
    types = {tc.get("testtype") for tc in cases if isinstance(tc, dict)}
    if ("functional" in types and fname) or (not types and fname) or (
        "stdin" not in types and fname
    ):
        return _diagnose_functional(code, fname, cases, timeout)
    return _diagnose_stdin(code, cases, timeout, max_cases=max_cases)


def render_feedback(
    diag: dict, *, max_chars_per_field: int = 400, max_total_chars: int = 1500,
    feedback_mode: str = "rich",
) -> str:
    """Turn a diagnosis dict into the environment-output text `f`.

    Reads like a judge report, because that is what the model has seen during
    pretraining and what the paper's teacher is expected to interpret.

    `feedback_mode="binary"` discards `diag` entirely and returns the bare
    verdict -- the binary-feedback ablation described in the module docstring.
    """
    if feedback_mode == "binary":
        return BINARY_FEEDBACK
    if feedback_mode != "rich":
        raise ValueError(
            f"feedback_mode must be one of {FEEDBACK_MODES}, got "
            f"{feedback_mode!r}"
        )
    status = diag.get("status", "")
    n_passed, n_total = diag.get("n_passed", 0), diag.get("n_total", 0)
    lines: list[str] = []

    if status == "no_code":
        lines.append(
            "Verdict: NO SOLUTION FOUND. Your reply contained no Python code "
            "block, so nothing could be executed."
        )
    elif status == "syntax_error":
        lines.append("Verdict: COMPILATION ERROR. Your program does not parse:")
        lines.append(_head(diag.get("exc", ""), max_chars_per_field))
    elif status == "no_tests":
        lines.append(
            "Verdict: WRONG ANSWER. Your program did not solve the problem."
        )
    elif status == "missing_function":
        lines.append(
            f"Verdict: RUNTIME ERROR. The judge could not find the required "
            f"function `{diag.get('fname', '?')}` in your program."
        )
    elif status == "timeout":
        lines.append(
            f"Verdict: TIME LIMIT EXCEEDED on test {diag.get('case', 0) + 1} "
            f"after {diag.get('timeout_s', '?')}s "
            f"(passed {n_passed}/{n_total} tests before it)."
        )
        if diag.get("input"):
            lines.append("Failing input:\n" + _head(diag["input"], max_chars_per_field))
    elif status == "runtime_error":
        where = (
            f" on test {diag['case'] + 1}" if diag.get("case") is not None else ""
        )
        lines.append(
            f"Verdict: RUNTIME ERROR{where} "
            f"(passed {n_passed}/{n_total} tests before it)."
        )
        if diag.get("input"):
            lines.append("Failing input:\n" + _head(diag["input"], max_chars_per_field))
        err = diag.get("traceback") or diag.get("exc") or diag.get("stderr") or ""
        if err:
            lines.append("Error:\n" + _tail(_sanitize_paths(err), max_chars_per_field))
    elif status == "wrong_output":
        lines.append(
            f"Verdict: WRONG ANSWER on test {diag.get('case', 0) + 1} "
            f"(passed {n_passed}/{n_total} tests before it)."
        )
        if diag.get("input"):
            lines.append("Input:\n" + _head(diag["input"], max_chars_per_field))
        lines.append("Expected output:\n" + _head(diag.get("expected", ""), max_chars_per_field))
        lines.append("Your output:\n" + _head(diag.get("got", ""), max_chars_per_field))
    elif status == "all_passed":
        # The grader said this rollout failed but the diagnostic re-run passed
        # everything it checked -- possible when max_cases truncated the suite,
        # or for a nondeterministic/time-sensitive program. Say so honestly
        # rather than inventing a failure.
        lines.append(
            f"Verdict: WRONG ANSWER. The judge rejected your submission "
            f"although the first {n_passed} of {n_total} tests passed; your "
            f"program fails on a later or heavier test, or is not "
            f"deterministic/fast enough."
        )
    else:
        lines.append("Verdict: WRONG ANSWER. Your program did not solve the problem.")

    return _head("\n".join(lines), max_total_chars)


def build_code_feedback(
    pred_text: str, gold_answer: str, dataset: str, *,
    timeout: float = DEFAULT_TIMEOUT_S, max_cases: int = 32,
    max_chars_per_field: int = 400, max_total_chars: int = 1500,
    feedback_mode: str = "rich",
) -> tuple[str, dict]:
    """`(feedback_text, diagnosis)` for one failed code rollout.

    `feedback_text` is the raw environment output; wrap it with
    `build_sdpo_suffix` before splicing into the teacher prompt.

    The diagnosis runs in BOTH modes -- binary mode just does not render it.
    Keeping the execution keeps `feedback_status` available to the collapse
    detector and keeps the two arms' per-iteration CPU cost matched; see the
    module docstring.
    """
    diag = diagnose_code_rollout(
        pred_text, gold_answer, dataset, timeout=timeout, max_cases=max_cases,
    )
    return render_feedback(
        diag,
        max_chars_per_field=max_chars_per_field,
        max_total_chars=max_total_chars,
        feedback_mode=feedback_mode,
    ), diag


def build_sdpo_suffix(feedback_text: str) -> str:
    """Wrap raw environment output in the paper's feedback template."""
    if not feedback_text.strip():
        return ""
    return SDPO_FEEDBACK_TEMPLATE.format(feedback=feedback_text.strip())


def require_code_dataset(dataset: str) -> None:
    """SDPO needs a token-emitting environment; this project's math sets aren't.

    Raises rather than silently degrading: with an empty `f` the teacher prompt
    equals the student prompt, the teacher IS the student, and the loss is
    identically zero -- the same degenerate arm that killed vanilla OPSD here
    (see the `--no-privileged` note in opsd-baselines). Better to fail at
    argparse than to burn 12 GPU-hours training on rounding noise.
    """
    if not is_code_dataset(dataset):
        raise SystemExit(
            f"[sdpo] dataset {dataset!r} provides no rich environment "
            f"feedback -- SDPO's teacher would see the same prompt as the "
            f"student and the KL would be identically zero. SDPO is set up "
            f"for code datasets only (codeforces, livecodebench_v5, "
            f"humaneval_plus, mbpp*). The paper's scalar-reward fallback "
            f"(distil from a successful rollout in the same batch) is "
            f"unavailable in the until-correct loop, which stops as soon as "
            f"any rollout is correct."
        )
