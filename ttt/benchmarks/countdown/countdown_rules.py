"""Exact Countdown rules shared by selection and future rollout grading.

Every supplied positive integer must occur exactly once as a decimal literal.
Only binary +, -, *, / and parentheses are permitted. Negative and rational
intermediate values are valid; division by zero is not. No eval() is used.

validate_expression() and grade_response() return JSON-serializable verdicts.
solve_exact() deterministically finds one witness for at most five inputs.
"""

from __future__ import annotations

import ast
from collections import Counter
from fractions import Fraction
import re


MAX_EXPRESSION_CHARS = 512
MAX_AST_NODES = 128
MAX_LITERAL = 999_999_999
MAX_VALUE_BITS = 4096
MAX_RESPONSE_CHARS = 262_144
_EXPRESSION_CHARS = re.compile(r"[0-9+*/()\-\s]+", flags=re.ASCII)
_BINARY_OPERATORS = (ast.Add, ast.Sub, ast.Mult, ast.Div)


class _RuleError(ValueError):
    def __init__(self, status: str, message: str):
        self.status = status
        super().__init__(message)


def _verdict(status: str, *, expression=None, value=None, error=None) -> dict:
    return {
        "correct": status == "correct",
        "status": status,
        "expression": expression,
        "value": str(value) if value is not None else None,
        "error": error,
    }


def _check_problem(numbers, target) -> tuple[int, ...]:
    if not isinstance(numbers, (list, tuple)) or not 1 <= len(numbers) <= 16:
        raise _RuleError("invalid_problem", "numbers must contain 1 to 16 integers")
    if any(type(n) is not int or not 1 <= n <= MAX_LITERAL for n in numbers):
        raise _RuleError("invalid_problem", "inputs must be bounded positive integers")
    if type(target) is not int or not 1 <= target <= MAX_LITERAL:
        raise _RuleError("invalid_problem", "target must be a bounded positive integer")
    return tuple(numbers)


def _read_tree(expression: str) -> tuple[ast.Expression, list[int]]:
    if not isinstance(expression, str):
        raise _RuleError("invalid_expression", "expression must be text")
    if not expression.strip() or len(expression) > MAX_EXPRESSION_CHARS:
        raise _RuleError("invalid_expression", "expression is empty or too long")
    if _EXPRESSION_CHARS.fullmatch(expression) is None:
        raise _RuleError("invalid_expression", "only decimal arithmetic characters are allowed")
    try:
        tree = ast.parse(expression.strip(), mode="eval")
    except (SyntaxError, ValueError, RecursionError) as exc:
        raise _RuleError("invalid_expression", "cannot parse arithmetic expression") from exc

    nodes = list(ast.walk(tree))
    if len(nodes) > MAX_AST_NODES:
        raise _RuleError("invalid_expression", "expression has too many syntax nodes")
    leaves = []
    for node in nodes:
        if isinstance(node, ast.Constant):
            if type(node.value) is not int or not 1 <= node.value <= MAX_LITERAL:
                raise _RuleError("invalid_expression", "literals must be bounded positive integers")
            leaves.append(node.value)
        elif isinstance(node, ast.BinOp):
            if not isinstance(node.op, _BINARY_OPERATORS):
                raise _RuleError("invalid_expression", "unsupported operator")
        elif not isinstance(node, (ast.Expression,) + _BINARY_OPERATORS):
            raise _RuleError("invalid_expression", "unsupported expression syntax")
    return tree, leaves


def _evaluate(node: ast.AST) -> Fraction:
    if isinstance(node, ast.Constant):
        return Fraction(node.value)
    if not isinstance(node, ast.BinOp):
        raise _RuleError("invalid_expression", "unsupported expression syntax")
    left, right = _evaluate(node.left), _evaluate(node.right)
    if isinstance(node.op, ast.Add):
        result = left + right
    elif isinstance(node.op, ast.Sub):
        result = left - right
    elif isinstance(node.op, ast.Mult):
        result = left * right
    elif isinstance(node.op, ast.Div):
        if right == 0:
            raise _RuleError("invalid_arithmetic", "division by zero")
        result = left / right
    else:
        raise _RuleError("invalid_expression", "unsupported operator")
    if max(result.numerator.bit_length(), result.denominator.bit_length()) > MAX_VALUE_BITS:
        raise _RuleError("invalid_arithmetic", "intermediate value exceeds resource limit")
    return result


def validate_expression(expression: str, numbers, target: int) -> dict:
    """Check grammar, exact input multiset, and exact target equality.

    ``status`` is correct, incorrect_value, incorrect_numbers,
    invalid_expression, invalid_arithmetic, or invalid_problem.
    ``value`` is an exact integer or numerator/denominator string when evaluated.
    """
    try:
        inputs = _check_problem(numbers, target)
        tree, leaves = _read_tree(expression)
        if Counter(leaves) != Counter(inputs):
            raise _RuleError("incorrect_numbers", "expression must use each supplied number exactly once")
        value = _evaluate(tree.body)
        return _verdict(
            "correct" if value == target else "incorrect_value",
            expression=expression.strip(),
            value=value,
            error=None if value == target else "expression does not equal the target",
        )
    except _RuleError as exc:
        return _verdict(exc.status, expression=expression if isinstance(expression, str) else None, error=str(exc))


def grade_response(response: str, numbers, target: int) -> dict:
    """Grade only the last, final lowercase <answer>expression</answer> block.

    Reasoning is never searched for candidate equations. A malformed last block
    never falls back to an earlier block. Only whitespace may follow </answer>.
    Additional statuses: missing_answer, malformed_answer, invalid_response.
    """
    if not isinstance(response, str) or len(response) > MAX_RESPONSE_CHARS:
        return _verdict("invalid_response", error="response must be bounded text")
    opening = response.rfind("<answer>")
    if opening < 0:
        status = "malformed_answer" if "</answer>" in response else "missing_answer"
        return _verdict(status, error="missing opening answer tag")
    content_start = opening + len("<answer>")
    closing = response.find("</answer>", content_start)
    if closing < 0 or response[closing + len("</answer>"):].strip():
        return _verdict("malformed_answer", error="answer block must close at the end of the response")
    expression = response[content_start:closing].strip()
    if not expression:
        return _verdict("malformed_answer", expression=expression, error="answer block is empty")
    return validate_expression(expression, numbers, target)


def solve_exact(numbers, target: int) -> str | None:
    """Return a deterministic exact witness or None if exhaustive search fails.

    Supports 1 to 5 positive integer inputs; invalid problems raise ValueError.
    Pairwise expression construction covers every binary expression tree and
    both orders of noncommutative operators. Failed rational multisets are
    memoized. This search permits zero, negative, and fractional intermediates.
    """
    inputs = _check_problem(numbers, target)
    if len(inputs) > 5:
        raise ValueError("solve_exact supports at most five inputs")
    failed = set()

    def search(items: tuple[tuple[Fraction, str], ...]) -> str | None:
        items = tuple(sorted(items))
        key = tuple(value for value, _ in items)
        if key in failed:
            return None
        if len(items) == 1:
            if items[0][0] == target:
                return items[0][1]
            failed.add(key)
            return None
        for first in range(len(items) - 1):
            for second in range(first + 1, len(items)):
                a, expr_a = items[first]
                b, expr_b = items[second]
                rest = tuple(item for index, item in enumerate(items) if index not in (first, second))
                candidates = [
                    (a + b, f"({expr_a}+{expr_b})"),
                    (a * b, f"({expr_a}*{expr_b})"),
                    (a - b, f"({expr_a}-{expr_b})"),
                    (b - a, f"({expr_b}-{expr_a})"),
                ]
                if b:
                    candidates.append((a / b, f"({expr_a}/{expr_b})"))
                if a:
                    candidates.append((b / a, f"({expr_b}/{expr_a})"))
                seen_values = set()
                for value, expression in candidates:
                    if value in seen_values:
                        continue
                    seen_values.add(value)
                    answer = search(rest + ((value, expression),))
                    if answer is not None:
                        return answer
        failed.add(key)
        return None

    return search(tuple((Fraction(number), str(number)) for number in inputs))
