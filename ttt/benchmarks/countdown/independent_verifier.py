"""Independent recursive-descent Countdown checker; no Python AST or eval."""
from fractions import Fraction
import re


def expression_check(expression, nums, target):
    try:
        if not isinstance(expression, str) or not expression.strip() or len(expression) > 512:
            raise ValueError("size")
        if re.fullmatch(r"[0-9+*/()\-\s]+", expression, re.ASCII) is None:
            raise ValueError("characters")
        tokens = re.findall(r"[0-9]+|[^\s]", expression)
        at = 0
        leaves, operators, intermediates = [], [], []
        def atom():
            nonlocal at
            if at >= len(tokens):
                raise ValueError("missing operand")
            token = tokens[at]
            at += 1
            if token == "(":
                value = addition()
                if at >= len(tokens) or tokens[at] != ")":
                    raise ValueError("missing closing parenthesis")
                at += 1
                return value
            if not token.isascii() or not token.isdigit() or token.startswith("0"):
                raise ValueError("positive decimal operand required")
            number = int(token)
            if number > 999999999:
                raise ValueError("operand too large")
            leaves.append(number)
            return Fraction(number, 1)
        def apply(left, op, right):
            if op == "+": value = left + right
            elif op == "-": value = left - right
            elif op == "*": value = left * right
            else: value = left / right
            operators.append(op)
            intermediates.append(value)
            return value
        def multiplication():
            nonlocal at
            value = atom()
            while at < len(tokens) and tokens[at] in ("*", "/"):
                op = tokens[at]
                at += 1
                value = apply(value, op, atom())
            return value
        def addition():
            nonlocal at
            value = multiplication()
            while at < len(tokens) and tokens[at] in ("+", "-"):
                op = tokens[at]
                at += 1
                value = apply(value, op, multiplication())
            return value
        value = addition()
        if at != len(tokens):
            raise ValueError("trailing tokens")
        return dict(correct=sorted(leaves) == sorted(nums) and value == target,
                    expression=expression.strip(), value=str(value), leaves=leaves, operators=operators,
                    all_intermediates_positive_integers=all(v > 0 and v.denominator == 1 for v in intermediates))
    except (ValueError, ZeroDivisionError, RecursionError, OverflowError) as error:
        return dict(correct=False, expression=expression, error=str(error))


def response_check(response, nums, target):
    if not isinstance(response, str) or len(response) > 262144:
        return dict(correct=False, expression=None, error="response size")
    match = re.search(r"<answer>([^<>]*)</answer>\s*\Z", response)
    if match is None:
        return dict(correct=False, expression=None, error="no final answer block")
    return expression_check(match.group(1).strip(), nums, target)
