import ast
import math
import operator
import re
from dataclasses import dataclass
from decimal import Decimal, DecimalException, Inexact, localcontext

MAX_EXPRESSION = 256
NUMBER = re.compile(r"(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:e[+-]?[0-9]{1,3})?", re.I)
ARITHMETIC = re.compile(r"[0-9 \t+*/^%.()×÷−-]+")
DATE = re.compile(r"\d{4}-\d{1,2}-\d{1,2}")
OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}
MATH_FUNCTIONS = {
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "ln": math.log,
    "log10": math.log10,
}


@dataclass(frozen=True, slots=True)
class Computation:
    value: str
    approximate: bool


def decimal_value(value: Decimal, approximate: bool) -> Computation:
    if not value.is_finite() or (value and abs(value.adjusted()) > 120):
        raise ValueError("Numeric magnitude exceeds the supported range")
    text = format(value, "f")
    return Computation(
        (text.rstrip("0").rstrip(".") if "." in text else text) if value else "0", approximate
    )


def calculate(expression: str) -> Computation:
    if not 0 < len(expression) <= MAX_EXPRESSION:
        raise ValueError("Expression length exceeds the limit")
    expression = expression.translate(str.maketrans("×÷−^", "*/-^")).replace("^", "**")
    # A postfix percentage is division by 100. Preserve its binding inside products and powers.
    expression = re.sub(rf"(?<![\w.])({NUMBER.pattern})\s*%", r"(\1/100)", expression)
    if "%" in expression:
        raise ValueError("Use a numeric literal before %")
    expression = expression.strip()
    approximate = False

    def evaluate(node: ast.AST, depth: int) -> Decimal:
        nonlocal approximate
        if depth > 16:
            raise ValueError("Expression nesting exceeds the limit")
        if isinstance(node, ast.Constant):
            literal = ast.get_source_segment(expression, node) or ""
            if not NUMBER.fullmatch(literal) or len(literal) > 40:
                raise ValueError("Unsupported numeric literal")
            value = Decimal(literal)
            decimal_value(value, False)
            return value
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = evaluate(node.operand, depth + 1)
            return value.copy_negate() if isinstance(node.op, ast.USub) else value
        if isinstance(node, ast.BinOp):
            left = evaluate(node.left, depth + 1)
            right = evaluate(node.right, depth + 1)
            operation = OPERATORS.get(type(node.op))
            if operation is not None:
                return operation(left, right)
            if isinstance(node.op, ast.Pow) and right == int(right) and abs(right) <= 120:
                return left ** int(right)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
            values = [evaluate(arg, depth + 1) for arg in node.args]
            name = node.func.id
            if name in {"mean", "median"} and values:
                if name == "mean":
                    return sum(values, Decimal(0)) / len(values)
                ordered = sorted(values)
                middle = len(ordered) // 2
                return (ordered[(len(ordered) - 1) // 2] + ordered[middle]) / 2
            if name == "round" and len(values) in {1, 2}:
                places = values[1] if len(values) == 2 else Decimal(0)
                if abs(places) <= 28 and places == int(places):
                    return values[0].quantize(Decimal(1).scaleb(-int(places)))
            if len(values) == 1:
                if name == "sqrt":
                    return values[0].sqrt()
                if name == "abs":
                    return values[0].copy_abs()
                if name in MATH_FUNCTIONS:
                    approximate = True
                    return Decimal(str(MATH_FUNCTIONS[name](float(values[0]))))
        raise ValueError("Unsupported mathematical operation")

    try:
        root = ast.parse(expression, mode="eval")
        if sum(1 for _ in ast.walk(root)) > 96:
            raise ValueError("Expression complexity exceeds the limit")
        with localcontext(prec=50, Emax=120, Emin=-120) as context:
            value = evaluate(root.body, 0)
            return decimal_value(value, approximate or context.flags[Inexact])
    except (SyntaxError, DecimalException, RecursionError, OverflowError) as exc:
        raise ValueError("Invalid or out-of-range calculation") from exc


def direct_expression(text: str) -> str | None:
    expression = text.strip().removesuffix("?").removesuffix("=").strip()
    if (
        len(expression) > MAX_EXPRESSION
        or not ARITHMETIC.fullmatch(expression)
        or not re.search(r"[0-9][ \t)]*[+*/^%×÷−-]", expression)
        or DATE.fullmatch(expression)
    ):
        return None
    return expression


def direct_calculation(text: str) -> str | None:
    expression = direct_expression(text)
    if expression is None:
        return None
    try:
        result = calculate(expression)
    except ValueError:
        return "Не удалось вычислить выражение. Проверьте запись и допустимый диапазон чисел."
    return f"≈ {result.value}" if result.approximate else result.value
