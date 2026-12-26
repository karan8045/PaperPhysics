"""Strict AST-based mathematical expression parser and evaluator.

This module intentionally avoids ``eval()``, ``exec()``, and ``sympy.sympify()``
so untrusted user strings (for example custom forcing functions ``F(t)`` or
parameter expressions) can never execute arbitrary code or trigger resource
exhaustion.
"""

from __future__ import annotations

import ast
import math
from typing import Callable, Collection, Mapping, Sequence

import sympy as sp

MAX_EXPRESSION_LENGTH = 256
MAX_AST_DEPTH = 20
MAX_AST_NODES = 100
MAX_EXPONENT = 100.0
MAX_ABS_BASE_FOR_POWER = 1e100
MAX_ABS_RESULT = 1e300

ALLOWED_CONSTANTS: dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
    "tau": math.tau,
}

ALLOWED_FUNCTIONS: dict[str, Callable[[float], float]] = {
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "exp": math.exp,
    "log": math.log,
    "sqrt": math.sqrt,
    "abs": abs,
}

_SYMPY_CONSTANTS: dict[str, sp.Expr] = {
    "pi": sp.pi,
    "e": sp.E,
    "tau": 2 * sp.pi,
}

_SYMPY_FUNCTIONS: dict[str, Callable[[sp.Expr], sp.Expr]] = {
    "sin": sp.sin,
    "cos": sp.cos,
    "tan": sp.tan,
    "exp": sp.exp,
    "log": sp.log,
    "sqrt": sp.sqrt,
    "abs": sp.Abs,
}

_ALLOWED_BINOPS = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)
_ALLOWED_UNARYOPS = (ast.UAdd, ast.USub)


def _is_safe_identifier(name: str) -> bool:
    return bool(name) and name.isidentifier() and not name.startswith("_")


def _check_finite(value: float, context: str = "result") -> float:
    if isinstance(value, complex) or not math.isfinite(value):
        raise ValueError(f"Expression produced a non-finite {context}.")
    if abs(value) > MAX_ABS_RESULT:
        raise ValueError(f"Expression {context} exceeds safe numerical bounds.")
    return float(value)


def _validate_node(
    node: ast.AST,
    allowed_names: set[str],
    depth: int,
    node_count: list[int],
) -> None:
    node_count[0] += 1
    if node_count[0] > MAX_AST_NODES:
        raise ValueError(f"Expression is too complex (exceeds {MAX_AST_NODES} AST nodes).")
    if depth > MAX_AST_DEPTH:
        raise ValueError(f"Expression nesting exceeds maximum depth of {MAX_AST_DEPTH}.")

    if isinstance(node, ast.Expression):
        _validate_node(node.body, allowed_names, depth + 1, node_count)
        return

    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValueError(f"Disallowed constant type: {type(node.value).__name__}.")
        _check_finite(float(node.value), context="constant")
        return

    if isinstance(node, ast.Name):
        if not isinstance(node.ctx, ast.Load):
            raise ValueError("Only variable reads are allowed.")
        if not _is_safe_identifier(node.id):
            raise ValueError(f"Disallowed identifier: {node.id!r}.")
        if node.id not in allowed_names:
            raise ValueError(f"Unknown or disallowed variable/constant: {node.id!r}.")
        return

    if isinstance(node, ast.UnaryOp):
        if not isinstance(node.op, _ALLOWED_UNARYOPS):
            raise ValueError(f"Disallowed unary operator: {type(node.op).__name__}.")
        _validate_node(node.operand, allowed_names, depth + 1, node_count)
        return

    if isinstance(node, ast.BinOp):
        if not isinstance(node.op, _ALLOWED_BINOPS):
            raise ValueError(f"Disallowed binary operator: {type(node.op).__name__}.")
        _validate_node(node.left, allowed_names, depth + 1, node_count)
        _validate_node(node.right, allowed_names, depth + 1, node_count)
        # Guard against trivially huge literal exponents even before evaluation
        if isinstance(node.op, ast.Pow) and isinstance(node.right, ast.Constant):
            if abs(float(node.right.value)) > MAX_EXPONENT:
                raise ValueError(
                    f"Exponent magnitude exceeds safe limit ({MAX_EXPONENT})."
                )
        if isinstance(node.op, ast.Pow) and isinstance(node.right, ast.UnaryOp):
            if isinstance(node.right.operand, ast.Constant):
                if abs(float(node.right.operand.value)) > MAX_EXPONENT:
                    raise ValueError(
                        f"Exponent magnitude exceeds safe limit ({MAX_EXPONENT})."
                    )
        return

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name):
            raise ValueError("Only direct calls to allowlisted math functions are permitted.")
        func_name = node.func.id
        if func_name not in ALLOWED_FUNCTIONS:
            raise ValueError(f"Disallowed function call: {func_name!r}.")
        if node.keywords:
            raise ValueError("Keyword arguments are not permitted in math expressions.")
        if len(node.args) != 1:
            raise ValueError(f"Function {func_name!r} expects exactly 1 argument.")
        _validate_node(node.args[0], allowed_names, depth + 1, node_count)
        return

    raise ValueError(f"Disallowed expression syntax: {type(node).__name__}.")


def validate_expression(
    expr: str,
    allowed_variables: Collection[str] = (),
) -> ast.Expression:
    """Parse and validate a mathematical expression string into an AST.

    Raises ``ValueError`` for any unsafe, malformed, or overly complex input.
    """
    if not isinstance(expr, str):
        raise ValueError("Expression must be a string.")
    stripped = expr.strip()
    if not stripped:
        raise ValueError("Expression must not be empty.")
    if len(stripped) > MAX_EXPRESSION_LENGTH:
        raise ValueError(f"Expression exceeds maximum length of {MAX_EXPRESSION_LENGTH} characters.")
    if "\n" in stripped or "\r" in stripped or ";" in stripped:
        raise ValueError("Multi-line or multi-statement expressions are not permitted.")

    paren_depth = 0
    for ch in stripped:
        if ch == "(":
            paren_depth += 1
            if paren_depth > MAX_AST_DEPTH:
                raise ValueError(
                    f"Expression nesting exceeds maximum depth of {MAX_AST_DEPTH}."
                )
        elif ch == ")":
            paren_depth -= 1
            if paren_depth < 0:
                raise ValueError("Unbalanced parentheses in mathematical expression.")
    if paren_depth != 0:
        raise ValueError("Unbalanced parentheses in mathematical expression.")

    clean_vars: set[str] = set()
    for var in allowed_variables:
        if not isinstance(var, str) or not _is_safe_identifier(var):
            raise ValueError(f"Invalid variable name: {var!r}.")
        if var in ALLOWED_FUNCTIONS:
            raise ValueError(f"Variable name {var!r} conflicts with an allowed function.")
        clean_vars.add(var)

    allowed_names = set(ALLOWED_CONSTANTS.keys()) | clean_vars

    try:
        tree = ast.parse(stripped, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Invalid mathematical expression syntax: {exc.msg}.") from exc

    _validate_node(tree, allowed_names, depth=0, node_count=[0])
    return tree


def _eval_node(node: ast.AST, env: Mapping[str, float]) -> float:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body, env)

    if isinstance(node, ast.Constant):
        return _check_finite(float(node.value), context="constant")

    if isinstance(node, ast.Name):
        return _check_finite(env[node.id], context=f"variable {node.id!r}")

    if isinstance(node, ast.UnaryOp):
        operand = _eval_node(node.operand, env)
        if isinstance(node.op, ast.UAdd):
            return operand
        if isinstance(node.op, ast.USub):
            return _check_finite(-operand)

    if isinstance(node, ast.BinOp):
        left = _eval_node(node.left, env)
        right = _eval_node(node.right, env)
        try:
            if isinstance(node.op, ast.Add):
                return _check_finite(left + right)
            if isinstance(node.op, ast.Sub):
                return _check_finite(left - right)
            if isinstance(node.op, ast.Mult):
                return _check_finite(left * right)
            if isinstance(node.op, ast.Div):
                if right == 0.0:
                    raise ValueError("Division by zero in mathematical expression.")
                return _check_finite(left / right)
            if isinstance(node.op, ast.Pow):
                if abs(right) > MAX_EXPONENT:
                    raise ValueError(
                        f"Exponent magnitude ({abs(right):.3g}) exceeds safe limit ({MAX_EXPONENT})."
                    )
                if left == 0.0 and right < 0.0:
                    raise ValueError("Zero raised to a negative power is undefined.")
                if left < 0.0 and not right.is_integer():
                    raise ValueError("Negative base raised to a non-integer exponent is not real.")
                if abs(left) > MAX_ABS_BASE_FOR_POWER and right > 1.0:
                    raise ValueError("Power base exceeds safe numerical bounds.")
                # Check log magnitude before calling ** to avoid runaway float ops
                if left != 0.0 and right > 0.0:
                    if right * math.log10(abs(left)) > 300.0:
                        raise ValueError("Power result exceeds safe numerical bounds.")
                return _check_finite(left ** right)
        except OverflowError as exc:
            raise ValueError("Mathematical expression overflowed floating-point limits.") from exc
        except ZeroDivisionError as exc:
            raise ValueError("Division by zero in mathematical expression.") from exc

    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        func_name = node.func.id
        arg = _eval_node(node.args[0], env)
        if func_name == "sqrt" and arg < 0.0:
            raise ValueError("Square root of a negative number is not real.")
        if func_name == "log" and arg <= 0.0:
            raise ValueError("Logarithm argument must be strictly positive.")
        if func_name == "exp" and arg > 700.0:
            raise ValueError("Exponential argument exceeds safe floating-point bounds.")
        try:
            result = ALLOWED_FUNCTIONS[func_name](arg)
        except (OverflowError, ValueError) as exc:
            raise ValueError(f"Domain error in {func_name}({arg}): {exc}") from exc
        return _check_finite(result, context=f"{func_name} result")

    raise ValueError(f"Unsupported AST node during evaluation: {type(node).__name__}.")


def _build_env(variables: Mapping[str, float] | None) -> dict[str, float]:
    env = dict(ALLOWED_CONSTANTS)
    if variables:
        for name, val in variables.items():
            if not isinstance(name, str) or not _is_safe_identifier(name):
                raise ValueError(f"Invalid variable name: {name!r}.")
            if name in ALLOWED_FUNCTIONS:
                raise ValueError(f"Variable name {name!r} conflicts with an allowed function.")
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise ValueError(f"Variable {name!r} must be a real number.")
            env[name] = _check_finite(float(val), context=f"variable {name!r}")
    return env


def safe_eval(expr: str, variables: Mapping[str, float] | None = None) -> float:
    """Safely evaluate a mathematical expression string using a strict AST walker."""
    var_keys = tuple(variables.keys()) if variables else ()
    tree = validate_expression(expr, allowed_variables=var_keys)
    env = _build_env(variables)
    return _eval_node(tree, env)


def compile_safe_function(
    expr: str,
    variable_names: Sequence[str] = ("t",),
) -> Callable[..., float]:
    """Validate an expression once and return a callable safe evaluator."""
    var_tuple = tuple(variable_names)
    tree = validate_expression(expr, allowed_variables=var_tuple)

    def _fn(*args: float, **kwargs: float) -> float:
        if len(args) > len(var_tuple):
            raise ValueError(
                f"Expected at most {len(var_tuple)} positional arguments, got {len(args)}."
            )
        bound: dict[str, float] = {}
        for name, val in zip(var_tuple, args):
            bound[name] = val
        for name, val in kwargs.items():
            if name not in var_tuple:
                raise ValueError(f"Unexpected variable argument: {name!r}.")
            if name in bound:
                raise ValueError(f"Variable {name!r} supplied more than once.")
            bound[name] = val
        missing = [name for name in var_tuple if name not in bound]
        if missing:
            raise ValueError(f"Missing variable arguments: {', '.join(missing)}.")
        env = _build_env(bound)
        return _eval_node(tree, env)

    return _fn


def _ast_to_sympy(node: ast.AST, symbols_map: Mapping[str, sp.Symbol]) -> sp.Expr:
    if isinstance(node, ast.Expression):
        return _ast_to_sympy(node.body, symbols_map)

    if isinstance(node, ast.Constant):
        if isinstance(node.value, int):
            return sp.Integer(node.value)
        return sp.Float(node.value)

    if isinstance(node, ast.Name):
        if node.id in symbols_map:
            return symbols_map[node.id]
        if node.id in _SYMPY_CONSTANTS:
            return _SYMPY_CONSTANTS[node.id]
        raise ValueError(f"Unknown symbol {node.id!r} during SymPy conversion.")

    if isinstance(node, ast.UnaryOp):
        operand = _ast_to_sympy(node.operand, symbols_map)
        if isinstance(node.op, ast.UAdd):
            return operand
        if isinstance(node.op, ast.USub):
            return -operand

    if isinstance(node, ast.BinOp):
        left = _ast_to_sympy(node.left, symbols_map)
        right = _ast_to_sympy(node.right, symbols_map)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            return left / right
        if isinstance(node.op, ast.Pow):
            # Re-verify constant exponents cannot create gigantic SymPy powers
            if right.is_number and abs(complex(right.evalf())) > MAX_EXPONENT:
                raise ValueError(f"Exponent magnitude exceeds safe limit ({MAX_EXPONENT}).")
            return left ** right

    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        arg = _ast_to_sympy(node.args[0], symbols_map)
        return _SYMPY_FUNCTIONS[node.func.id](arg)

    raise ValueError(f"Unsupported AST node during SymPy conversion: {type(node).__name__}.")


def safe_to_sympy(
    expr: str,
    symbols_map: Mapping[str, sp.Symbol] | None = None,
) -> sp.Expr:
    """Convert an untrusted expression into a SymPy expression without ``sympify``."""
    sym_map = dict(symbols_map) if symbols_map else {}
    tree = validate_expression(expr, allowed_variables=sym_map.keys())
    return _ast_to_sympy(tree, sym_map)
