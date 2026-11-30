"""E5 formula language. Formulas are parsed with Python's `ast` in eval mode and only a whitelist of node
types, fields and operators is accepted, so no formula can run code. Every operator looks backwards only."""

from __future__ import annotations

import ast
import hashlib
from dataclasses import dataclass

FIELDS = ("adj_close", "adj_open", "adj_high", "adj_low", "volume", "ret")
# name -> (arity, positions of window arguments)
OPERATORS: dict[str, tuple[int, tuple[int, ...]]] = {
    "abs": (1, ()), "log": (1, ()), "sign": (1, ()),
    "delay": (2, (1,)), "delta": (2, (1,)),
    "ts_mean": (2, (1,)), "ts_std": (2, (1,)), "ts_min": (2, (1,)), "ts_max": (2, (1,)),
    "ts_sum": (2, (1,)), "ts_rank": (2, (1,)), "ts_zscore": (2, (1,)),
    "ts_corr": (3, (2,)),
    "rank": (1, ()), "zscore": (1, ()), "winsor": (2, ()),
}
BINARY = {ast.Add: "add", ast.Sub: "sub", ast.Mult: "mul", ast.Div: "div"}
COMMUTATIVE = {"add", "mul"}
MIN_WINDOW = {"delay": 1, "delta": 1}  # every other ts_* operator needs at least 2 rows


class DSLError(Exception):
    pass


@dataclass(frozen=True)
class Node:
    op: str              # operator name, "add/sub/mul/div/neg", "field" or "const"
    args: tuple = ()
    value: object = None  # field name or numeric constant


def _num(x) -> float:
    return float(x)


def _convert(n: ast.AST) -> Node:
    if isinstance(n, ast.BinOp) and type(n.op) in BINARY:
        return Node(BINARY[type(n.op)], (_convert(n.left), _convert(n.right)))
    if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
        return Node("neg", (_convert(n.operand),))
    if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.UAdd):
        return _convert(n.operand)
    if isinstance(n, ast.Name):
        if n.id not in FIELDS:
            raise DSLError(f"unknown name {n.id!r}; fields are {', '.join(FIELDS)}")
        return Node("field", (), n.id)
    if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
        return Node("const", (), _num(n.value))
    if isinstance(n, ast.Call):
        if not isinstance(n.func, ast.Name) or n.func.id not in OPERATORS:
            name = getattr(n.func, "id", type(n.func).__name__)
            raise DSLError(f"unknown operator {name!r}")
        if n.keywords:
            raise DSLError("keyword arguments are not allowed")
        arity, _w = OPERATORS[n.func.id]
        if len(n.args) != arity or any(isinstance(a, ast.Starred) for a in n.args):
            raise DSLError(f"{n.func.id} takes {arity} arguments")
        return Node(n.func.id, tuple(_convert(a) for a in n.args))
    raise DSLError(f"not allowed in a formula: {type(n).__name__}")


def parse(expr: str) -> Node:
    if not isinstance(expr, str) or not expr.strip():
        raise DSLError("empty formula")
    try:
        tree = ast.parse(expr.strip(), mode="eval")
    except SyntaxError as e:
        raise DSLError(f"syntax: {e.msg}") from e
    return _convert(tree.body)


def _fmt_const(v: float) -> str:
    return str(int(v)) if float(v).is_integer() else repr(float(v))


def canonical(node: Node) -> str:
    if node.op == "field":
        return str(node.value)
    if node.op == "const":
        return _fmt_const(node.value)
    parts = [canonical(a) for a in node.args]
    if node.op in COMMUTATIVE:
        parts = sorted(parts)
    return f"{node.op}({','.join(parts)})"


def ast_hash(node: Node) -> str:
    return hashlib.sha256(canonical(node).encode("utf-8")).hexdigest()[:16]


def _walk(node: Node, window_arg: bool = False):
    yield node, window_arg
    wpos = OPERATORS.get(node.op, (0, ()))[1]
    for i, a in enumerate(node.args):
        yield from _walk(a, i in wpos)


def _depth(node: Node) -> int:
    return 1 + max((_depth(a) for a in node.args), default=0)


def _history(node: Node) -> int:
    """Daily rows needed up to and including T to compute the value at T."""
    if node.op == "field":
        return 2 if node.value == "ret" else 1
    if node.op == "const":
        return 1
    if node.op in ("delay", "delta"):
        return _history(node.args[0]) + int(node.args[1].value)
    if node.op == "ts_corr":
        return max(_history(node.args[0]), _history(node.args[1])) + int(node.args[2].value) - 1
    if node.op.startswith("ts_"):
        return _history(node.args[0]) + int(node.args[1].value) - 1
    return max(_history(a) for a in node.args if a.op != "const") if any(a.op != "const" for a in node.args) else 1


# Unit rule (prereg Addendum E5 "Unit rule", E7.2). Prices and volume in the panel are back-adjusted as of the
# download date, so a level dated T already contains every later split and dividend. Only values that do not
# change when a stock's whole price or volume history is rescaled by a constant may be ranked across stocks.
_KEEP_UNIT = {"neg", "abs", "delay", "delta", "ts_mean", "ts_min", "ts_max", "ts_sum", "ts_std"}
_UNITLESS_FOR_ANY_INPUT = {"ts_rank", "ts_zscore", "ts_corr", "sign"}
_NEEDS_UNITLESS = {"log", "rank", "zscore", "winsor"}


def _unit_name(u: tuple[int, int]) -> str:
    if u == (0, 0):
        return "a unitless value"
    parts = [f"{n}^{k}" if k != 1 else n for n, k in (("price", u[0]), ("volume", u[1])) if k]
    return "a " + " * ".join(parts) + " level"


def unit(node: Node) -> tuple[int, int]:
    """(price exponent, volume exponent) of a formula; raises DSLError when units do not combine."""
    if node.op == "field":
        return (0, 0) if node.value == "ret" else (0, 1) if node.value == "volume" else (1, 0)
    if node.op == "const":
        return (0, 0)
    us = [unit(a) for a in node.args]
    if node.op in _UNITLESS_FOR_ANY_INPUT:
        return (0, 0)
    if node.op in ("add", "sub"):
        if us[0] != us[1]:
            raise DSLError(f"unit: cannot add or subtract {_unit_name(us[0])} and {_unit_name(us[1])}")
        return us[0]
    if node.op == "mul":
        return (us[0][0] + us[1][0], us[0][1] + us[1][1])
    if node.op == "div":
        return (us[0][0] - us[1][0], us[0][1] - us[1][1])
    if node.op in _NEEDS_UNITLESS:
        if us[0] != (0, 0):
            raise DSLError(f"unit: {node.op} needs a unitless input, got {_unit_name(us[0])}; "
                           "use a ratio within the same stock, e.g. x / ts_mean(x, n)")
        return (0, 0)
    if node.op in _KEEP_UNIT:
        return us[0]
    raise DSLError(f"unit: no rule for operator {node.op}")


def complexity(node: Node) -> dict:
    windows, consts, fields = [], 0, 0
    for n, is_window in _walk(node):
        if n.op == "const":
            if is_window:
                windows.append(n.value)
            else:
                consts += 1
        elif n.op == "field":
            fields += 1
    windows_ok = all(float(w).is_integer() for w in windows)
    return {"length": len(canonical(node)), "depth": _depth(node), "n_consts": consts,
            "max_window": int(max(windows)) if windows and windows_ok else (max(windows) if windows else 0),
            "history": _history(node) if windows_ok else None, "n_fields": fields}


def validate(node: Node, mcfg) -> None:
    """Raise DSLError with the reason when a formula breaks a limit."""
    for n, _ in _walk(node):
        if n.op in OPERATORS:
            for i in OPERATORS[n.op][1]:
                w = n.args[i]
                if w.op != "const" or not float(w.value).is_integer():
                    raise DSLError(f"window of {n.op} must be a whole number constant")
                lo = MIN_WINDOW.get(n.op, 2)
                if not lo <= int(w.value) <= mcfg.max_window:
                    raise DSLError(f"window of {n.op} must be {lo}..{mcfg.max_window}, got {int(w.value)}")
            if n.op == "winsor":
                p = n.args[1]
                if p.op != "const" or not 0 < p.value < 0.5:
                    raise DSLError("winsor level must be a constant between 0 and 0.5")
    c = complexity(node)
    if c["n_fields"] == 0:
        raise DSLError("formula uses no field (constant)")
    if c["length"] > mcfg.max_len:
        raise DSLError(f"length {c['length']} > {mcfg.max_len}")
    if c["depth"] > mcfg.max_depth:
        raise DSLError(f"depth {c['depth']} > {mcfg.max_depth}")
    if c["n_consts"] > mcfg.max_consts:
        raise DSLError(f"constants {c['n_consts']} > {mcfg.max_consts}")
    u = unit(node)
    if u != (0, 0):
        raise DSLError(f"unit: the formula's value is {_unit_name(u)}, which depends on later splits and dividends; "
                       "use a ratio within the same stock, e.g. x / ts_mean(x, n)")
