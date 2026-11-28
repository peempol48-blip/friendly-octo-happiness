"""E5 formula language: whitelist parsing, limits, canonical form, history length."""

import pytest

from src.config import load_config
from src.mining.dsl import DSLError, Node, ast_hash, canonical, complexity, parse, validate
from src.paths import REPO

M = load_config(REPO / "config" / "experiment.yaml").mining


def test_valid_formula_parses_to_a_tree():
    n = parse("-ts_sum(ret, 21) / ts_std(ret, 63)")
    assert isinstance(n, Node) and n.op == "div"
    assert n.args[0].op == "neg" and n.args[0].args[0].op == "ts_sum"
    validate(n, M)


@pytest.mark.parametrize("expr", [
    "foo(ret, 5)",                 # unknown operator
    "close",                       # unknown field
    "ret.mean()",                  # attribute access
    "ts_mean(ret, n=5)",           # keyword
    "(lambda x: x)(ret)",          # lambda
    "ret[0]",                      # subscript
    "ts_mean(ret)",                # wrong arity
    "__import__('os')",            # dunder call
    "ts_mean(ret, 5) ** 2",        # power not allowed
    "ret > 0",                     # comparison
])
def test_rejects_anything_outside_the_whitelist(expr):
    with pytest.raises(DSLError):
        validate(parse(expr), M)


@pytest.mark.parametrize("expr, why", [
    ("delay(adj_close, 0)", "window"),
    ("ts_mean(ret, 2.5)", "window"),
    ("ts_mean(ret, 300)", "window"),
    ("ts_mean(ret, ts_sum(ret, 5))", "window"),
    ("winsor(ret, 0.7)", "winsor"),
    ("abs(abs(abs(abs(abs(abs(ret))))))", "depth"),
    ("ret * 2 + ret * 3 + ret * 4 + ret * 5", "constants"),
    ("1 + 2", "field"),
])
def test_limits(expr, why):
    with pytest.raises(DSLError) as e:
        validate(parse(expr), M)
    assert why in str(e.value)


def test_length_limit():
    long_expr = " + ".join(["ts_mean(ret, 5)"] * 20)
    with pytest.raises(DSLError) as e:
        validate(parse(long_expr), M)
    assert "length" in str(e.value)


def test_same_formula_written_differently_has_the_same_hash():
    a = parse("ts_mean(ret,5)+rank(volume)")
    b = parse("rank(volume) + ts_mean(ret, 5)")
    assert canonical(a) == canonical(b) and ast_hash(a) == ast_hash(b)
    c = parse("rank(volume) - ts_mean(ret, 5)")
    assert ast_hash(c) != ast_hash(a)
    d = parse("ts_mean(ret, 5.0) + rank(volume)")
    assert ast_hash(d) == ast_hash(a)


def test_complexity_and_history():
    c = complexity(parse("ts_mean(delay(adj_close, 5), 10)"))
    assert c["history"] == 15 and c["max_window"] == 10 and c["depth"] == 3 and c["n_consts"] == 0
    assert complexity(parse("-ts_sum(ret, 21)"))["history"] == 22
    assert complexity(parse("ts_corr(ret, volume, 63) * 0.5"))["n_consts"] == 1
