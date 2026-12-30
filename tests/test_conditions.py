"""``elif`` and conditions with ``and``, ``or`` and ``not``."""
import pytest

from tests.conftest import run_phyk, type_errors


def in_function(chain):
    """A chain whose branches assign, in a function."""
    return (f"def f(x: ℝ): ℝ:\n    y = 0.0\n{chain}    return y\n"
            "a = [f(2.0), f(0.5), f(-0.5), f(-2.0)]\n")


def indent(text, by):
    """Indent a block."""
    return "".join(" " * by + line + "\n" for line in text.splitlines())


CHAIN = """if x > 1.0:
    y = 1.0
elif x > 0.0:
    y = 2.0
elif x > -1.0:
    y = 3.0
else:
    y = 4.0
"""
NO_ELSE = CHAIN[:CHAIN.index("else:")]
PROGRAM_LOOP = ("a = [0.0, 0.0, 0.0, 0.0]\nv : ℝ[4] = [2.0, 0.5, -0.5, -2.0]\n"
                "for i : ℕ(4):\n")
FUNCTION_LOOP = ("def f(v: ℝ[4]): ℝ[4]:\n    a = [0.0, 0.0, 0.0, 0.0]\n"
                 "    for i : ℕ(4):\n")


def loop_chain(by):
    """The chain on elements of an array."""
    return indent(CHAIN.replace("x >", "v[i] >").replace("y =", "a[i] ="), by)


@pytest.mark.parametrize("source, expected", [
    (in_function(indent(CHAIN, 4)), [1, 2, 3, 4]),
    (in_function(indent(NO_ELSE, 4)), [1, 2, 3, 0]),
    (in_function("    z = 1.0\n" + indent(CHAIN, 4) + "    y = y + z\n"),
     [2, 3, 4, 5]),
    (PROGRAM_LOOP + loop_chain(4), [1, 2, 3, 4]),
    (FUNCTION_LOOP + loop_chain(8) +
     "    return a\na = f([2.0, 0.5, -0.5, -2.0])\n", [1, 2, 3, 4]),
])
def test_chain(source, expected):
    """The first branch whose condition holds runs, in every kind of block."""
    assert type_errors(source) == []
    assert run_phyk(source)["a"].tolist() == expected


@pytest.mark.parametrize("x, expected", [(2.0, 1), (0.5, 2), (-0.5, 3),
                                         (-2.0, 4)])
def test_program_level(x, expected):
    """At program level."""
    ns = run_phyk(f"x : ℝ = {x}\ny = 0.0\n{CHAIN}")
    assert float(ns["y"]) == expected


@pytest.mark.parametrize("before", ["", "    k = 2.0\n"])
@pytest.mark.parametrize(
    "end", ["    else:\n        return 4.0\n", "    return 4.0\n"])
def test_branches_that_return(before, end):
    """Every branch may return."""
    src = (f"def f(x: ℝ): ℝ:\n{before}    if x > 1.0:\n        return 1.0\n"
           "    elif x > 0.0:\n        return 2.0\n"
           f"    elif x > -1.0:\n        return 3.0\n{end}"
           "a = [f(2.0), f(0.5), f(-0.5), f(-2.0)]\n")
    assert type_errors(src) == []
    assert run_phyk(src)["a"].tolist() == [1, 2, 3, 4]


@pytest.mark.parametrize("condition, holds", [
    ("x > 0.0 and x < 1.0", lambda x: 0 < x < 1),
    ("x < 0.0 or x > 1.0", lambda x: x < 0 or x > 1),
    ("not x > 0.0", lambda x: not x > 0),
    ("not x > 0.0 and x > -1.0", lambda x: (not x > 0) and x > -1),
    ("x > 1.0 or x < 0.0 and x > -1.0", lambda x: x > 1 or (0 > x > -1)),
    ("(x > 1.0 or x < 0.0) and x > -1.0", lambda x:
     (x > 1 or x < 0) and (x > -1)),
    ("not (x > 0.0 and x < 1.0)", lambda x: not 0 < x < 1),
    ("(x + 1.0) * 2.0 > 1.0 and (x) < 1.0", lambda x: (x + 1) * 2 > 1 > x),
])
def test_joined_conditions(condition, holds):
    """Precedence is that of Python: not, and, or."""
    points = [2.0, 0.5, -0.5, -2.0]
    calls = ", ".join(f"f({x})" for x in points)
    src = (f"def f(x: ℝ): ℝ:\n    if {condition}:\n        return 1.0\n"
           f"    else:\n        return 0.0\na = [{calls}]\n")
    assert type_errors(src) == []
    assert run_phyk(src)["a"].tolist() == [float(holds(x)) for x in points]


def test_type_error_in_a_joined_condition():
    """Each comparison is still checked."""
    errors = type_errors("v : ℝ[2] = [1.0, 2.0]\ndef f(v: ℝ[2], x: ℝ): ℝ:\n"
                         "    if x > 0.0 and v > x:\n        return 1.0\n"
                         "    else:\n        return 0.0\n")
    assert len(errors) == 1 and "not comparable" in errors[0]


def test_second_condition_is_evaluated_only_if_needed():
    """An index can be guarded by the condition before it."""
    ns = run_phyk("def f(v: ℝ[2], k: ℕ): ℝ:\n"
                  "    if k < 2 and v[k] > 0.0:\n        return 1.0\n"
                  "    else:\n        return 0.0\na = f([1.0, 2.0], 5)\n")
    assert float(ns["a"]) == 0.0
