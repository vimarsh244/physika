"""``grad`` of an expression, and not only of ``f(x)``."""
import math

import pytest
import torch

from tests.conftest import run_phyk

DEFS = """
def f(x: ℝ): ℝ:
    return x**3
def scaled(x: ℝ, k: ℝ): ℝ:
    return k * x**2
"""

CASES = [
    ("sin(x)", math.cos(0.5)),
    ("exp(2.0 * x)", 2 * math.exp(1.0)),
    ("f(2.0 * x)", 6.0),
    ("f(f(x))", 9 * 0.5**8),
    ("scaled(sin(x), 3.0)", 6 * math.sin(0.5) * math.cos(0.5)),
    ("x**2 + cos(x)", 1.0 - math.sin(0.5)),
    ("f(x)", 0.75),
]


@pytest.mark.parametrize("expr, expected", CASES)
def test_top_level(expr, expected):
    """At program level."""
    ns = run_phyk(f"{DEFS}x : ℝ = 0.5\ng = grad({expr}, x)\n")
    assert float(ns["g"]) == pytest.approx(expected, rel=1e-5)


@pytest.mark.parametrize("expr, expected", CASES)
def test_in_function(expr, expected):
    """In a function, whose argument is a plain number."""
    ns = run_phyk(f"{DEFS}def slope(x: ℝ): ℝ:\n"
                  f"    return grad({expr}, x)\n"
                  "g = slope(0.5)\n")
    assert float(ns["g"]) == pytest.approx(expected, rel=1e-5)


def test_indexed_variable():
    """The variable can be read through a subscript."""
    ns = run_phyk("def f(a: ℝ): ℝ:\n"
                  "    return a**2\n"
                  "def slope(x: ℝ[2]): ℝ[2]:\n"
                  "    return grad(f(x[0] * x[1]), x)\n"
                  "g = slope([2.0, 3.0])\n")
    assert torch.allclose(ns["g"].cpu(), torch.tensor([36.0, 24.0]))


def test_loop_variable_hides_the_variable():
    """A loop variable of the same name is another variable."""
    ns = run_phyk("def total(a: ℝ[3], y: ℝ): ℝ:\n"
                  "    return sum(a) * y\n"
                  "x : ℝ = 2.0\n"
                  "g = grad(total(for x : ℕ(3) → 1.0 * x, x), x)\n")
    assert float(ns["g"]) == pytest.approx(3.0)


def test_stored_result_keeps_its_graph():
    """Other variables may depend on ``x``: this is the total derivative."""
    ns = run_phyk("x : ℝ = 2.0\ny = x**2\n"
                  "a = grad(y, x)\nb = grad(y * x, x)\n")
    assert float(ns["a"]) == pytest.approx(4.0)
    assert float(ns["b"]) == pytest.approx(12.0)
