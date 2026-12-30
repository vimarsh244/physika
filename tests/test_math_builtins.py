import math

import pytest
import torch

from tests.conftest import run_phyk, type_errors


@pytest.mark.parametrize("name", [
    "tan", "asin", "acos", "atan", "sinh", "cosh", "erf", "log10", "floor",
    "ceil"
])
def test_elementwise(name):
    """Functions of one number accept numbers and arrays."""
    ns = run_phyk(f"a = {name}(0.3)\n"
                  f"def f(x: ℝ[n]): ℝ[n]:\n    return {name}(x)\n"
                  "b = f([0.3, 0.3])\n")
    expected = getattr(math, name)(0.3)
    assert float(ns["a"]) == pytest.approx(expected, rel=1e-6)
    assert ns["b"].tolist() == pytest.approx([expected] * 2, rel=1e-6)


@pytest.mark.parametrize("expr, expected", [
    ("sum(A, 0)", [5.0, 7.0, 9.0]),
    ("sum(A, 1)", [6.0, 15.0]),
    ("sum(A, -1)", [6.0, 15.0]),
    ("mean(A, 1)", [2.0, 5.0]),
    ("sum(A)", 21.0),
    ("min(A)", 1.0),
    ("max(A)", 6.0),
    ("max(A, 3.5)", [[3.5, 3.5, 3.5], [4.0, 5.0, 6.0]]),
    ("min(2.0, 3.0)", 2.0),
    ("prod(A)", 720.0),
    ("cumsum(A[0])", [1.0, 3.0, 6.0]),
    ("argmax(A[1])", 2),
    ("argmin(A[1])", 0),
    ("sign(-2.0)", -1.0),
    ("linspace(0.0, 2.0, 3)", [0.0, 1.0, 2.0]),
    ("linspace(1.0, 2.0, 1)", [1.0]),
])
def test_values(expr, expected):
    """Reductions, comparisons and grids."""
    src = f"A : ℝ[2,3] = [[1.0,2.0,3.0],[4.0,5.0,6.0]]\nx = {expr}\n"
    assert type_errors(src) == []
    value = run_phyk(src)["x"]
    assert torch.allclose(
        torch.as_tensor(value, dtype=torch.float32).cpu(),
        torch.tensor(expected, dtype=torch.float32))


def test_conj():
    """The conjugate of a complex number."""
    z = run_phyk("z : ℂ = 1.0 + 2.0j\nw = conj(z)\n")["w"]
    assert complex(z) == 1 - 2j


def test_symbols():
    """The functions also take symbolic expressions."""
    import sympy
    ns = run_phyk("x : Symbol\ny = diff(tan(x), x)\n")
    x = ns["x"]
    assert sympy.simplify(ns["y"] - 1 / sympy.cos(x)**2) == 0


def test_gradient():
    """The functions are differentiable."""
    ns = run_phyk("def f(x: ℝ): ℝ:\n    return atan(x)\n"
                  "x : ℝ = 2.0\ng = grad(f(x), x)\n")
    assert float(ns["g"]) == pytest.approx(0.2)


def test_result_types():
    """The checker knows the shapes of the results."""
    head = "A : ℝ[2,3] = [[1.0,2.0,3.0],[4.0,5.0,6.0]]\n"
    assert type_errors(head + "x : ℝ[3] = sum(A, 0)\n") == []
    assert type_errors(head + "x : ℝ[2] = sum(A, 0)\n") != []
    assert type_errors(head + "x : ℝ[3] = tan(A)\n") != []
    assert type_errors("x : ℝ[4] = linspace(0.0, 1.0, 5)\n") != []
    assert "out of range" in type_errors(head + "x = sum(A, 2)\n")[0]
    assert "expects 3 args" in type_errors("x = linspace(0.0, 1.0)\n")[0]


def test_own_definition_wins():
    """A program can define a function with one of the names."""
    ns = run_phyk("def sign(x: ℝ): ℝ:\n    return 10.0 * x\n"
                  "a = sign(3.0)\n")
    assert ns["a"] == 30.0
