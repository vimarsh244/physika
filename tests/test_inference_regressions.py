"""Regression tests for PHY-10, PHY-11 and PHY-15."""

import pytest

from tests.conftest import run_phyk, type_errors


def test_foreign_tensor_arithmetic() -> None:
    source = ("s = [1.0,2.0]\n"
              "c = torch.cumsum(s,0) / 2.0\n"
              "x = c[1]\n"
              "v = 2.0 * torch.cumsum(s,0)\n"
              "y = v[1]\n")
    assert type_errors(source) == []
    ns = run_phyk(source)
    assert ns["x"] == 1.5
    assert ns["y"] == 6.0


def test_foreign_complex_arithmetic() -> None:
    source = ("def f(z: ℂ): ℂ:\n"
              "    q: ℂ = 2.0 * torch.conj(z)\n"
              "    return q\n"
              "x = f(torch.tensor(2.0+1j))\n")
    assert type_errors(source) == []
    assert run_phyk(source)["x"] == 4 - 2j


@pytest.mark.parametrize("name, expected", [("real", 2), ("imag", 1)])
def test_complex_projection(name: str, expected: int) -> None:
    source = ("def f(z: ℂ): ℝ:\n"
              f"    return {name}(z)\n"
              "x = f(torch.tensor(2.0+1j))\n")
    assert type_errors(source) == []
    assert run_phyk(source)["x"] == expected
    assert type_errors(source.replace("): ℝ:", "): ℂ:"))


def test_projection_preserves_rank() -> None:
    source = ("def f(z: ℂ[2]): ℝ[2]:\n"
              "    return real(z)\n"
              "x = f([2.0+1j,3.0+4j])\n")
    assert type_errors(source) == []
    assert run_phyk(source)["x"].tolist() == [2.0, 3.0]
    assert type_errors(source.replace("ℝ[2]", "ℝ[3]"))


@pytest.mark.parametrize("condition", ["j == 1", "j > 0.5", "1.5 > j"])
@pytest.mark.parametrize("result", ["a", "torch.tensor(a).item()"])
def test_numeric_comparison(condition: str, result: str) -> None:
    source = ("def f(): ℝ:\n"
              "    a: ℝ = 0.0\n"
              "    for j : ℕ(4):\n"
              f"        if {condition}:\n"
              "            a = 1.0\n"
              f"    return {result}\n"
              "x = f()\n")
    assert type_errors(source) == []
    assert run_phyk(source)["x"] == 1.0


def test_foreign_reduction_in_comparison() -> None:
    source = """def f(x: ℝ[2]): ℝ:
    c = torch.cumsum(x, 0) / 2.0
    best: ℝ = 100.0
    for j : ℕ(2):
        u = c[j] * 2.0
        if u < best:
            best = u
    return best
v = f([2.0, 4.0])
"""
    assert type_errors(source) == []
    assert run_phyk(source)["v"] == 2
