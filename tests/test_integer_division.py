import pytest
import torch

from tests.conftest import run_phyk, type_errors


@pytest.mark.parametrize("expr, value", [
    ("7 // 2", 3),
    ("-7 // 2", -4),
    ("7.5 // 2", 3.0),
    ("2 + 9 // 2 * 3", 14),
    ("17 // 5 * 5 + 17 % 5", 17),
])
def test_program_level(expr, value):
    """``//`` floors and binds as tightly as ``*`` and ``/``."""
    assert run_phyk(f"a = {expr}\n")["a"] == value


def test_function_level():
    """A function can floor scalars, tensors and loop indices."""
    ns = run_phyk("def half(n: ℕ): ℕ:\n"
                  "    return n // 2\n"
                  "def cells(x: ℝ[n]): ℝ[n]:\n"
                  "    return x // 2.0\n"
                  "def pairs(x: ℝ[4]): ℝ[4]:\n"
                  "    return for i : ℕ(4) → x[i // 2]\n"
                  "a = half(9)\n"
                  "b = cells([1.0, 2.5, -3.0])\n"
                  "c = pairs([10.0, 20.0, 30.0, 40.0])\n")
    assert ns["a"] == 4
    assert torch.equal(ns["b"].cpu(), torch.tensor([0.0, 1.0, -2.0]))
    assert torch.equal(ns["c"].cpu(), torch.tensor([10.0, 10.0, 20.0, 20.0]))


def test_type_checking():
    """Floor division is a known expression and checks shapes."""
    assert type_errors("def half(n: ℕ): ℕ:\n    return n // 2\n") == []
    errors = type_errors("x : ℝ[3] = [1.0, 2.0, 3.0]\n"
                         "y : ℝ[2] = [1.0, 2.0]\n"
                         "z = x // y\n")
    assert any("Shape mismatch in intdiv" in e for e in errors)
