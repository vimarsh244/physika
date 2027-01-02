"""
Lowering of for-expressions.

The results are those of a loop variable that is a new 0-d tensor in every
iteration. Only the number of tensors created on the way changes.
"""

import pytest
import torch

from physika.codegen import from_ast_to_torch
from physika.runtime import DEVICE, _loop_range
from tests.conftest import run_phyk
from tests.test_codegen import parse_source_to_ast


def loop_value(j):
    """The loop variable as every iteration used to create it."""
    return torch.tensor(float(j), device=DEVICE)


def generated(source):
    """Generated program without the header."""
    code = from_ast_to_torch(parse_source_to_ast(source), print_code=False)
    return code.split("# === Program ===\n")[1]


# Expressions on which a Python number would round, overflow or raise
# differently from a tensor.
BODIES = {
    "j": lambda j: j,
    "j / 3.0 * 3.0": lambda j: j / 3.0 * 3.0,
    "1.0 / j": lambda j: 1.0 / j,
    "j ** 0.5": lambda j: j**0.5,
    "(j - 9.0) ** 0.5": lambda j: (j - 9.0)**0.5,
    "10.0 ** j": lambda j: 10.0**j,
    "(j - 9.0) % 4.0": lambda j: (j - 9.0) % 4.0,
    "j * 0.1 + 0.2": lambda j: j * 0.1 + 0.2,
    "-j": lambda j: -j,
    "exp(j)": torch.exp,
    "sin(j) * j": lambda j: torch.sin(j) * j,
}


@pytest.mark.parametrize("body", BODIES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_arithmetic_on_the_loop_variable(body, dtype):
    default = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        y = run_phyk(f"y: ℝ[60] = for j : ℕ(60) → {body}\n")["y"]
        expected = torch.stack(
            [BODIES[body](loop_value(j)) for j in range(60)])
    finally:
        torch.set_default_dtype(default)
    assert y.dtype == expected.dtype == dtype
    assert torch.equal(y.nan_to_num(-1.0), expected.nan_to_num(-1.0))
    assert torch.equal(y.isnan(), expected.isnan())


def test_loop_variable_is_a_tensor():
    y = run_phyk("y = for j : ℕ(3) → torch.ones_like(j) + j.sqrt()\n")["y"]
    expected = torch.arange(3.0, device=DEVICE).sqrt() + 1.0
    assert torch.allclose(y, expected)


def test_dtype_of_integer_operand():
    y = run_phyk("k = [1, 2, 3]\ny = for j : ℕ(3) → k[j]\n"
                 "z = for j : ℕ(3) → k[j] * j\n")
    assert y["y"].dtype == torch.int64
    assert y["z"].dtype == torch.get_default_dtype()
    assert y["z"].tolist() == [0.0, 2.0, 6.0]


def test_gradient_through_for_expression():
    source = ("def f(x: ℝ[n], n: ℕ): ℝ:\n"
              "    y: ℝ[n] = for j : ℕ(n) → x[j] * x[(j + 1) % 4] * j\n"
              "    return sum(y)\n"
              "x: ℝ[4] = [1.0, 2.0, 3.0, 4.0]\n"
              "g = grad(f(x, 4), x)\n")
    x = torch.tensor([1.0, 2.0, 3.0, 4.0], device=DEVICE, requires_grad=True)
    sum(x[j] * x[(j + 1) % 4] * j for j in range(4)).backward()
    assert torch.equal(run_phyk(source)["g"], x.grad)


@pytest.mark.parametrize(
    "source, code",
    [
        # only an index: no tensor per iteration
        ("for j : ℕ(3) → x[j]",
         "torch.stack([x[int(_fi_j)] for _fi_j in range(int(3))])"),
        ("for j : ℕ(1, 3) → x[(j + 1) % 4]",
         "torch.stack([x[_physika_index(((_fi_j + 1) % 4))] "
         "for _fi_j in range(int(1), int(3))])"),
        ("for i → x[i]",
         "torch.stack([x[int(_fi_i)] for _fi_i in range(int(len(x)))])"),
        # an index and a value
        ("for j : ℕ(3) → x[j] * j", "torch.stack([(x[int(_fi_j)] * j) "
         "for _fi_j, j in _loop_range(0, int(3))])"),
        # an index that is not exact integer arithmetic keeps the tensor
        ("for j : ℕ(3) → x[j / 2]", "torch.stack([x[_physika_index((j / 2))] "
         "for _fi_j, j in _loop_range(0, int(3))])"),
        # an index and a loop bound that use the outer variable
        ("for i : ℕ(2) → for k : ℕ(i + 1, i + 3) → x[i + k]",
         "torch.stack([torch.stack([x[_physika_index((_fi_i + _fi_k))] "
         "for _fi_k in range(int((_fi_i + 1)), int((_fi_i + 3)))]) "
         "for _fi_i in range(int(2))])"),
    ])
def test_generated_loop(source, code):
    x = "x: ℝ[5] = [1.0, 2.0, 3.0, 4.0, 5.0]\n"
    assert generated(f"{x}y = {source}\n").endswith(f"y = {code}")
    run_phyk(f"{x}y = {source}\n")


def test_nested_loops_with_the_same_variable():
    y = run_phyk("x: ℝ[3] = [1.0, 2.0, 3.0]\n"
                 "y = for j : ℕ(2) → "
                 "x[j] * sum(for j : ℕ(3) → x[j] * j)\n")["y"]
    assert y.tolist() == [8.0, 16.0]


def test_loop_variable_in_a_method():
    source = ("class Scale(w: ℝ[3]):\n"
              "    def λ(x: ℝ[3]) → ℝ[3]:\n"
              "        return for j : ℕ(3) → this.w[j] * x[j] + j\n"
              "s: Scale = Scale([1.0, 2.0, 3.0])\n"
              "y = s([1.0, 1.0, 1.0])\n")
    assert run_phyk(source)["y"].tolist() == [1.0, 3.0, 5.0]


@pytest.mark.parametrize("start, stop", [(0, 4), (2, 4), (3, 3), (4, 2),
                                         (2**24 + 1, 2**24 + 4)])
def test_loop_range(start, stop):
    pairs = list(_loop_range(start, stop))
    assert [k for k, _ in pairs] == list(range(start, stop))
    for k, j in pairs:
        assert torch.equal(j, loop_value(k))
        assert j.dtype == torch.get_default_dtype()
        assert j.device.type == DEVICE.type
