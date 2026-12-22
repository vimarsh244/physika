"""Tests for ``reshape`` to any shape and ``concat`` along any axis."""
import subprocess
import sys

import pytest
import torch

from physika.runtime import concat, reshape
from tests.conftest import capture_output, run_phyk, type_errors
from tests.test_unknown_types import cli_errors

X = "x: ℝ[6] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]\n"
A = "A: ℝ[2, 2] = [[1.0, 2.0], [3.0, 4.0]]\n"
ROWS = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]


def value(src: str) -> list:
    """Run ``src``, without type errors, and return its variable ``y``."""
    assert type_errors(src) == []
    assert cli_errors(src) == []
    return run_phyk(src)["y"].tolist()


class TestReshape:
    """``reshape(x, d1, d2, ...)`` and ``reshape(x, [d1, d2, ...])``."""

    @pytest.mark.parametrize("sizes", [
        "2, 3", "[2, 3]", "-1, 3", "2, -1", "[2, -1]", "n, 3", "[n, 3]",
        "n, n + 1", "[n, len(x) / n]"
    ])
    def test_two_dimensions(self, sizes):
        """Sizes can be literals, variables or computed."""
        assert value(f"{X}n: ℕ = 2\ny = reshape(x, {sizes})\n") == ROWS

    @pytest.mark.parametrize("sizes", ["6", "[6]", "-1", "n * 3"])
    def test_one_dimension(self, sizes):
        """The one-dimensional form keeps working."""
        src = f"n: ℕ = 2\nM: ℝ[2, 3] = {ROWS}\ny = reshape(M, {sizes})\n"
        assert value(src) == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]

    def test_three_dimensions(self):
        """No size is dropped."""
        assert value(f"{X}y = reshape(x, 3, 1, 2)\n") == [[[1.0, 2.0]],
                                                          [[3.0, 4.0]],
                                                          [[5.0, 6.0]]]

    def test_in_function_and_method(self):
        """Sizes can be ``ℕ`` parameters and class fields."""
        src = ("def f(x: ℝ[k], n: ℕ, m: ℕ): ℝ[n, m]:\n"
               "    return reshape(x, n, m)\n"
               "class C(n: ℕ):\n"
               "    def λ(x: ℝ[k]) -> ℝ[a, b]:\n"
               "        return reshape(x, [this.n, 3])\n"
               f"{X}c: C = C(2)\ny = f(x, 2, 3) + c(x)\n")
        assert value(src) == [[2.0, 4.0, 6.0], [8.0, 10.0, 12.0]]

    def test_with_cic_lowered_function(self, tmp_path):
        """The CLI, where the kernel verifies and lowers ``append``."""
        program = tmp_path / "program.phyk"
        program.write_text(
            "def append(u: ℝ[n], v: ℝ): ℝ[n+1]:\n"
            "    return u + [v]\n"
            "u: ℝ[5] = [1.0, 2.0, 3.0, 4.0, 5.0]\n"
            "reshape(append(u, 6.0), 2, 3)\n"
            "concat(append(u, 6.0), u, 0)\n",
            encoding="utf-8")
        out = subprocess.run(
            [sys.executable, "-m", "physika.execute",
             str(program)],
            capture_output=True,
            text=True,
            check=True).stdout
        assert f"{ROWS} ∈ ℝ[2,3]" in out
        assert "5.0, 6.0, 1.0, 2.0, 3.0, 4.0, 5.0] ∈ ℝ[11]" in out

    def test_index_result(self):
        """``reshape(...)[i]`` is a row."""
        assert "[4.0, 5.0, 6.0]" in capture_output(f"{X}reshape(x, 2, 3)[1]\n")

    def test_gradient(self):
        """Gradients flow through a reshape."""
        x = torch.arange(6.0, requires_grad=True)
        reshape(x, 2, 3)[1].sum().backward()
        assert x.grad.tolist() == [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]

    @pytest.mark.parametrize("sizes, shape",
                             [((torch.Size([2, 3]), ), (2, 3)),
                              (([3, 2], ), (3, 2)),
                              ((torch.tensor(2.0), 3), (2, 3))])
    def test_runtime_sizes(self, sizes, shape):
        """The runtime accepts the forms generated code can produce."""
        assert reshape(torch.arange(6), *sizes).shape == shape

    def test_fractional_size(self):
        """A size is never rounded."""
        with pytest.raises(ValueError, match="whole number, got 2.5"):
            reshape(torch.arange(6), 2.5, 2)

    @pytest.mark.parametrize("sizes, message", [
        ("2, 2", "Cannot reshape ℝ[6] with 6 elements to ℝ[2,2]"),
        ("[4]", "Cannot reshape ℝ[6] with 6 elements to ℝ[4]"),
        ("4, -1", "Cannot reshape ℝ[6] with 6 elements to ℝ[4,-1]"),
        ("n + 0, 4", "Cannot reshape ℝ[6] with 6 elements to ℝ["),
        ("-1, -1", "can infer only one size"),
        ("-2, 3", "Invalid size -2"),
        ("2.5, 2", "Invalid size 2.5"),
    ])
    def test_provable_errors(self, sizes, message):
        """Sizes that fit no value of the unknown ones are reported."""
        errors = type_errors(f"{X}n: ℕ = 2\ny = reshape(x, {sizes})\n")
        assert len(errors) == 1
        assert message in errors[0]

    def test_missing_size(self):
        """``reshape(x)`` is an error."""
        assert "expects an array and its new sizes" in type_errors(
            f"{X}reshape(x)\n")[0]

    def test_result_type_is_checked(self):
        """The inferred shape is compared with the declared one."""
        src = f"{X}y: ℝ[3, 2] = reshape(x, 2, 3)\n"
        assert len(type_errors(src)) == 1

    def test_unknown_sizes_are_not_reported(self):
        """Nothing is claimed about sizes only known at runtime."""
        src = ("def f(x: ℝ[k], n: ℕ): ℝ[n, 4]:\n"
               "    return reshape(x, n, 4)\n")
        assert type_errors(src) == []


class TestConcat:
    """``concat(a, b, ..., axis)``."""

    @pytest.mark.parametrize("axis", ["1", "-1", "n", "n + 0", "len(A) - 1"])
    def test_last_axis(self, axis):
        """The axis can be a literal, negative, a variable or computed."""
        src = f"{A}n: ℕ = 1\ny = concat(A, A, {axis})\n"
        assert value(src) == [[1.0, 2.0, 1.0, 2.0], [3.0, 4.0, 3.0, 4.0]]

    @pytest.mark.parametrize("args", ["A, A", "A, A, 0", "A, A, -2"])
    def test_first_axis(self, args):
        """The default axis is the first one."""
        rows = [[1.0, 2.0], [3.0, 4.0]]
        assert value(f"{A}y = concat({args})\n") == rows + rows

    def test_many_arrays(self):
        """Any number of arrays can be joined."""
        assert value("u: ℝ[1] = [1.0]\ny = concat(u, u, [2.0], u)\n") == [
            1.0, 1.0, 2.0, 1.0
        ]

    def test_in_function_and_method(self):
        """``concat`` with an axis in both kinds of definition."""
        src = ("def f(A: ℝ[m, n], B: ℝ[m, k]): ℝ[m, p]:\n"
               "    return concat(A, B, 1)\n"
               "class C(ax: ℕ):\n"
               "    def λ(A: ℝ[m, n]) -> ℝ[m, p]:\n"
               "        return concat(A, A, this.ax)\n"
               f"{A}c: C = C(1)\ny = f(A, A) + c(A)\n")
        assert value(src) == [[2.0, 4.0, 2.0, 4.0], [6.0, 8.0, 6.0, 8.0]]

    def test_axis_needs_two_arrays(self):
        """``concat(v, 0)`` must not look like appending 0."""
        assert "use [x]" in type_errors(f"{X}concat(x, 0)\n")[0]
        with pytest.raises(ValueError, match="at least two arrays"):
            concat(torch.ones(2), 0)

    def test_fractional_axis(self):
        """An axis is never rounded."""
        with pytest.raises(ValueError, match="whole number, got 0.5"):
            concat(torch.ones(2), torch.ones(2), 0.5)

    @pytest.mark.parametrize("call, message", [
        ("concat(A, B)", "Cannot concat ℝ[2,2] and ℝ[2,3] along axis 0"),
        ("concat(A, x, 0)", "different number of dimensions"),
        ("concat(A, A, 2)", "Invalid axis 2"),
        ("concat(A, A, -3)", "Invalid axis -3"),
        ("concat(A, 1.0, A)", "got a scalar"),
    ])
    def test_provable_errors(self, call, message):
        """Arrays that can never be joined are reported."""
        errors = type_errors(f"{X}{A}B: ℝ[2, 3] = {ROWS}\n{call}\n")
        assert len(errors) == 1
        assert message in errors[0]

    def test_result_type_is_checked(self):
        """Sizes along the axis add up."""
        assert type_errors(f"{A}y: ℝ[2, 4] = concat(A, A, 1)\n") == []
        assert len(type_errors(f"{A}y: ℝ[4, 2] = concat(A, A, 1)\n")) == 1

    def test_empty_array(self):
        """An empty 1-D array can be joined with any array, as in torch."""
        assert value(f"{A}y = concat(zeros(0), A)\n") == [[1.0, 2.0],
                                                          [3.0, 4.0]]


class TestGrowingArrays:
    """An array that grows in a loop or a branch has no fixed size there."""

    GROW = ("def f(k: ℕ): ℝ[m, 2]:\n"
            "    y: ℝ[m, 2] = zeros({start}, 2)\n"
            "    for i: ℕ(k):\n"
            "        y = concat(y, [[1.0, 2.0]])\n"
            "    return y\n")

    @pytest.mark.parametrize("start", [0, 1])
    def test_in_function(self, start):
        """The result is not taken for that of a single iteration."""
        src = self.GROW.format(start=start) + "y = f(3)\n"
        assert value(src) == [[0.0, 0.0]] * start + [[1.0, 2.0]] * 3

    def test_in_method(self):
        """Methods follow the same rule."""
        src = ("class C(a: ℝ):\n"
               "    def λ(k: ℕ) → ℝ[m]:\n"
               "        y: ℝ[m] = [a]\n"
               "        for i: ℕ(k):\n"
               "            y = concat(y, [1.0])\n"
               "        return y\n"
               "c: C = C(2.0)\ny = c(3)\n")
        assert value(src) == [2.0, 1.0, 1.0, 1.0]

    def test_at_top_level(self):
        """The declared size after the loop is accepted."""
        src = ("v: ℝ[1] = [0.0]\nfor i: ℕ(3):\n    v = concat(v, [1.0])\n"
               "y: ℝ[4] = v * 2.0\n")
        assert value(src) == [0.0, 2.0, 2.0, 2.0]

    def test_through_another_variable(self):
        """A copy of the growing array, in nested loops, grows as well."""
        src = ("def f(k: ℕ): ℝ[p]:\n"
               "    v = [1.0]\n"
               "    w = [1.0]\n"
               "    for i: ℕ(k):\n"
               "        w = v\n"
               "        for j: ℕ(2):\n"
               "            v = concat(v, [2.0])\n"
               "    return w + [1.0, 1.0, 1.0]\n"
               "y = f(2)\n")
        assert value(src) == [2.0, 3.0, 3.0]

    def test_other_sizes_are_kept(self):
        """Only the size that changes is unknown."""
        src = self.GROW.format(start=1) + "f(3)\n"
        src = src.replace("(k: ℕ): ℝ[m, 2]", "(k: ℕ): ℝ[p]")
        src = src.replace("return y", "return y @ [1.0, 2.0, 3.0]")
        [error] = type_errors(src)
        assert "different dims 2 ≠ 3" in error

    def test_first_iteration_is_checked(self):
        """The sizes before the loop are those of the first iteration."""
        src = ("def f(k: ℕ): ℝ:\n"
               "    v = [1.0, 2.0]\n"
               "    t: ℝ = 0.0\n"
               "    for i: ℕ(k):\n"
               "        t = t + sum(v + [1.0, 2.0, 3.0])\n"
               "        v = concat(v, v)\n"
               "    return t\n"
               "f(1)\n")
        [error] = type_errors(src)
        assert "Shape mismatch in add: ℝ[2] vs ℝ[3]" in error

    @pytest.mark.parametrize("c, expected", [(1.0, 9.0), (3.0, 8.0)])
    def test_in_branch(self, c, expected):
        """The other branch and the code after it see the original array."""
        src = ("def f(c: ℝ): ℝ:\n"
               "    v = [1.0, 2.0]\n"
               "    t: ℝ = 0.0\n"
               "    if c > 2.0:\n"
               "        v = concat(v, [5.0])\n"
               "    else:\n"
               "        t = sum(v + [1.0, 2.0])\n"
               "    return t + sum(v)\n"
               f"y = f({c})\n")
        assert type_errors(src) == []
        assert cli_errors(src) == []
        assert float(run_phyk(src)["y"]) == expected

    def test_after_branch_without_else(self):
        """The array may still have its original size."""
        src = ("def f(c: ℝ): ℝ[2]:\n"
               "    v = [1.0, 2.0]\n"
               "    if c > 2.0:\n"
               "        v = concat(v, [5.0])\n"
               "    return v + [1.0, 2.0]\n"
               "y = f(1.0)\n")
        assert value(src) == [2.0, 4.0]


class TestUserDefinition:
    """A user definition takes precedence over the builtin."""

    SRC = ("def concat(a: ℝ[m], b: ℝ[n]): ℝ[m]:\n"
           "    return a * 10.0\n"
           "def reshape(x: ℝ[n], k: ℝ): ℝ[n]:\n"
           "    return x + k\n")

    @pytest.mark.parametrize("use", [
        "y = concat([1.0, 2.0], [3.0])\n",
        "def f(x: ℝ[n]): ℝ[n]:\n"
        "    return concat(x, x)\n"
        "y = f([1.0, 2.0])\n",
        "class C(w: ℝ[n]):\n"
        "    def λ(x: ℝ[m]) -> ℝ[m]:\n"
        "        return concat(x, this.w)\n"
        "c: C = C([1.0])\n"
        "y = c([1.0, 2.0])\n",
        "y = reshape([1.0, 2.0], 0.0) * 10.0\n",
    ])
    def test_user_definition_wins(self, use):
        """At the top level, in functions and in methods."""
        assert value(self.SRC + use) == [10.0, 20.0]
