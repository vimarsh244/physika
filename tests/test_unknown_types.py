"""
Tests for values whose type the checker does not know, and for the rules
that keep a type from becoming unknown or wrong.
"""
import pytest
from physika.core.elab.elab import Elab
from physika.core.inductive import mk_builtin_env
from physika.type_checker import TypeChecker
from tests.conftest import capture_output, type_errors
from tests.test_codegen import parse_source_to_ast

ORDER = ["<", ">", "<=", ">="]


def cli_errors(src: str) -> list:
    """Type errors with the functions verified by CIC skipped, as the CLI."""
    ast = parse_source_to_ast(src)
    result = Elab(mk_builtin_env()).elaborate(ast)
    return TypeChecker(ast,
                       skip_functions=set(result["resolved_bodies"]),
                       skip_methods=set(result["resolved_methods"])).run()


def assert_runs(src: str, expected: str) -> None:
    """``src`` has no type errors on either path and prints ``expected``."""
    assert type_errors(src) == []
    assert cli_errors(src) == []
    assert expected in capture_output(src)


class TestUnknownPropagates:
    """An unknown operand gives an unknown result, not ℝ."""

    def test_foreign_result_in_arithmetic(self):
        """``torch.cumsum(v, 0) * 2.0`` is not a scalar."""
        assert_runs(
            "def k(v: ℝ[n]): ℝ:\n"
            "    c: ℝ[n] = torch.cumsum(v, 0) * 2.0\n"
            "    return c[1]\n"
            "k([1.0, 2.0])\n", "6.0 ∈ ℝ")

    def test_untyped_declaration_can_be_indexed(self):
        """PHY-10: a declaration without a type keeps the unknown type."""
        assert_runs(
            "s = [1.0, 2.0]\n"
            "c = torch.cumsum(s, 0) / 2.0\n"
            "c[1]\n", "1.5 ∈ ℝ")

    @pytest.mark.parametrize("expr", [
        "u[0]",
        "u[0:2]",
        "u[0][1]",
        "u ** 2.0",
        "-u",
        "exp(u)",
        "u + 1.0",
        "1.0 - u",
        "u @ u",
        "[u, u]",
        "u.shape",
        "u.sum()",
    ])
    def test_unknown_in_expressions(self, expr):
        """The result fits a declared scalar and a declared array."""
        for declared in ("ℝ", "ℝ[2]", "ℝ[2, 3]"):
            if expr == "[u, u]" and declared == "ℝ":
                continue
            src = ("def f(v: ℝ[n]): ℝ:\n"
                   "    u = torch.cumsum(v, 0)\n"
                   f"    r: {declared} = {expr}\n"
                   "    return 1.0\n")
            assert type_errors(src) == []

    def test_unknown_in_comparison(self):
        """An unknown operand is accepted in a comparison."""
        assert type_errors("def f(v: ℝ[n]): ℝ:\n"
                           "    r: ℝ = 0.0\n"
                           "    if torch.sum(v) < 3:\n"
                           "        r = 1.0\n"
                           "    return r\n") == []

    def test_unknown_as_argument(self):
        """An unknown value can be passed to a function and a method."""
        assert type_errors("class A(w: ℝ):\n"
                           "    def g(z: ℂ, v: ℝ[n]) → ℝ:\n"
                           "        return abs(z) + v[0]\n"
                           "def h(z: ℂ, v: ℝ[n]): ℝ:\n"
                           "    return abs(z) + v[0]\n"
                           "a = A(1.0)\n"
                           "z = torch.tensor(3.0)\n"
                           "v = torch.ones(2)\n"
                           "a.g(z, v)\n"
                           "h(z, v)\n") == []

    def test_error_is_reported_once(self):
        """An expression with an error causes no second error."""
        errors = type_errors("def f(x: ℝ): ℝ:\n"
                             "    y: ℝ = missing(x) + 1.0\n"
                             "    return y * 2.0\n")
        assert errors == ["In function 'f': Undefined function 'missing'"]


class TestComparisons:
    """One rule for ``if`` and ``for`` conditions, on both checker paths."""

    @pytest.mark.parametrize("op", ORDER + ["==", "!="])
    @pytest.mark.parametrize("left, right", [("ℕ", "ℝ"), ("ℝ", "ℕ"),
                                             ("ℕ", "ℕ"), ("ℝ", "ℝ")])
    def test_numeric_types_are_comparable(self, op, left, right):
        """PHY-15: ℕ and ℝ are compared as real numbers."""
        src = (f"def f(a: {left}, b: {right}): ℝ:\n"
               "    r: ℝ = 0.0\n"
               f"    if a {op} b:\n"
               "        r = 1.0\n"
               "    return r\n")
        assert type_errors(src) == []
        assert cli_errors(src) == []

    def test_natural_is_not_truncated(self):
        """``j < 0.5`` holds for 0 only, and ``j >= 1.5`` from 2 on."""
        assert_runs(
            "def f(n: ℕ): ℝ:\n"
            "    a: ℝ = 0.0\n"
            "    for j : ℕ(n):\n"
            "        if j < 0.5:\n"
            "            a += 1.0\n"
            "        if j == 1:\n"
            "            a += 10.0\n"
            "        if j >= 1.5:\n"
            "            a += 100.0\n"
            "    return a\n"
            "f(4)\n", "211.0 ∈ ℝ")

    def test_len_against_natural(self):
        """``len`` is a ℕ, not an unknown function."""
        assert_runs(
            "def f(V: ℝ[n], L: ℕ): ℝ:\n"
            "    r: ℝ = 0.0\n"
            "    if len(V) < L:\n"
            "        r = 1.0\n"
            "    return r\n"
            "f([1.0, 2.0], 3)\n", "1.0 ∈ ℝ")

    @pytest.mark.parametrize("op", ORDER)
    def test_complex_has_no_order(self, op):
        """Also when CIC, which reads ℂ as ℝ, verified the function."""
        src = ("def g(z: ℂ): ℝ:\n"
               "    r: ℝ = 0.0\n"
               f"    if z {op} 1.0:\n"
               "        r = 1.0\n"
               "    return r\n")
        for errors in (type_errors(src), cli_errors(src)):
            assert len(errors) == 1
            assert "ℂ has no order" in errors[0]

    def test_complex_equality(self):
        """ℂ values can be tested for equality."""
        assert type_errors("def g(z: ℂ): ℝ:\n"
                           "    r: ℝ = 0.0\n"
                           "    if z == 1.0:\n"
                           "        r = 1.0\n"
                           "    return r\n") == []

    def test_scalar_against_array_is_an_error(self):
        """Promotion does not extend to arrays."""
        errors = type_errors("def g(x: ℝ, v: ℝ[3]): ℝ:\n"
                             "    r: ℝ = 0.0\n"
                             "    if x < v:\n"
                             "        r = 1.0\n"
                             "    return r\n")
        assert len(errors) == 1
        assert "ℝ is not comparable with ℝ[3]" in errors[0]


class TestBuiltinTypes:
    """Result types of built-in functions."""

    def test_zeros(self):
        """The arguments of ``zeros`` are the dimensions."""
        assert_runs(
            "def h(n: ℕ): ℝ:\n"
            "    O: ℝ[n, n] = zeros(n, n) + 1.0\n"
            "    return O[0, 1]\n"
            "h(3)\n", "1.0 ∈ ℝ")
        errors = type_errors("A: ℝ[2, 3] = zeros(2, 4)\n")
        assert len(errors) == 1

    def test_reshape_1d(self):
        """``reshape(x, m)`` is a vector of ``m`` elements."""
        assert_runs(
            "def g(u: ℝ[b, L]): ℝ[q]:\n"
            "    return reshape(u, 4) * 2.0\n"
            "g([[1.0, 2.0], [3.0, 4.0]])\n", "[2.0, 4.0, 6.0, 8.0]")
        errors = type_errors("u: ℝ[2, 2] = [[1.0, 2.0], [3.0, 4.0]]\n"
                             "w: ℝ[3] = reshape(u, 4)\n")
        assert len(errors) == 1

    @pytest.mark.parametrize("name", ["abs", "real", "imag"])
    def test_complex_parts_are_real(self, name):
        """PHY-11: ``abs``, ``real`` and ``imag`` of a ℂ are ℝ."""
        assert type_errors("def f(z: ℂ): ℝ:\n"
                           f"    return {name}(z)\n") == []

    def test_abs_as_complex_result(self):
        """A real value may be returned from a function that returns ℂ."""
        assert type_errors("def f(z: ℂ): ℂ:\n"
                           "    return abs(z)\n") == []

    def test_complex_as_real_result(self):
        """The reverse stays an error."""
        assert len(type_errors("def f(z: ℂ): ℝ:\n"
                               "    return z\n")) == 1

    def test_sizes_are_fresh_per_call(self):
        """A function can be called with arrays of different size."""
        assert type_errors("def f(v: ℝ[n]): ℝ[n]:\n"
                           "    return v * 2.0\n"
                           "a: ℝ[2] = f([1.0, 2.0])\n"
                           "b: ℝ[3] = f([1.0, 2.0, 3.0])\n") == []
        errors = type_errors("def f(v: ℝ[n]): ℝ[n]:\n"
                             "    return v * 2.0\n"
                             "b: ℝ[3] = f([1.0, 2.0])\n")
        assert len(errors) == 1


class TestUndefinedFunction:
    """A misspelled function is reported, a known foreign one is not."""

    @pytest.mark.parametrize("src", [
        "x: ℝ = sinn(1.0)\n",
        "sinn(1.0)\n",
        "def f(x: ℝ): ℝ:\n    return sinn(x)\n",
        "def f(x: ℝ): ℝ:\n    sinn(x)\n    return x\n",
        "for i : ℕ(3):\n    y: ℝ = sinn(1.0)\n",
        "class A(w: ℝ):\n    def g(x: ℝ) → ℝ:\n        return sinn(x)\n",
    ])
    def test_typo_is_reported(self, src):
        """In declarations, returns, call statements, loops and methods."""
        errors = type_errors(src)
        assert len(errors) == 1
        assert "Undefined function 'sinn'" in errors[0]

    @pytest.mark.parametrize("call", [
        "torch.special.erf(x)",
        "sin(x)",
        "exp(x)",
        "torch.relu(x)",
        "detach(x)",
        "g(x)",
    ])
    def test_known_function_is_accepted(self, call):
        """torch, built-in, runtime and later user functions."""
        assert type_errors("def f(x: ℝ): ℝ:\n"
                           f"    return {call}\n"
                           "def g(x: ℝ): ℝ:\n"
                           "    return x\n") == []


class TestListTypes:
    """``list`` values and ∇ with respect to a list."""

    MODEL = (
        "class Net(W: ℝ[3, 2], b: ℝ[3]):\n"
        "    def λ(x: ℝ[2]) → ℝ:\n"
        "        return x[0] * sum(this.W) + sum(this.b)\n"
        "    def step(lr: ℝ, G: {param}):\n"
        "        for idx:\n"
        "            this.learnable_params[idx] = "
        "this.learnable_params[idx] - lr * G[idx]\n"
        "    def fit(x: ℝ[2], lr: ℝ) → ℝ:\n"
        "        L: ℝ = this(x)\n"
        "        G: {local} = ∇(L, this.learnable_params)\n"
        "        this.step(lr, G)\n"
        "        return this(x)\n"
        "net = Net([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]], [0.0, 0.0, 0.0])\n"
        "net.fit([1.0, 2.0], 0.1)\n")

    def test_gradient_list(self):
        """∇(L, learnable_params) can be passed on as a ``list``."""
        src = self.MODEL.format(param="list", local="list")
        assert type_errors(src) == []
        assert cli_errors(src) == []

    def test_gradient_elements_have_parameter_types(self):
        """``g[0]`` is ℝ[3, 2] and ``g[1]`` is ℝ[3]."""
        src = ("class Net(W: ℝ[3, 2], b: ℝ[3]):\n"
               "    def λ(x: ℝ[2]) → ℝ:\n"
               "        return x[0] * sum(this.W) + sum(this.b)\n"
               "    def fit(x: ℝ[2]) → ℝ:\n"
               "        L: ℝ = this(x)\n"
               "        g: list = ∇(L, this.learnable_params)\n"
               "        a: ℝ[3, 2] = g[0]\n"
               "        b: {} = g[1]\n"
               "        return a[0, 0] + b[0]\n")
        assert type_errors(src.format("ℝ[3]")) == []
        errors = type_errors(src.format("ℝ[5]"))
        assert len(errors) == 1
        assert "ℝ[5]" in errors[0]

    def test_gradient_list_declared_as_array(self):
        """The declaration is accepted, passing it to ℝ[P] is not."""
        errors = type_errors(self.MODEL.format(param="ℝ[P]", local="ℝ[P]"))
        assert len(errors) == 1
        assert "'Net.step' parameter 'G'" in errors[0]
        assert "must be declared `list`" in errors[0]
        assert "ℝ[P]" in errors[0]

    def test_list_parameter_elements_are_unknown(self):
        """Item 5: a ``list`` parameter is not an empty list."""
        assert_runs(
            "def f(xs: list, v: ℝ[2]): ℝ[2]:\n"
            "    w: ℝ[3, 2] = xs[1]\n"
            "    return w[2] * v\n"
            "A: ℝ[3, 2] = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]\n"
            "v: ℝ[2] = [1.0, 1.0]\n"
            "ys: list = [v, A]\n"
            "f(ys, v)\n", "[5.0, 6.0]")

    def test_known_list_is_still_bounds_checked(self):
        """A list with known elements keeps its length."""
        errors = type_errors("ys: list = [1.0, 2.0]\n"
                             "ys[5]\n")
        assert len(errors) == 1
        assert "out of range" in errors[0]

    def test_array_literal_for_list_parameter(self):
        """Rejected: the generated code would stack the literal."""
        errors = type_errors("def f(xs: list): ℝ:\n"
                             "    return 1.0\n"
                             "f([1.0, 2.0])\n")
        assert len(errors) == 1
        assert "assign the elements to a `list` variable" in errors[0]


class TestTupleUnpack:
    """``a, b = f()`` uses the declared return type."""

    METHOD = ("class A(w: ℝ):\n"
              "    def g(x: ℝ[3]) → ℝ[3], ℝ:\n"
              "        return x * this.w, x[0]\n"
              "a = A(2.0)\n")

    def test_method_result(self):
        """The first element is an array and can be indexed."""
        assert_runs(self.METHOD + "v, c = a.g([1.0, 2.0, 3.0])\nv[1]\n",
                    "4.0 ∈ ℝ")
        errors = type_errors(self.METHOD + "v, c = a.g([1.0, 2.0, 3.0])\n"
                             "c[1]\n")
        assert len(errors) == 1
        assert "Cannot index scalar 'c'" in errors[0]

    def test_declared_names(self):
        """A declared type is compared with the real element type."""
        errors = type_errors(self.METHOD + "v, c: ℝ = a.g([1.0, 2.0, 3.0])\n")
        assert len(errors) == 1
        assert "'v' declared as ℝ but element type is ℝ[3]" in errors[0]

    def test_array_result(self):
        """An array unpacks to its rows."""
        src = ("def f(x: ℝ[2, 3]): ℝ[2, 3]:\n"
               "    return x * 2.0\n"
               "u, v = f([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])\n"
               "w: {} = v\n")
        assert type_errors(src.format("ℝ[3]")) == []
        assert len(type_errors(src.format("ℝ"))) == 1

    def test_count_mismatch(self):
        """The number of names must match the number of values."""
        errors = type_errors(self.METHOD + "u, v, c = a.g([1.0, 2.0, 3.0])\n")
        assert errors == ["Cannot unpack 2 value(s) into 3 name(s)"]

    def test_unknown_result(self):
        """Elements of a foreign result are unknown, not ℝ."""
        assert type_errors("A: ℝ[2, 2] = [[1.0, 0.0], [0.0, 1.0]]\n"
                           "q, r = torch.linalg.qr(A)\n"
                           "q[0, 0]\n") == []
