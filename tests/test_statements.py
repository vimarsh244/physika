"""Statement and postfix syntax: where statements end, what can be indexed or
transposed, tuple returns, blank and comment lines, implicit loop ranges."""

import subprocess
import sys

import pytest
import torch

from physika.lexer import lexer
from physika.parser import parser
from tests.conftest import capture_output, run_phyk, type_errors

A = "A : ℝ[2, 3] = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]\n"
DOUBLE = "def dbl(A: ℝ[2, 3]): ℝ[2, 3]:\n    return 2.0 * A\n"


def lines(src: str) -> list:
    return capture_output(src).strip().splitlines()


def value(src: str, name: str = "x") -> list:
    return torch.as_tensor(run_phyk(src)[name]).tolist()


class TestStatementEnd:

    @pytest.mark.parametrize("src", [
        "x = 1.0 2.0\n",
        "1.0 2.0\n",
        "x = [1.0] y\n",
    ])
    def test_leftover_tokens_are_an_error(self, src):
        with pytest.raises(SyntaxError):
            run_phyk(src)

    @pytest.mark.parametrize("src", [
        "x : ℝ = 1.0\nx", "x = 1.0\nx  # end", "x = 1.0\nx\n\n  # end",
        "def f(x: ℝ): ℝ:\n    return x\nf(1.0)"
    ])
    def test_no_final_newline(self, src):
        assert lines(src) == ["1.0 ∈ ℝ"]


class TestSubscript:

    @pytest.mark.parametrize("expr, expected", [
        ("A[0][1]", 2.0),
        ("dbl(A)[0]", [2.0, 4.0, 6.0]),
        ("dbl(A)[1][2]", 12.0),
        ("dbl(A)[1, 2]", 12.0),
        ("dbl(A)[1, 1:]", [10.0, 12.0]),
        ("dbl(A)[0, 1:][1]", 6.0),
        ("(A)[1]", [4.0, 5.0, 6.0]),
        ("(A + A)[1, 0]", 8.0),
        ("dbl(A)[0] + 1", [3.0, 5.0, 7.0]),
        ("-A[1][0]", -4.0),
        ("2.0 * A[1][0] ** 2", 32.0),
    ])
    def test_values(self, expr, expected):
        assert value(f"{DOUBLE}{A}x = {expr}\n") == expected
        # one statement, not the first subscript and an array
        assert len(lines(f"{DOUBLE}{A}{expr}\n")) == 1
        # same syntax inside a function, where the types are checked
        dims = torch.tensor(expected).shape
        ret = f"ℝ[{dims[0]}]" if dims else "ℝ"
        src = (f"{DOUBLE}def g(A: ℝ[2, 3]): {ret}:\n    y = {expr}\n"
               f"    return y\n{A}x = g(A)\n")
        assert value(src) == expected
        assert type_errors(src) == []

    def test_type_errors(self):
        errors = type_errors(f"{DOUBLE}{A}x = dbl(A)[0, 1, 2]\n")
        assert len(errors) == 1 and "Over-indexed" in errors[0]
        errors = type_errors(f"{A}x = A[0][1][2, 3]\n")
        assert len(errors) == 1 and "cannot index a scalar" in errors[0]


class TestTranspose:

    @pytest.mark.parametrize("expr, expected", [
        ("M[0]ᵀ", [[1.0, 3.0], [2.0, 4.0]]),
        ("(B @ B)ᵀ", [[7.0, 15.0], [10.0, 22.0]]),
        ("-Bᵀ", [[-1.0, -3.0], [-2.0, -4.0]]),
        ("Bᵀ[0]", [1.0, 3.0]),
        ("Bᵀᵀ", [[1.0, 2.0], [3.0, 4.0]]),
        ("same(B)ᵀ", [[1.0, 3.0], [2.0, 4.0]]),
    ])
    def test_values(self, expr, expected):
        defs = "def same(B: ℝ[2, 2]): ℝ[2, 2]:\n    return B\n"
        data = ("B : ℝ[2, 2] = [[1.0, 2.0], [3.0, 4.0]]\n"
                "M : ℝ[1, 2, 2] = [[[1.0, 2.0], [3.0, 4.0]]]\n")
        assert value(f"{defs}{data}x = {expr}\n") == expected
        ret = "ℝ[2, 2]" if isinstance(expected[0], list) else "ℝ[2]"
        src = (f"{defs}def g(B: ℝ[2, 2], M: ℝ[1, 2, 2]): {ret}:\n"
               f"    return {expr}\n{data}x = g(B, M)\n")
        assert value(src) == expected
        assert type_errors(src) == []


class TestTupleReturn:

    def test_values(self):
        ns = run_phyk("def f(v: ℝ[2]): ℝ[2], ℝ, ℝ:\n"
                      "    s = sum(v)\n"
                      "    return 2.0 * v, s, 7.0\n"
                      "def g(x: ℝ): ℝ, ℝ:\n"
                      "    return x, 2.0 * x\n"
                      "v : ℝ[2] = [1.0, 2.0]\n"
                      "a, b, c = f(v)\n"
                      "d, e = g(3.0)\n")
        assert ns["a"].tolist() == [2.0, 4.0]
        assert [float(ns[k]) for k in "bcde"] == [3.0, 7.0, 3.0, 6.0]

    @pytest.mark.parametrize("arg", ["x: ℝ", "x: ℝ[1]"])
    @pytest.mark.parametrize("sep", ["    else:\n        ", "    "])
    def test_in_branches(self, arg, sep):
        cond = "x" if arg == "x: ℝ" else "sum(x)"
        src = (f"def f({arg}): ℝ, ℝ:\n"
               f"    if {cond} > 0.0:\n"
               f"        return {cond}, 1.0\n"
               f"{sep}return 0.0 - {cond}, 0.0\n")
        ns = run_phyk(src)
        x = (lambda v: v) if arg == "x: ℝ" else (lambda v: torch.tensor([v]))
        assert [float(v) for v in ns["f"](x(3.0))] == [3.0, 1.0]
        assert [float(v) for v in ns["f"](x(-3.0))] == [3.0, 0.0]
        assert type_errors(src) == []

    @pytest.mark.parametrize("ret, expr, message", [
        ("ℝ, ℝ", "x, v", "at position 1: declared ℝ, got ℝ[2]"),
        ("ℝ, ℝ", "x, x, x", "2 value(s) declared, got 3"),
        ("ℝ, ℝ", "x", "2 value(s) declared, got 1"),
        ("ℝ", "x, x", "1 value(s) declared, got 2"),
    ])
    def test_checked_against_declaration(self, ret, expr, message):
        head = f"def f(x: ℝ, v: ℝ[2]): {ret}:\n"
        errors = type_errors(f"{head}    return {expr}\n")
        assert len(errors) == 1 and message in errors[0]
        errors = type_errors(f"{head}    if x > 0.0:\n"
                             f"        return {expr}\n"
                             f"    else:\n        return {expr}\n")
        assert len(errors) == 2 and all(message in e for e in errors)

    def test_returning_a_call(self):
        assert type_errors("def f(x: ℝ): ℝ, ℝ:\n    return x, x\n"
                           "def g(x: ℝ): ℝ, ℝ:\n    return f(x)\n") == []


def test_blank_and_comment_lines():
    src = ("   # indented first line\n"
           "class C(w: ℝ[3]):\n"
           "\n"
           "    # field\n"
           "    t : ℝ\n"
           "        # deeper\n"
           "\n"
           "# column 0\n"
           "    def s(x: ℝ) → ℝ:\n"
           "# column 0\n"
           "        y : ℝ = x\n"
           "\n"
           "          # deeper\n"
           "        if y > 0.0:\n"
           "            y = y * 2.0\n"
           "        # before else\n"
           "        else:\n"
           "            y = 0.0\n"
           "        return y\n"
           "  # after\n"
           "for j : ℕ(2):\n"
           "# in a loop\n"
           "    z = j\n"
           "c : C = C([1.0, 2.0, 3.0])\n"
           "c.s(2.0)\n"
           "    # last\n")
    assert lines(src) == ["4.0 ∈ ℝ"]


def test_line_numbers_after_comments():
    ast = parser_ast("\n# one\n\n   # two\nx = 1.0\n\ny = 2.0\n")
    assert [s[-1] for s in ast] == [5, 7]


def parser_ast(src: str) -> list:
    lexer.lexer.lineno = 1
    return parser.parse(src, lexer=lexer)


class TestImplicitRange:
    W = ("class M(w: ℝ[3], B: ℝ[2, 3]):\n"
         "    def f() → ℝ:\n"
         "        t : ℝ = 0.0\n"
         "{body}"
         "        return t\n"
         "m : M = M([1.0, 2.0, 3.0], [[1.0, 1.0, 1.0], [2.0, 2.0, 2.0]])\n"
         "x = m.f()\n")

    @pytest.mark.parametrize("body, expected", [
        ("        for k:\n            t += this.w[k]\n", 6.0),
        ("        for r:\n            for k:\n"
         "                t += this.B[r, k] * this.w[k]\n", 18.0),
        ("        for r : ℕ(2):\n            for k:\n"
         "                t += this.B[r][k]\n", 9.0),
        ("        for k:\n            t += this.B[1, k]\n", 6.0),
    ])
    def test_method(self, body, expected):
        assert value(self.W.format(body=body)) == expected

    def test_nested_in_function(self):
        src = ("def f(A: ℝ[2, 3], v: ℝ[3]): ℝ:\n"
               "    s : ℝ = 0.0\n"
               "    for r:\n"
               "        for c:\n"
               "            s += A[r, c] * v[c]\n"
               "    return s\n")
        assert value(f"{src}{A}v : ℝ[3] = [1.0, 0.0, 1.0]\n"
                     "x = f(A, v)\n") == 14.0
        assert type_errors(src) == []

    def test_written_array(self):
        loop = "for k:\n{0}    z[k] = 2.0\n"
        assert value("z = zeros(3)\n" + loop.format(""), "z") == [2.0] * 3
        assert value("def f(n: ℕ): ℝ[3]:\n    z = zeros(3)\n    " +
                     loop.format("    ") +
                     "    return z\nx = f(1)\n") == [2.0, 2.0, 2.0]

    def test_for_expression_over_a_later_axis(self):
        assert value(f"{A}x = for k → A[1, k] * 2.0\n") == [8.0, 10.0, 12.0]

    @pytest.mark.parametrize("src, line", [
        ("t : ℝ = 1.0\nfor r:\n    t += 1.0\n", 2),
        ("def f(x: ℝ): ℝ:\n    y : ℝ = x\n    for r:\n        y += x\n"
         "    return y\n", 3),
        ("def f(x: ℝ): ℝ:\n    y = for k → x * 2.0\n    return y\n1.0\n", 2),
        ("for r : ℕ(2):\n    for k:\n        t = 1.0\n", 2),
    ])
    def test_unknown_range_is_an_error(self, src, line):
        with pytest.raises(SyntaxError, match=f"Line {line}: cannot infer"):
            parser_ast(src)

    @pytest.mark.parametrize("src", [
        "t = 0.0\n    for k:\n        t += k",
        "for k:\n        n += k",
    ])
    def test_n_is_not_an_implicit_range(self, src):
        with pytest.raises(SyntaxError, match="cannot infer the range"):
            parser_ast(f"def f(n: ℕ): ℝ:\n    {src}\n    return 1.0\n")

    @pytest.mark.parametrize("src", [
        f"{DOUBLE}{A}x = for k → dbl(A)[k]\n",
        "x = [1.0, 2.0]\nfor k:\n    y = 2.0 * x\n    z = y[0:2][k]\n",
    ])
    def test_error_names_the_reason(self, src):
        with pytest.raises(SyntaxError, match="only indexes calls or values"):
            parser_ast(src)

    @pytest.mark.parametrize("stmt, expected", [
        ("B[r] += this.A[r, c] * v[c]", [5.0, 11.0]),
        ("B[r] += this.A[r][c] * v[c]", [5.0, 11.0]),
        ("B[c] += (this.A * this.A)[r, c]", [10.0, 20.0]),
        ("B[r] += (this.A @ this.A)ᵀ[r][c]", [22.0, 32.0]),
        ("B[r] += sin(0.0 * v[c]) + this.A[r, c]", [3.0, 7.0]),
    ])
    def test_multi_variable_loop(self, stmt, expected):
        src = ("class M(A: ℝ[2, 2]):\n"
               "    def f(v: ℝ[2]) → ℝ[2]:\n"
               "        B : ℝ[2]\n"
               "        for r c:\n"
               f"            {stmt}\n"
               "        return B\n"
               "m : M = M([[1.0, 2.0], [3.0, 4.0]])\n"
               "x = m.f([1.0, 2.0])\n")
        assert value(src) == expected

    def test_multi_variable_loop_over_an_expression(self):
        src = ("def f(A: ℝ[2, 3]): ℝ[2, 3]:\n"
               "    C : ℝ[2, 3]\n"
               "    for r c:\n"
               "        C[r, c] = (A * A)[r, c]\n"
               "    return C\n")
        assert value(f"{src}{A}x = f(A)\n") == [[1.0, 4.0, 9.0],
                                                [16.0, 25.0, 36.0]]

    @pytest.mark.parametrize("op", ["=", "+="])
    @pytest.mark.parametrize("rhs", ["v[r]", "v[r] * dbl(A)[r, c]"])
    def test_multi_variable_loop_unknown_range(self, op, rhs):
        with pytest.raises(SyntaxError,
                           match="Line 5: .* loop variable 'c'.* to 'C'"):
            parser_ast(f"{DOUBLE}def f(A: ℝ[2, 3], v: ℝ[2]): ℝ[2, 3]:\n"
                       "    C : ℝ[2, 3]\n"
                       "    for r c:\n"
                       f"        C[r, c] {op} {rhs}\n"
                       "    return C\n")

    def test_multi_variable_loop_without_target(self):
        with pytest.raises(SyntaxError, match="no indexed"):
            parser_ast("def f(x: ℝ): ℝ:\n    for a b:\n        y = x\n"
                       "    return x\n")


def test_method_call_statement_in_top_level_blocks():
    src = ("class C(w: ℝ):\n"
           "    def show(x: ℝ) → ℝ:\n"
           "        print(this.w * x)\n"
           "        return x\n"
           "c : C = C(2.0)\n"
           "for j : ℕ(2):\n"
           "    c.show(j + 1.0)\n"
           "if 1.0 > 0.0:\n"
           "    c.show(5.0)\n")
    assert lines(src) == ["2.0 ∈ ℝ", "4.0 ∈ ℝ", "10.0 ∈ ℝ"]


def test_action_error_stops_the_program(tmp_path):
    """The program must not run without the definition that failed."""
    path = tmp_path / "bad.phyk"
    path.write_text("def f(x: ℝ): ℝ:\n    y = for k → x\n    return y\n"
                    "print(1.0)\n")
    run = subprocess.run([sys.executable, "-m", "physika.execute",
                          str(path)],
                         capture_output=True,
                         text=True)
    assert run.returncode != 0
    assert run.stdout == ""
    assert "Line 2: cannot infer the range" in run.stderr
