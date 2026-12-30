"""``R``, ``Z``, ``N`` and ``i`` are ordinary names. The first three mean a
type only in the position of a type, ``i`` is the imaginary unit only when no
variable has this name."""

import pytest
import torch

from physika.core.inductive import mk_builtin_env
from physika.lexer import lexer
from physika.parser import parser, symbol_table
from physika.solver import solve_bindings
from tests.conftest import capture_output, run_phyk, type_errors


def lines(src: str) -> list:
    return capture_output(src).strip().splitlines()


def value(src: str, name: str = "x"):
    return torch.as_tensor(run_phyk(src)[name]).tolist()


def ast_of(src: str) -> list:
    lexer.lexer.lineno = 1
    return parser.parse(src, lexer=lexer)


class TestAsciiTypeNames:

    @pytest.mark.parametrize("name", ["R", "Z", "N", "T"])
    def test_variable(self, name):
        src = f"{name} = 2.0\nx = {name} * {name} + 1.0\n"
        assert value(src) == 5.0

    @pytest.mark.parametrize("name", ["R", "Z", "N", "T"])
    def test_declaration_parameter_and_local(self, name):
        src = (f"{name} : ℝ = 2.0\n"
               f"def f({name}: ℝ): ℝ:\n"
               f"    y = {name} + 1.0\n"
               f"    {name} = y * 2.0\n"
               f"    return {name}\n"
               f"x = f({name})\n")
        assert type_errors(src) == []
        assert value(src) == 6.0

    def test_type_and_value_with_the_same_name(self):
        src = ("def f(N: N, v: R[n]): R:\n"
               "    s : R = 0.0\n"
               "    for k : N(N):\n"
               "        s = s + v[k]\n"
               "    return s\n"
               "x : R = f(2, [1.0, 2.0, 4.0])\n")
        assert type_errors(src) == []
        assert value(src) == 3.0

    def test_array_slice_and_loop_variable(self):
        src = ("N = [1.0, 2.0, 4.0]\n"
               "R = 2\n"
               "x = N[0:R]\n"
               "y = for Z : N(3) → N[Z] * 2.0\n")
        assert value(src) == [1.0, 2.0]
        assert value(src, "y") == [2.0, 4.0, 8.0]

    def test_ranges(self):
        src = ("for k : N(2):\n    print(k)\n"
               "for k : N(1, 3):\n    print(k)\n")
        assert [s.split()[0] for s in lines(src)] == ["0", "1", "1", "2"]

    @pytest.mark.parametrize("src, spec", [
        ("def f(g: R → R, x: R): R:\n    return g(x)\n",
         ("func_type", "ℝ", "ℝ")),
        ("def f(g: ℝ → Z, x: R): Z:\n    return g(x)\n",
         ("func_type", "ℝ", "ℤ")),
        ("def f(x: R[N + 1]): R:\n    return x[0]\n",
         ("tensor", [(("add_dim", "N", 1), "invariant")])),
        ("def f(x: R[2, Z]): R:\n    return x[0, 0]\n",
         ("tensor", [(2, "invariant"), ("Z", "invariant")])),
    ])
    def test_type_position(self, src, spec):
        ast_of(src)
        assert symbol_table["f"]["value"]["params"][0][1] == spec

    @pytest.mark.parametrize("src", [
        "x : Foo[2] = [1.0, 2.0]\n",
        "for k : Foo(2):\n    print(k)\n",
        "def f(g: Foo → R): R:\n    return g(1.0)\n",
    ])
    def test_other_names_are_not_scalar_types(self, src):
        with pytest.raises(SyntaxError, match="'Foo' is not a scalar type"):
            ast_of(src)

    def test_solve_constant_and_equation_label(self):
        # `k : R = ...` declares a constant, `V : R * ...` is an equation
        program = ast_of("R = 2.0\n"
                         "solve I : R where V : R:\n"
                         "    k : R = 3.0\n"
                         "    c : R[2] = [1.0, 2.0]\n"
                         "    V : R * I == 6.0\n")
        _, constants, equation, _ = program[1][4]
        assert [c[2]
                for c in constants] == ["ℝ", ("tensor", [(2, "invariant")])]
        assert equation[1] == ("mul", ("var", "R"), ("var", "I"))
        assert solve_bindings({"program": program}, mk_builtin_env()) == {
            "I": ("num", 3)
        }

    def test_solve_label_of_an_indexed_equation(self):
        solve, = ast_of("solve y : ℝ where F : ℝ:\n    F : k[0] * y == 6.0\n")
        assert solve[4][2][1] == ("mul", ("index", "k", ("num", 0)), ("var",
                                                                      "y"))


I_NAME = ("var", "i")
I_UNIT = ("imaginary", )


class TestImaginaryUnit:

    def test_top_level(self):
        assert value("x = 2.0 + 3.0*i\n") == 2 + 3j
        assert lines("i * i\n") == ["-1.0 ∈ ℂ"]

    def test_function(self):
        src = "def f(t: ℝ): ℂ:\n    return t * i\nx = f(2.0)\n"
        assert type_errors(src) == []
        assert value(src) == 2j

    def test_part_of_a_name(self):
        assert value("iθ = 2.0\nθi = 3.0\nx = iθ * θi\n") == 6.0

    def test_superscript(self):
        """``i²`` is a power of the unit, or of a variable ``i``."""
        assert value("x = i²\n") == -1
        assert value("def f(y: ℝ): ℝ:\n"
                     "    return y * real(i²)\n"
                     "x = f(2.0)\n") == -2.0
        assert value("def f(): ℝ:\n"
                     "    s = 0.0\n"
                     "    for i : ℕ(4):\n"
                     "        s += i²\n"
                     "    return s\n"
                     "x = f()\n") == 14.0
        assert value("i = 3.0\nx = i²\n") == 9.0
        assert value("i² = 5.0\nx = i²\n") == 5.0

    def test_loop_index_in_print(self):
        src = ("def f(): ℝ:\n"
               "    a = [3.0, 5.0]\n"
               "    for i : ℕ(2):\n"
               "        for j : ℕ(2):\n"
               "            print(a[i])\n"
               "    return 0.0\n"
               "f()\n")
        assert [float(s.split()[0])
                for s in lines(src)] == [3.0, 3.0, 5.0, 5.0, 0.0]

    @pytest.mark.parametrize("src", [
        "i = 3.0\nx = i * 2.0\n",
        "i : ℝ = 3.0\nx = i * 2.0\n",
        "i, k = 3.0, 2.0\nx = i * k\n",
        "i = 3.0\ndef f(k: ℝ): ℝ:\n    return k * i\nx = f(2.0)\n",
        "def f(i: ℝ): ℝ:\n    return 2.0 * i\nx = f(3.0)\n",
        "def f(k: ℝ): ℝ:\n    i = k + 1.0\n    return k * i\nx = f(2.0)\n",
        "class A(i: ℝ):\n    def f(k: ℝ) → ℝ:\n        return k * i\n"
        "a : A = A(3.0)\nx = a.f(2.0)\n",
        "x = 0.0\nfor i : ℕ(4):\n    x += i\n",
        "def f(v: ℝ[n]): ℝ:\n    s = 0.0\n    for i:\n        s += v[i] * i\n"
        "    return s\nx = f([1.0, 2.0, 2.0])\n",
        "y = for i : ℕ(4) → i\nx = sum(y)\n",
    ])
    def test_bound(self, src):
        assert type_errors(src) == []
        assert value(src) == 6.0

    def test_first_assignment_reads_the_unit(self):
        assert value("i = 2.0 * i\nx = i\n") == 2j

    def test_unit_again_after_a_loop(self):
        assert value("for i : ℕ(3):\n    print(i)\nx = 2.0 * i\n") == 2j
        src = ("def f(t: ℝ): ℂ:\n"
               "    s = 0.0\n"
               "    for i : ℕ(3):\n"
               "        s += i\n"
               "    return s + t * i\n"
               "x = f(2.0)\n")
        assert type_errors(src) == []
        assert value(src) == 3 + 2j

    @pytest.mark.parametrize("src, node", [
        ("i : Symbol\ni\n", I_NAME),
        ("i, k : Symbol\ni\n", I_NAME),
        ("solve i : ℝ where i == 2.0\ni\n", I_NAME),
        ("from m import i\ni\n", I_NAME),
        ("def i(x: ℝ): ℝ:\n    return x\ni\n", I_NAME),
        ("k = 1.0\nif k > 0.0:\n    i = 2.0\nelse:\n    k = 3.0\ni\n", I_NAME),
        ("for k : ℕ(2):\n    i = 2.0\ni\n", I_NAME),
        ("y = for i : ℕ(2) → i\ni\n", I_UNIT),
        ("def f(i: ℝ): ℝ:\n    return i\ni\n", I_UNIT),
        ("def f(x: ℝ): ℝ:\n    i = x\n    return i\ni\n", I_UNIT),
    ])
    def test_scope_at_the_end_of_a_program(self, src, node):
        assert ast_of(src)[-1][1] == node

    def test_scope_in_blocks(self):
        # the range is outside of the scope of the loop variable, and one
        # branch does not see the assignments of the other
        loop, = ast_of("for i : ℕ(len(i)):\n    print(i)\n")
        assert loop[3] == ("call", "len", [I_UNIT])
        assert loop[4] == [("for_call", "print", [I_NAME])]
        branch = ast_of("k = 1.0\nif k > 0.0:\n    i = 2.0\nelse:\n"
                        "    print(i)\n")[-1]
        assert branch[3] == [("for_call", "print", [I_UNIT])]

    @pytest.mark.parametrize("head, tail", [
        ("def f(v: ℝ[3]): ℝ:\n", "x = f([0.0, 1.0, 2.0])\n"),
        ("class M(w: ℝ):\n    def f(v: ℝ[3]) → ℝ:\n",
         "m : M = M(1.0)\nx = m.f([0.0, 1.0, 2.0])\n"),
    ])
    @pytest.mark.parametrize(
        "body, expected",
        [
            # read before the assignment that binds it, in the iteration before
            ("s = 0.0\nfor k : ℕ(3):\n    if v[k] > 0.0:\n        s += i\n"
             "    i = 2.0 * v[k] + 1.0\nreturn s\n", 4.0),
            # assigned in one branch, read in the other
            ("s = 0.0\nfor k : ℕ(3):\n    if v[k] > 0.0:\n        s += i\n"
             "    else:\n        i = 1.5\nreturn s\n", 3.0),
            # assigned in a nested loop, read before it
            ("s = 0.0\nfor k : ℕ(3):\n    if k > 0:\n        s += i\n"
             "    for j : ℕ(2):\n        i = v[k] + j\nreturn s\n", 3.0),
            # assigned in the body of its own loop, read after the loop
            ("s = 0.0\nfor i : ℕ(3):\n    i = v[i] + 1.0\nreturn s + i\n", 3.0
             ),
        ])
    def test_carried_between_iterations(self, head, tail, body, expected):
        indent = "        " if head.startswith("class") else "    "
        body = "".join(indent + line for line in body.splitlines(True))
        assert value(head + body + tail) == expected

    def test_carried_between_top_level_iterations(self):
        src = ("v = [0.0, 1.0, 2.0]\n"
               "for k : ℕ(3):\n"
               "    if v[k] > 0.0:\n"
               "        i = i * 2.0\n"
               "    else:\n"
               "        i = 1.0\n"
               "x = i\n")
        assert value(src) == 4.0

    @pytest.mark.parametrize("src, error", [
        ("for k : ℕ(2):\n    x = i\n    i = 1.0\n", NameError),
        ("def f(v: ℝ): ℝ:\n    for k : ℕ(2):\n        s = i\n"
         "        i = v\n    return s\nf(1.0)\n", UnboundLocalError),
        ("def f(v: ℝ): ℝ:\n    if v > 5.0:\n        i = v\n"
         "    return i\nf(1.0)\n", UnboundLocalError),
    ])
    def test_read_before_the_assignment_is_not_the_unit(self, src, error):
        with pytest.raises(error, match="'i'"):
            run_phyk(src)

    @pytest.mark.parametrize("late", [
        "i = 3.0\n",
        "for k : ℕ(2):\n    i = 3.0\n",
        "i : Symbol\n",
        "def i(x: ℝ): ℝ:\n    return x\n",
    ])
    @pytest.mark.parametrize("reader", [
        "def f(t: ℝ): ℂ:\n    return t * i\n",
        "class f(w: ℝ):\n    def g(t: ℝ) → ℂ:\n        return t * i\n",
    ])
    def test_variable_defined_after_a_function_reads_the_unit(
            self, reader, late):
        with pytest.raises(SyntaxError, match="'f' uses 'i' as the imaginary"):
            ast_of(reader + late)
        # a loop variable or parameter called i is not visible in f
        ast_of(reader + "for i : ℕ(2):\n    print(i)\n"
               "def h(i: ℝ): ℝ:\n    return i\n")

    def test_solve_constant_ends_with_the_block(self):
        src = ("solve y : ℝ where:\n"
               "    i : ℝ = 2.0\n"
               "    i * y == 4.0\n")
        assert value(src + "x = 1.0 + 2.0 * i\n") == 1 + 2j
        src += "def f(t: ℝ): ℂ:\n    return t * i\nx = f(3.0)\n"
        assert type_errors(src) == []
        assert value(src) == 3j

    def test_solve_block(self):
        block = ast_of("solve y : ℝ where:\n"
                       "    i : ℝ = 2.0\n"
                       "    i * y == 6.0\n")[0][4]
        assert block[2][1] == ("mul", I_NAME, ("var", "y"))


class TestIndexInTopLevelBlock:
    # `s[i]` used to work in most of these only because `i` had its own token

    @pytest.mark.parametrize("rhs", ["s[k]", "s[0]", "f(s[k])"])
    def test_unpack(self, rhs):
        src = ("def f(v: ℝ[2]): ℝ[2]:\n    return v\n"
               "s = [[1.0, 2.0], [1.0, 2.0]]\n"
               "x = 0.0\n"
               f"for k : ℕ(2):\n    a, b = {rhs}\n    x += a * b\n")
        assert value(src) == 4.0

    @pytest.mark.parametrize("arg", ["v[k]", "v[k] + 0.0", "(v[k])"])
    @pytest.mark.parametrize("block", ["for k : ℕ(1, 2):", "if k > 0:"])
    def test_print(self, block, arg):
        src = f"v = [1.0, 2.0]\nk = 1\n{block}\n    print({arg})\n"
        assert lines(src) == ["2.0 ∈ ℝ"]

    def test_print_string(self):
        assert "a" in capture_output("for k : ℕ(1):\n    print('a')\n")

    def test_method_argument_and_field_value(self):
        src = ("class A(w: ℝ):\n    def show(y: ℝ):\n        print(y)\n"
               "a : A = A(0.0)\nv = [1.0, 2.0]\n"
               "for k : ℕ(2):\n    a.show(v[k])\n    a.w = v[k]\n"
               "x = a.w\n")
        assert [s.split()[0] for s in lines(src)] == ["1.0", "2.0"]
        assert value(src) == 2.0

    def test_assign_to_an_index_expression(self):
        src = ("x = [0.0, 0.0, 0.0]\n"
               "for k : ℕ(2):\n    x[k + 1] = 3.0\n    x[0] = 1.0\n")
        assert value(src) == [1.0, 3.0, 3.0]
