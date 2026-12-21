from pathlib import Path

import pytest
from tests.conftest import exec_phyk, run_phyk
import torch

from physika.lexer import lexer
from physika.parser import parser, symbol_table
from physika.utils.import_manager import resolve_imports


@pytest.fixture(scope="module")
def numeric_ns():
    """
    Execute greek_letter_and_scientific_notation.phyk, build unified AST,
    execute; return namespace.
    """
    return exec_phyk("greek_letter_and_scientific_notation")


class TestScientifiNotation:
    """Tests for scientific notation `e`"""

    def test_scientific_notation_values(self, numeric_ns):
        # Test scientific notation declarations
        assert float(numeric_ns["x"]) == 1e5
        assert float(numeric_ns["y"]) == 3e5
        assert float(numeric_ns["z"]) == 4e5


class TestGreekLetters:
    """Tests for Greek letter variables"""

    def test_basic_declarations(self, numeric_ns):
        # Test greek letters variable declarations
        assert float(numeric_ns["α"]) == float(1.0)
        assert float(numeric_ns["β"]) == float(2.0)
        assert float(numeric_ns["σ"]) == 5.6704e-8
        assert float(numeric_ns["ψ"]) == float(0.5)
        assert torch.equal(numeric_ns["greek_letters_array"],
                           torch.tensor([1.0, 2.0]))

    def test_numeric_operations(self, numeric_ns):
        # Test greek letters operations
        assert float(numeric_ns["results"]) == pytest.approx(3.0)

    def test_gradients(self, numeric_ns):
        # Test greek letters gradients correctness
        assert float(numeric_ns["grad_μ"]) == pytest.approx(4.0)

    def test_if_else(self, numeric_ns):
        # Test greek letters if-else
        assert float(numeric_ns["result_if"]) == pytest.approx(2.0)

    def test_for_loop(self, numeric_ns):
        # Test greek letters for loop
        assert float(numeric_ns["sum_Ω"]) == pytest.approx(1.5)


class TestAdditionalIdentifierCharacters:
    """Tests for Additional identifier characters."""

    def test_circumflex(self, numeric_ns):
        # Test for `◌̂`.
        assert float(numeric_ns["z_hat"]) == 9.0


class TestModifierLetters:
    """Tests for Modifier letter symbols."""

    def test_tranpose(self, numeric_ns):
        # Test matrix transpose correctness
        assert numeric_ns["a_T"].tolist() == [[1, 4], [2, 5], [3, 6]]


class TestMathematicalOperators:
    """Tests for mathematical operator symbols."""

    def test_summation(self, numeric_ns):
        # Test for summation ∑ symbol.
        assert numeric_ns["sum_p"] == 6
        assert numeric_ns["dot_p_q"] == 32

        # Test differentiability simple program.
        src = ("p: ℝ[3] = [1.0, 2.0, 3.0]\n"
               "q: ℝ[3] = [4.0, 5.0, 6.0]\n"
               "\n"
               "dot_p_q: ℝ = ∑(for i:ℕ(3) → p[i] * q[i])\n"
               "\n"
               "diff_p: ℝ[3] = ∇(dot_p_q, p)\n"
               "diff_q: ℝ[3] = ∇(dot_p_q, q)\n")

        ns = run_phyk(src)
        assert ns["diff_p"].tolist() == [4, 5, 6]
        assert ns["diff_q"].tolist() == [1, 2, 3]

        # Test differentiability nested loop.
        nested_src = (
            "A: ℝ[2, 3] = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]\n"
            "total: ℝ = ∑(for i:ℕ(2) → for j:ℕ(3) → A[i, j] * A[i, j])\n"
            "diff_A: ℝ[2, 3] = ∇(total, A)")
        nested_ns = run_phyk(nested_src)
        assert nested_ns["diff_A"].tolist() == [[2, 4, 6], [8, 10, 12]]

    @pytest.mark.xfail(raises=RuntimeError,
                       strict=True,
                       reason="∇ with respect to a class field: the field is "
                       "a buffer that does not require grad")
    def test_summation_class_field_gradient(self):
        # Test differentiability class program.
        class_src = ("class DotProduct:\n"
                     "  p: ℝ[3]\n"
                     "  def dot(q: ℝ[3]): ℝ:\n"
                     "      return ∑(for i:ℕ(3) → this.p[i] * q[i])\n"
                     "  def grad_p(q: ℝ[3]): ℝ[3]:\n"
                     "      return ∇(this.dot(q), this.p)\n"
                     "p: ℝ[3] = [1.0, 2.0, 3.0]\n"
                     "q: ℝ[3] = [4.0, 5.0, 6.0]\n"
                     "obj: DotProduct = DotProduct(p)\n"
                     "diff_class_p: ℝ[3] = obj.grad_p(q)\n")
        class_ns = run_phyk(class_src)
        assert class_ns["diff_class_p"].tolist() == [4, 5, 6]

    def test_abs(self, numeric_ns):
        # Test for absolute value |..| symbol
        assert numeric_ns["abs_v"] == 1
        assert numeric_ns["abs_v_expr"] == 400002  # |z + 2|, z = 4e5

        # Test differentiability at program level.
        src = ("x: ℝ = -3.0\n"
               "y: ℝ = |x|\n"
               "diff_x: ℝ = ∇(y, x)\n")

        ns = run_phyk(src)
        assert ns["diff_x"].item() == -1

        # Test differentiability inside function.
        func_src = ("def f(x: ℝ): ℝ:\n"
                    "    return |x|\n"
                    "a: ℝ = -2.0\n"
                    "diff_a: ℝ = ∇(f(a), a)\n")

        func_ns = run_phyk(func_src)
        assert func_ns["diff_a"].item() == -1

    @pytest.mark.xfail(raises=RuntimeError,
                       strict=True,
                       reason="∇ with respect to a class field: the field is "
                       "a buffer that does not require grad")
    def test_abs_class_field_gradient(self):
        # Test differentiability inside class.
        class_src = ("class A:\n"
                     "    x: ℝ\n"
                     "    def grad_x(): ℝ:\n"
                     "        return ∇(|this.x|, this.x)\n"
                     "obj: A = A(-4.0)\n"
                     "diff_class_x: ℝ = obj.grad_x()\n")

        class_ns = run_phyk(class_src)
        assert class_ns["diff_class_x"].item() == -1


class TestBarredLetters:
    """Names with a bar (U+0304) or a hat (U+0302) over a letter."""

    def test_barred_names(self):
        src = ("A\u0304: ℝ = 2.0\n"
               "a\u0304: ℝ = 1.0\n"
               "B\u0304: ℝ = 3.0\n"
               "X\u0304: ℝ = A\u0304 + a\u0304 + B\u0304\n")
        ns = run_phyk(src)
        assert float(ns["A_bar"]) == 2.0
        assert float(ns["a_bar"]) == 1.0
        assert float(ns["B_bar"]) == 3.0
        assert float(ns["X_bar"]) == pytest.approx(6.0)

    def test_hat_names(self):
        src = ("m̂: ℝ = 2.0\n"
               "v̂: ℝ = 4.0\n"
               "x̂: ℝ = m̂ / v̂\n")
        ns = run_phyk(src)
        assert float(ns["m_hat"]) == 2.0
        assert float(ns["x_hat"]) == pytest.approx(0.5)

    def test_accented_i(self):
        # `i` alone is the imaginary unit, `i` with a mark is a name
        ns = run_phyk("i\u0302: ℝ = 2.0\n"
                      "\u012B: ℝ = 3.0\n"
                      "y: ℝ = i\u0302 * i\u0304\n")
        assert float(ns["y"]) == 6.0

    def test_type_letters(self):
        # `R`, `Z`, `N` are types, but not with a mark
        ns = run_phyk("R\u0304: ℝ = 2.0\nN\u0302: ℝ = 3.0\n")
        assert float(ns["R_bar"]) == 2.0
        assert float(ns["N_hat"]) == 3.0

    def test_precomposed_letters(self):
        # U+0100 and `A` + U+0304 are the same name, before and after
        ns = run_phyk("\u0100: ℝ = 2.0\n"
                      "\u00EA: ℝ = A\u0304 + 1.0\n"
                      "\u1E8B: ℝ = e\u0302 + 1.0\n"
                      "y: ℝ = x\u0307 + 1.0\n")
        assert float(ns["A_bar"]) == 2.0
        assert float(ns["e_hat"]) == 3.0
        assert float(ns["y"]) == 5.0

    def test_strings_and_comments_are_unchanged(self):
        ns = run_phyk("# \u0100, \u00E9\n"
                      "s: string = \"\u0100\u00E9 A\u0304\"\n")
        assert ns["s"] == "\u0100\u00E9 A\u0304"

    def test_unsupported_accent(self):
        with pytest.raises(SyntaxError, match="Illegal character"):
            run_phyk("\u00E9: ℝ = 2.0\n")

    def test_attributes(self):
        src = ("class P:\n"
               "    v\u0304: ℝ\n"
               "    def f(): ℝ:\n"
               "        return this.v\u0304 * 2.0\n"
               "p: P = P(2.0)\n"
               "y: ℝ = p.v\u0304 + p.f()\n")
        assert float(run_phyk(src)["y"]) == 6.0

    def test_mathematical_partial(self):
        # 𝜕 is not allowed in Python names, so it is renamed like ∂
        assert float(run_phyk("𝜕x: ℝ = 2.0\n")["partial_x"]) == 2.0


class TestNameCollisions:
    """Two spellings of one generated name must not be merged silently."""

    @pytest.mark.parametrize("first, second, name", [
        ("A\u0304", "A_bar", "A_bar"),
        ("x²", "x_sq", "x_sq"),
        ("x\u0304\u0304", "x\u0304_bar", "x_bar_bar"),
        ("∂x", "partial_x", "partial_x"),
        ("𝘓", "L", "L"),
        ("xᵢ", "xi", "xi"),
    ])
    def test_collision(self, first, second, name):
        src = f"{first}: ℝ = 1.0\n\n{second}: ℝ = 2.0\n"
        with pytest.raises(SyntaxError) as error:
            run_phyk(src)
        assert str(error.value) == (
            f"'{first}' (line 1) and '{second}' (line 3) are both compiled "
            f"to '{name}'; use one spelling or rename one of them")

    def test_whole_program_is_checked(self):
        # the two names are in different functions
        src = ("def f(x²: ℝ): ℝ:\n    return x²\n"
               "def g(x_sq: ℝ): ℝ:\n    return x_sq\n")
        with pytest.raises(SyntaxError, match="line 1.*line 3"):
            run_phyk(src)

    def test_next_program_starts_clean(self):
        run_phyk("x²: ℝ = 1.0\n")
        run_phyk("x_sq: ℝ = 1.0\n")
        with pytest.raises(SyntaxError):
            run_phyk("x²: ℝ = 1.0\nx_sq: ℝ = 1.0\n")
        run_phyk("x²: ℝ = 1.0\n")

    def test_lines_restart_for_each_program(self):
        parser.parse("a: ℝ = 1.0\nb: ℝ = 2.0\n", lexer=lexer)
        ast = parser.parse("a: ℝ = 1.0\n", lexer=lexer)
        assert ast[0][-1] == 1

    def test_attributes_are_separate(self):
        # the field `x²` and the parameter `x_sq` cannot be confused
        src = ("p.x²\nx_sq: ℝ = 1.0\n")
        parser.parse(src, lexer=lexer)
        with pytest.raises(SyntaxError):
            parser.parse("p.x²\np.x_sq\n", lexer=lexer)

    def test_square_in_solve_is_an_exponent(self):
        parser.parse("x_sq: ℝ = 4.0\nsolve x : ℤ where x² == 4\n", lexer=lexer)

    def test_imported_definitions(self, tmp_path: Path):
        # `f` brings its helper `h²` along, which the importing file
        # would share with its own `h_sq`
        (tmp_path / "helpers.phyk").write_text(
            "def h²(x: ℝ): ℝ:\n    return x\n"
            "def f(x: ℝ): ℝ:\n    return h²(x)\n",
            encoding="utf-8")

        def load(src):
            symbol_table.clear()
            ast = parser.parse(src, lexer=lexer)
            return resolve_imports(ast, tmp_path / "main.phyk", lexer.names)

        load("from helpers import f\nf(1.0)\n")
        with pytest.raises(SyntaxError, match="line 2.*'helpers', line 1"):
            load("from helpers import f\nh_sq: ℝ = f(1.0)\n")
