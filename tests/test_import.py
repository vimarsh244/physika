from pathlib import Path
from physika.utils.import_manager import (find_module,
                                          collect_func_dependencies,
                                          resolve_imports)
from physika.parser import symbol_table
from physika.lexer import lexer

import pytest
from tests.conftest import exec_phyk, run_phyk, type_errors

r_tol = 1e-02


@pytest.fixture(scope="module")
def numeric_ns():
    """
    Execute example_import_statement.phyk, build unified AST, execute; return
    namespace.
    """
    return exec_phyk("example_import_statement")


class TestExampleImportFile:
    """Tests for ``example_import_statement.phyk`` file"""

    def test_single_import(self, numeric_ns):
        """Test single import statements"""
        assert "fact_results" in numeric_ns
        assert numeric_ns["fact_results"] == 1.0

    def test_multiple_import(self, numeric_ns):
        """Test multiple import statements"""
        assert "torch_funcs_results" in numeric_ns
        assert "f_results" in numeric_ns

        torch_results = numeric_ns["torch_funcs_results"]

        assert len(torch_results) == 6

        assert abs(numeric_ns["f_results"].item() - 0.5403) < r_tol

    def test_import_class(self, numeric_ns):
        """Test import class from another file"""
        class_value = numeric_ns["class_value"]
        assert class_value == 1

    def test_import_array(self, numeric_ns):
        """Test import array and perform operations"""
        v = numeric_ns["v"]
        grad_f_x = numeric_ns["grad_f_x"]
        assert v.tolist() == [[1.0], [2.0], [6.0]]
        assert grad_f_x == 12

    def test_import_from_different_directory(self, numeric_ns):
        """Test import from another directory"""
        assert "superbee" in numeric_ns

        phi = numeric_ns["φ"]
        assert len(phi) == 5
        assert phi.tolist() == [0.0, 0.0, 1.0, 1.0, 2.0]

    def test_import_from_std(self, numeric_ns):
        """Test correctness of std imports"""
        gaussian_results = numeric_ns["gaussian_results"]
        assert gaussian_results.tolist() == [1.0, 2.0, 3.0]

    def test_imported_statement_runtime_error(self):
        """Test runtime error in import statement"""
        src = ("from examples.example_tensors import v\n"
               "v[3]")
        with pytest.raises(
                IndexError,
                match="index 3 is out of bounds for dimension 0 with size 3",
        ):
            run_phyk(src, "examples/example_tensors.phyk")

    def test_imported_statement_type_error(self):
        """Test type error in import statement"""
        src = ("from examples.physika_class import ExampleClass\n"
               "obj = ExampleClass()\n"
               "obj.another_method()")

        errors = type_errors(
            src,
            "examples/physika_class.phyk",
        )
        assert len(errors) == 1
        assert "Class 'ExampleClass' has no method 'another_method'" in errors[
            0]


class TestImportManager:
    """Tests for physika/import_manager.py file"""

    def test_find_module(self):
        """
        find_module should correctly locate a Physika module file.
        """
        source_file_path = Path(
            "examples/example_import_statement.phyk").resolve()
        module_path = find_module("factorial", source_file_path)

        assert module_path.name == "factorial.phyk"
        assert module_path.exists()

    def test_collect_func_dependencies(self):
        """
        collect_func_dependencies should return the requested function
        and all the dependent functions.

        physika program to generate this ``module_symbols``
        ```
        def dependent_f(x: R): R:
            return x**2

        def square_f(x: R): R:
            return dependent_f(x)
        ```
        """
        module_symbols = {
            "dependent_f": {
                "type": "function",
                "value": {
                    "params": [("x", "ℝ")],
                    "return_type": "ℝ",
                    "body": ("pow", ("var", "x"), ("num", 2)),
                    "has_loop": False,
                    "statements": [],
                },
            },
            "square_f": {
                "type": "function",
                "value": {
                    "params": [("x", "ℝ")],
                    "return_type": "ℝ",
                    "body": ("call", "dependent_f", [("var", "x")]),
                    "has_loop": False,
                    "statements": [],
                },
            },
        }
        # square_f depends on dependent_f
        deps = collect_func_dependencies("square_f", module_symbols, set())
        assert "square_f" in deps
        assert "dependent_f" in deps

    def test_resolve_imports(self):
        """
        resolve_imports should append only explicitly imported
        symbols to the program AST.
        """

        symbol_table.clear()
        lexer.lexer.lineno = 1

        local_program_ast = [("import", "factorial", ["fact"]),
                             ("expr", ("call", "fact", [("num", 1.0)]), 0)]

        source_file_path = Path(
            "examples/example_import_statement.phyk").resolve()

        resolved = resolve_imports(local_program_ast, source_file_path)

        # imported function definition added
        assert resolved[0][0] == "func_def"
        assert resolved[0][1] == "fact"

        # original program expression preserved
        assert resolved[1] == ("expr", ("call", "fact", [("num", 1.0)]), 0)

    def test_import_function_and_its_helper_any_order(self):
        """
        Importing a function together with one of its helper functions
        should work regardless of the order in the import statement.
        """

        src = (
            "from tutorials.linear_solve_gaussian_elimination import gaussian_solve, get_2d_array_num_rows\n"  # noqa
            "a: ℝ[2, 2] = [[1, 2], [3, 4]]\n"
            "num_rows: ℝ = get_2d_array_num_rows(a)")
        ns = run_phyk(src, "tutorials/linear_solve_gaussian_elimination.phyk")
        assert ns["num_rows"] == 2

        src = (
            "from tutorials.linear_solve_gaussian_elimination import get_2d_array_num_rows, gaussian_solve\n"  # noqa
            "a: ℝ[2, 2] = [[1, 2], [3, 4]]\n"
            "num_rows: ℝ = get_2d_array_num_rows(a)")
        ns = run_phyk(src, "tutorials/linear_solve_gaussian_elimination.phyk")
        assert ns["num_rows"] == 2


def run_modules(tmp_path, **modules):
    """
    Write each ``name=source`` as ``name.phyk`` and run ``main``, which must
    type check; return its namespace.
    """
    for name, source in modules.items():
        (tmp_path / f"{name}.phyk").write_text(source, encoding="utf-8")
    main = str(tmp_path / "main.phyk")
    assert type_errors(modules["main"], main) == []
    return run_phyk(modules["main"], main)


class TestTransitiveImports:
    """Imported definitions bring everything they use"""

    SQ = "def sq(x: ℝ): ℝ:\n    return x * x\n"

    def test_import_chain(self, tmp_path):
        """The importer does not name what its imports import."""
        ns = run_modules(tmp_path,
                         c=self.SQ,
                         b=("from c import sq\n"
                            "def quad(x: ℝ): ℝ:\n"
                            "    return sq(sq(x))\n"),
                         main="from b import quad\ny: ℝ = quad(2.0)\n")
        assert ns["y"] == 16.0

    def test_helper_import_stays_allowed(self, tmp_path):
        """Importing the same definition along two paths is not a clash."""
        ns = run_modules(tmp_path,
                         c=self.SQ,
                         b=("from c import sq\n"
                            "def quad(x: ℝ): ℝ:\n"
                            "    return sq(sq(x))\n"),
                         main=("from b import quad, sq\n"
                               "from c import sq\n"
                               "y: ℝ = quad(2.0) + sq(3.0)\n"))
        assert ns["y"] == 25.0

    @pytest.mark.parametrize("helper_in_module", [True, False])
    def test_class_method_helper(self, tmp_path, helper_in_module):
        """Helpers called only by methods are imported with the class."""
        ns = run_modules(
            tmp_path,
            c=self.SQ,
            b=((self.SQ if helper_in_module else "from c import sq\n") +
               "class Sq:\n"
               "    k: ℝ\n"
               "    def eval(x: ℝ): ℝ:\n"
               "        y: ℝ = sq(x)\n"
               "        return this.k * y\n"),
            main=("from b import Sq\n"
                  "m: Sq = Sq(3.0)\n"
                  "y: ℝ = m.eval(2.0)\n"))
        assert ns["y"] == 12.0

    def test_function_imports_the_class_it_builds(self, tmp_path):
        """A constructor call and a return type are dependencies."""
        ns = run_modules(tmp_path,
                         b=("class Vec:\n"
                            "    x: ℝ\n"
                            "    def twice(): ℝ:\n"
                            "        return 2.0 * this.x\n"
                            "def make(x: ℝ): Vec:\n"
                            "    return Vec(x)\n"),
                         main="from b import make\ny: ℝ = make(3.0).twice()\n")
        assert ns["y"] == 6.0

    def test_function_passed_by_name(self, tmp_path):
        """``grad(f, x)`` refers to ``f`` without calling it."""
        ns = run_modules(tmp_path,
                         b=(self.SQ + "def slope(x: ℝ): ℝ:\n"
                            "    return grad(sq, x)\n"),
                         main="from b import slope\ny: ℝ = slope(3.0)\n")
        assert ns["y"] == 6.0

    def test_cycle_between_functions(self, tmp_path):
        """Modules can import each other's functions."""
        ns = run_modules(tmp_path,
                         p=("from q import g\n"
                            "def f(x: ℝ): ℝ:\n"
                            "    return x + 1.0\n"
                            "def h(x: ℝ): ℝ:\n"
                            "    return g(x) + 1.0\n"),
                         q=("from p import f\n"
                            "def g(x: ℝ): ℝ:\n"
                            "    return 10.0 * f(x)\n"),
                         main="from p import h\ny: ℝ = h(1.0)\n")
        assert ns["y"] == 21.0

    def test_cycle_through_the_program(self, tmp_path):
        """A module can import from the program that imports it."""
        ns = run_modules(tmp_path,
                         q=("from main import f, c\n"
                            "def g(x: ℝ): ℝ:\n"
                            "    return c * f(x)\n"),
                         main=("from q import g\n"
                               "c: ℝ = 10.0\n"
                               "def f(x: ℝ): ℝ:\n"
                               "    return x + 1.0\n"
                               "y: ℝ = g(1.0)\n"))
        assert ns["y"] == 20.0
        assert not any("__" in n for n in symbol_table)

    def test_missing_name_in_nested_module(self, tmp_path):
        with pytest.raises(ImportError, match="cannot import 'nope' from 'c'"):
            run_modules(tmp_path,
                        c=self.SQ,
                        b=("from c import nope\n"
                           "def f(x: ℝ): ℝ:\n"
                           "    return nope(x)\n"),
                        main="from b import f\n")

    def test_unused_import_of_a_module_is_not_loaded(self, tmp_path):
        """Only what the program needs has to be importable."""
        ns = run_modules(tmp_path,
                         c="def sq(x: ℝ): ℝ:\n    return -x\n",
                         b=("from notthere import zzz\n"
                            "from c import sq, nope\n" + self.SQ +
                            "def dbl(x: ℝ): ℝ:\n"
                            "    return x * 2.0\n"),
                         main="from b import dbl\ny: ℝ = dbl(2.0)\n")
        assert ns["y"] == 4.0
        with pytest.raises(ImportError, match="'sq' .* also defined in"):
            run_modules(tmp_path, main="from b import sq\n")


class TestImportedConstants:
    """Top-level declarations used by imported definitions"""

    def test_constant_comes_with_function(self, tmp_path):
        ns = run_modules(tmp_path,
                         b=("π: ℝ = 3.14159\n"
                            "def area(r: ℝ): ℝ:\n"
                            "    return π * r * r\n"),
                         main="from b import area\ny: ℝ = area(1.0)\n")
        assert ns["y"] == pytest.approx(3.14159)

    def test_constant_computed_from_others(self, tmp_path):
        """Declarations run in an order where each value is defined."""
        ns = run_modules(tmp_path,
                         c="π: ℝ = 3.0\n",
                         b=("from c import π\n"
                            "def double(x: ℝ): ℝ:\n"
                            "    return two * x\n"
                            "two: ℝ = 2.0\n"
                            "τ: ℝ = double(π)\n"
                            "class Circle:\n"
                            "    r: ℝ\n"
                            "    def length(): ℝ:\n"
                            "        return τ * this.r\n"),
                         main=("from b import Circle\n"
                               "o: Circle = Circle(2.0)\n"
                               "y: ℝ = o.length()\n"))
        assert ns["y"] == 12.0

    def test_constant_reassigned_in_its_module(self, tmp_path):
        ns = run_modules(tmp_path,
                         b=("a: ℝ = 1.0\n"
                            "b0: ℝ = a\n"
                            "a = a + 1.0\n"
                            "def f(): ℝ:\n"
                            "    return 10.0 * a + b0\n"),
                         main="from b import f, a\ny: ℝ = f()\n")
        assert ns["y"] == 21.0
        assert ns["a"] == 2.0

    def test_overwritten_declaration_is_left_out(self, tmp_path):
        """Only the declarations that give the final value are needed."""
        ns = run_modules(tmp_path,
                         b="v: ℝ = missing(1.0)\nv: ℝ = 2.0\nv = v + 1.0\n",
                         main="from b import v\n")
        assert ns["v"] == 3.0

    def test_only_declarations_run(self, tmp_path, capsys):
        """Self-tests and unused declarations of a module stay out."""
        ns = run_modules(tmp_path,
                         b=("k: ℝ = 2.0\n"
                            "def f(x: ℝ): ℝ:\n"
                            "    return k * x\n"
                            "unused: ℝ = f(5.0)\n"
                            "f(100.0)\n"
                            "print(k)\n"),
                         main="from b import f\ny: ℝ = f(1.0)\n")
        assert ns["y"] == 2.0
        assert "unused" not in ns and "b__unused" not in ns
        assert capsys.readouterr().out == ""

    def test_locals_are_not_constants(self, tmp_path):
        """Parameters, locals, loop variables and sizes are not looked up."""
        ns = run_modules(tmp_path,
                         b=("x: ℝ = 1.0\n"
                            "n: ℕ = 7\n"
                            "s: ℝ = 9.0\n"
                            "k: ℕ = 5\n"
                            "def f(x: ℝ[n]): ℝ:\n"
                            "    s: ℝ = 0.0\n"
                            "    for k: ℕ(n):\n"
                            "        s += x[k]\n"
                            "    return s\n"),
                         main=("from b import f\n"
                               "v: ℝ[3] = [1.0, 2.0, 3.0]\n"
                               "y: ℝ = f(v)\n"))
        assert ns["y"] == 6.0
        assert not {"x", "n", "s", "k"} & ns.keys()

    @pytest.mark.parametrize("change", [
        "for j: ℕ(3):\n    s += 1.0\n",
        "if s < 1.0:\n    s = 2.0\n",
    ])
    @pytest.mark.parametrize("name", ["f", "s", "t"])
    def test_value_finished_by_other_statements(self, tmp_path, change, name):
        """Those statements do not run, so the value would be wrong."""
        with pytest.raises(ImportError, match=r"value of 's' \(.*b.phyk\)"):
            run_modules(tmp_path,
                        b=("s: ℝ = 0.0\n" + change + "t: ℝ = s\n"
                           "def f(x: ℝ): ℝ:\n"
                           "    return s + x\n"),
                        main=f"from b import {name}\n")

    def test_array_finished_by_element_assignment(self, tmp_path):
        with pytest.raises(ImportError, match="value of 'v'"):
            run_modules(tmp_path,
                        b="v: ℝ[2] = [1.0, 2.0]\nv[0] = 9.0\n",
                        main="from b import v\n")

    def test_later_change_does_not_matter(self, tmp_path):
        """``t`` is computed before the loop, and ``s`` set after it."""
        ns = run_modules(tmp_path,
                         b=("s: ℝ = 1.0\n"
                            "t: ℝ = s + 1.0\n"
                            "for j: ℕ(3):\n"
                            "    s += 1.0\n"
                            "s = 7.0\n"
                            "def f(): ℝ:\n"
                            "    return 10.0 * s + t\n"),
                         main="from b import f\ny: ℝ = f()\n")
        assert ns["y"] == 72.0

    def test_cycle_between_constants(self, tmp_path):
        with pytest.raises(ImportError,
                           match=r"circular import.*'a' \(p.phyk\) -> "
                           r"'b' \(q.phyk\) -> 'a' \(p.phyk\)"):
            run_modules(tmp_path,
                        p="from q import b\na: ℝ = b + 1.0\n",
                        q="from p import a\nb: ℝ = a + 1.0\n",
                        main="from p import a\n")

    def test_value_the_program_defines_too_late(self, tmp_path):
        with pytest.raises(ImportError, match=r"circular import.*'c' \(main"):
            run_modules(tmp_path,
                        q="from main import c\nd: ℝ = 2.0 * c\n",
                        main="from q import d\nc: ℝ = 1.0\n")

    def test_name_imported_in_a_circle(self, tmp_path):
        with pytest.raises(ImportError,
                           match="circular import of 'a': p -> q -> p"):
            run_modules(tmp_path,
                        p="from q import a\n",
                        q="from p import a\n",
                        main="from p import a\n")


class TestNameClashes:
    """Every function uses the names of its own module"""

    HELPER = ("def helper(x: ℝ): ℝ:\n"
              "    return x + 100.0\n"
              "def f(x: ℝ): ℝ:\n"
              "    return helper(x)\n")

    def test_program_has_a_helper_of_the_same_name(self, tmp_path):
        ns = run_modules(tmp_path,
                         b=self.HELPER,
                         main=("def helper(x: ℝ): ℝ:\n"
                               "    return x * 2.0\n"
                               "from b import f\n"
                               "y: ℝ = f(1.0)\n"
                               "z: ℝ = helper(1.0)\n"))
        assert ns["y"] == 101.0
        assert ns["z"] == 2.0

    def test_two_modules_have_the_same_helper(self, tmp_path):
        """Also when a later import asks for one of them by name."""
        ns = run_modules(tmp_path,
                         b=self.HELPER,
                         c=("def helper(x: ℝ): ℝ:\n"
                            "    return 0.0 - x\n"
                            "def g(x: ℝ): ℝ:\n"
                            "    return helper(x)\n"),
                         main=("from b import f\n"
                               "from c import g, helper\n"
                               "y: ℝ[3] = [f(1.0), g(1.0), helper(2.0)]\n"))
        assert ns["y"].tolist() == [101.0, -1.0, -2.0]

    def test_same_file_name_in_two_directories(self, tmp_path):
        for name, value in (("one", "1.0"), ("two", "2.0")):
            (tmp_path / name).mkdir()
            (tmp_path / name / "lib.phyk").write_text(
                f"k: ℝ = {value}\ndef {name}(): ℝ:\n    return k\n",
                encoding="utf-8")
        ns = run_modules(tmp_path,
                         main=("from one.lib import one\n"
                               "from two.lib import two\n"
                               "y: ℝ[2] = [one(), two()]\n"))
        assert ns["y"].tolist() == [1.0, 2.0]

    def test_classes_with_the_same_name(self, tmp_path):
        body = "    x: ℝ\n    def get(): ℝ:\n        return {} * this.x\n"
        ns = run_modules(
            tmp_path,
            b=("class P:\n" + body.format("10.0") + "def make(x: ℝ): P:\n"
               "    p: P = P(x)\n"
               "    return p\n"
               "def read(p: P): ℝ:\n"
               "    return p.get()\n"),
            main=("from b import make, read\n"
                  "class P:\n" + body.format("2.0") + "p: P = P(1.0)\n"
                  "y: ℝ[2] = [p.get(), read(make(1.0))]\n"))
        assert ns["y"].tolist() == [2.0, 10.0]

    def test_renaming_leaves_locals_alone(self, tmp_path):
        """A parameter or a field can have the name of a renamed helper."""
        ns = run_modules(tmp_path,
                         b=("def w(x: ℝ): ℝ:\n"
                            "    return 100.0 * x\n"
                            "def g(w: ℝ): ℝ:\n"
                            "    return w + 1.0\n"
                            "class C(w: ℝ):\n"
                            "    def get(x: ℝ): ℝ:\n"
                            "        return this.w * x\n"
                            "def f(x: ℝ): ℝ:\n"
                            "    c: C = C(2.0)\n"
                            "    return w(x) + g(x) + c.get(x)\n"),
                         main=("from b import f\n"
                               "w: ℝ = 5.0\n"
                               "y: ℝ = f(1.0) + w\n"))
        assert ns["y"] == 109.0

    def test_program_variable_does_not_change_a_constant(self, tmp_path):
        """A variable of the program that is not imported is another one."""
        ns = run_modules(tmp_path,
                         b="k: ℝ = 2.0\ndef f(x: ℝ): ℝ:\n    return k * x\n",
                         main="from b import f\nk: ℝ = 50.0\ny: ℝ = f(1.0)\n")
        assert ns["y"] == 2.0

    @pytest.mark.parametrize("names", ["w, pred", "pred, w"])
    def test_imported_variable_is_shared(self, tmp_path, names):
        """The module's functions see what the program assigns to it."""
        par = ("w: ℝ = 1.0\n"
               "half: ℝ = w / 2.0\n"
               "def pred(x: ℝ): ℝ:\n"
               "    return w * x\n")
        ns = run_modules(tmp_path,
                         par=par,
                         main=(f"from par import {names}, half\n"
                               "for step: ℕ(100):\n"
                               "    w = w - 0.1 * (pred(1.0) - 3.0)\n"
                               "y: ℝ = pred(1.0)\n"
                               "w = 5.0\n"
                               "z: ℝ = pred(1.0)\n"))
        assert ns["y"] == pytest.approx(3.0, abs=1e-3)
        assert ns["z"] == 5.0
        assert ns["half"] == 0.5

    def test_imported_array_is_shared(self, tmp_path):
        ns = run_modules(tmp_path,
                         b=("v: ℝ[2] = [1.0, 2.0]\n"
                            "def total(): ℝ:\n"
                            "    return v[0] + v[1]\n"),
                         main=("from b import v, total\n"
                               "v[0] = 5.0\n"
                               "y: ℝ = total()\n"
                               "v = [10.0, 20.0]\n"
                               "z: ℝ = total()\n"))
        assert ns["y"] == 7.0
        assert ns["z"] == 30.0

    def test_module_cannot_change_an_imported_variable(self, tmp_path):
        with pytest.raises(ImportError,
                           match=r"'k' is imported from 'c' .* and changed "
                           r"in .*b.phyk"):
            run_modules(tmp_path,
                        c="k: ℝ = 1.0\n",
                        b=("from c import k\n"
                           "k = 2.0\n"
                           "def f(): ℝ:\n"
                           "    return k\n"),
                        main="from b import f\n")

    def test_variable_replaces_an_imported_function(self, tmp_path):
        """Other functions still call the function."""
        b = ("def count(x: ℝ): ℝ:\n"
             "    if x < 0.5:\n"
             "        return 0.0\n"
             "    else:\n"
             "        return 1.0 + count(x - 1.0)\n"
             "def twice(x: ℝ): ℝ:\n"
             "    return 2.0 * count(x)\n")
        ns = run_modules(tmp_path,
                         b=b,
                         main=("from b import count, twice\n"
                               "count = count(3.0)\n"
                               "y: ℝ = twice(4.0) + count\n"))
        assert ns["count"] == 3.0
        assert ns["y"] == 11.0

    def test_module_replaces_an_imported_function(self, tmp_path):
        """``f = f(3)`` in a module: a variable, and the function it calls."""
        ns = run_modules(tmp_path,
                         c="def f(x: ℝ): ℝ:\n    return 2.0 * x\n",
                         b=("from c import f\n"
                            "f = f(3.0)\n"
                            "def g(x: ℝ): ℝ:\n"
                            "    return f + x\n"),
                         main=("from b import g\n"
                               "from c import f\n"
                               "y: ℝ = g(1.0) + f(10.0)\n"))
        assert ns["y"] == 27.0

    def test_variable_replaces_a_std_function(self, tmp_path):
        ns = run_modules(tmp_path,
                         main=("from std.linear_solvers import arange\n"
                               "arange = arange(3)\n"))
        assert ns["arange"].tolist() == [0.0, 1.0, 2.0]

    def test_symbolic_size_renamed_with_its_constant(self, tmp_path):
        ns = run_modules(tmp_path,
                         b=("n: ℕ = 3\n"
                            "def ones(): ℝ[n]:\n"
                            "    A: ℝ[n] = zeros(n)\n"
                            "    return A + 1.0\n"),
                         main=("from b import ones\n"
                               "n: ℕ = 5\n"
                               "y: ℝ[3] = ones()\n"))
        assert ns["y"].tolist() == [1.0, 1.0, 1.0]

    def test_private_function_does_not_replace_a_builtin(self, tmp_path):
        ns = run_modules(tmp_path,
                         b=("def tanh(x: ℝ): ℝ:\n"
                            "    return 7.0\n"
                            "def f(x: ℝ): ℝ:\n"
                            "    return tanh(x)\n"),
                         main=("from b import f\n"
                               "y: ℝ[2] = [f(0.0), tanh(0.0)]\n"))
        assert ns["y"].tolist() == [7.0, 0.0]

    def test_import_and_definition_of_one_name(self, tmp_path):
        with pytest.raises(ImportError,
                           match=r"'f' is imported from 'b' \(.*b.phyk\) and "
                           r"also defined in .*main.phyk"):
            run_modules(tmp_path,
                        b=self.HELPER,
                        main=("from b import f\n"
                              "def f(x: ℝ): ℝ:\n"
                              "    return x\n"))

    def test_two_imports_of_one_name(self, tmp_path):
        with pytest.raises(ImportError,
                           match=r"'f' is imported from both 'b' \(.*b.phyk\) "
                           r"and 'c' \(.*c.phyk\)"):
            run_modules(tmp_path,
                        b=self.HELPER,
                        c="def f(x: ℝ): ℝ:\n    return x\n",
                        main="from b import f\nfrom c import f\n")

    def test_power_written_as_superscript(self, tmp_path):
        """``r²`` in a module is the square of the ``r`` of that module."""
        ns = run_modules(tmp_path,
                         c="r: ℝ = 3.0\n",
                         b=("from c import r\n"
                            "s: ℝ = 2.0\n"
                            "a: ℝ = r² + s²\n"
                            "def g(q: ℝ): ℝ:\n"
                            "    return q² + a\n"),
                         main=("from b import g\n"
                               "s: ℝ = 5.0\n"
                               "y: ℝ = g(1.0) + s²\n"))
        assert ns["y"] == 39.0
