"""Programs that must not pass the type check, checked as the command does."""
import pytest

from physika.core.elab.elab import Elab
from physika.core.inductive import mk_builtin_env
from physika.type_checker import TypeChecker
from tests.test_codegen import parse_source_to_ast


def errors(source):
    """Type errors, with the definitions that CIC verified skipped."""
    ast = parse_source_to_ast(source)
    result = Elab(mk_builtin_env()).elaborate(ast)
    return TypeChecker(ast,
                       skip_functions=set(result["resolved_bodies"]),
                       skip_methods=set(result["resolved_methods"])).run()


@pytest.mark.parametrize("source, message", [
    ("def f(z: ℂ): ℝ:\n    return z\n", "declared ℝ, got ℂ"),
    ("def f(z: ℂ): ℂ:\n    return abs(z)\n", "declared ℂ, got ℝ"),
    ("def f(A: ℝ[2,3], B: ℝ[4,5]): ℝ[2,5]:\n"
     "    C: ℝ[2,5] = A @ B\n    return C\n", "inner dimension mismatch"),
    ("def f(A: ℝ[2,3], x: ℝ[4]): ℝ[2]:\n    return A @ x\n",
     "inner dimension mismatch"),
    ("def f(x: ℝ[3], y: ℝ[4]): ℝ:\n    return x @ y\n", "mismatch"),
])
def test_rejected(source, message):
    """Each program would fail or give a wrong type when it runs."""
    found = errors(source)
    assert len(found) == 1 and message in found[0]


@pytest.mark.parametrize("source", [
    "def f(z: ℂ): ℂ:\n    return z * z\n",
    "def f(A: ℝ[m,k], B: ℝ[k,n]): ℝ[m,n]:\n    return A @ B\n",
    "def f(A: ℝ[n,n], x: ℝ[n]): ℝ:\n    return x @ (A @ x)\n",
    "def f(x: ℝ[n], y: ℝ[n]): ℝ[n]:\n    return x + y\n",
])
def test_accepted(source):
    """Correct programs still pass."""
    assert errors(source) == []
