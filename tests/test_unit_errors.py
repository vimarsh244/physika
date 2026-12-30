import subprocess
import sys

import pytest

from physika.core.inductive import mk_builtin_env
from physika.units import dim_analysis
from tests.test_codegen import parse_source_to_ast

ENERGY = """
def energy(m : ℝ ← [kg], v : ℝ ← [m, s**-1]): ℝ ← [kg, m**2, s**-2]:
    return 0.5 * m * v**2
mass : ℝ ← [kg] = 2.0
speed : ℝ ← [m, s**-1] = 3.0
"""


def errors(source):
    """Dimensional analysis errors of a program."""
    return dim_analysis(parse_source_to_ast(source), mk_builtin_env(), {})


@pytest.mark.parametrize("call", [
    "energy(mass, speed)",
    "energy(2.0, 3.0)",
    "energy(2.0 * mass, -speed)",
    "energy(mass, unknown)",
])
def test_accepted_arguments(call):
    """Right units, plain numbers and unknown units are accepted."""
    assert errors(f"{ENERGY}E : ℝ ← [kg, m**2, s**-2] = {call}\n") == []


@pytest.mark.parametrize("statement", [
    "energy(speed, mass)\n",
    "E = energy(speed, mass)\n",
    "for k : ℕ(2):\n    energy(speed, mass)\n",
])
def test_swapped_arguments(statement):
    """Each argument is compared with the declared parameter."""
    found = errors(ENERGY + statement)
    assert len(found) == 2
    assert "argument 'm' of 'energy' is declared [kg]" in found[0]
    assert "has unit [m·s⁻¹]" in found[0]


def test_call_in_function():
    """Calls in function bodies are checked with the units of the locals."""
    found = errors(ENERGY + "def g(x : ℝ ← [m], t : ℝ ← [s]): ℝ:\n"
                   "    v = x / t\n"
                   "    good = energy(1.0, v)\n"
                   "    return energy(1.0, x * t)\n")
    assert found == [
        "In function 'g': argument 'v' of 'energy' is declared [m·s⁻¹] "
        "but the value has unit [m·s]"
    ]


@pytest.mark.parametrize(
    "statement",
    ["q = mass + speed", "q : ℝ = mass + speed", "mass + speed", "exp(mass)"])
def test_statement_without_unit(statement):
    """A mismatch is an error even if no unit is declared for the result."""
    found = errors(f"{ENERGY}{statement}\n")
    assert len(found) == 1
    assert "mismatch in addition" in found[0] or "exp()" in found[0]


def test_fractional_power():
    """Fractional powers keep the unit, or leave it unknown."""
    head = "A : ℝ ← [m**2] = 4.0\n"
    assert errors(head + "s = A**0.5\nr : ℝ ← [m] = s\nt = s + r\n") == []
    assert errors(head + "s = A**0.5\nT : ℝ ← [s] = 1.0\nt = s + T\n") != []
    assert errors(head + "s = A**0.25\nT : ℝ ← [s] = 1.0\nt = s + T\n") == []


def test_program_does_not_run(tmp_path):
    """The command fails, as it does for a type error."""
    path = tmp_path / "units.phyk"
    path.write_text(ENERGY + "bad : ℝ ← [s] = mass\nbad\n", encoding="utf-8")
    result = subprocess.run(
        [sys.executable, "-m", "physika.execute",
         str(path)],
        capture_output=True,
        text=True)
    assert result.returncode == 1
    assert "unit mismatch for 'bad'" in result.stdout
    assert "∈" not in result.stdout
