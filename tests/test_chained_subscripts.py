"""Top-level bracket indexing and statement boundaries (PHY-13)."""

import pytest

from tests.conftest import capture_output, run_phyk, type_errors

MATRIX = "A = [[1.0,2.0],[3.0,4.0]]\n"


def test_chained_assignment(capsys: pytest.CaptureFixture[str]) -> None:
    ns = run_phyk(MATRIX + "x = A[0][1]\n")
    assert ns["x"].item() == 2.0
    assert capsys.readouterr().out == ""


def test_chained_expression() -> None:
    source = MATRIX + "A[0][1]\n"
    assert type_errors(source) == []
    assert capture_output(source) == capture_output(MATRIX + "A[0,1]\n")


def test_separate_array_statement() -> None:
    source = MATRIX + "A[0]\n[1]\n"
    assert capture_output(source) == (capture_output(MATRIX + "A[0]\n") +
                                      capture_output("[1]\n"))


def test_chained_call_before_power() -> None:
    source = ("def f(): ℝ[2,2]:\n"
              "    return [[1.0,2.0],[3.0,4.0]]\n"
              "x = f()[0][1]**2\n")
    assert run_phyk(source)["x"].item() == 4.0
