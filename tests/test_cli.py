"""Check the ``physika`` command line."""

import subprocess
import sys
from pathlib import Path

import pytest


@pytest.fixture
def program(tmp_path: Path) -> Path:
    path = tmp_path / "demo.phyk"
    path.write_text("x : ℝ = 6.0 * 7.0\nx\n", encoding="utf-8")
    return path


def _physika(*args) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "physika.execute", *map(str, args)],
        capture_output=True,
        text=True)


@pytest.mark.parametrize("flag, printed", [
    ("--print-code", "=== End Pytorch code ==="),
    ("--print-ast", "'decl'"),
])
def test_print_flags_run_unless_told_not_to(program, flag, printed):
    # Flags may come before or after the file.
    for args in [(program, flag), (flag, program)]:
        result = _physika(*args)
        assert result.returncode == 0
        assert printed in result.stdout
        assert "42.0 ∈ ℝ" in result.stdout

    result = _physika(program, flag, "--no-run")
    assert result.returncode == 0
    assert printed in result.stdout
    assert "42.0 ∈ ℝ" not in result.stdout


def test_no_run_still_type_checks(tmp_path):
    path = tmp_path / "bad.phyk"
    path.write_text(
        "x : ℝ[2] = [1.0, 2.0]\ny : ℝ[3] = [1.0, 2.0, 3.0]\nx + y\n",
        encoding="utf-8")
    result = _physika(path, "--no-run")
    assert "type error(s) found" in result.stdout
    assert "Traceback" not in result.stderr


def test_bad_arguments_are_usage_errors(program, tmp_path):
    binary = tmp_path / "binary.phyk"
    binary.write_bytes(b"x = \xff\n")
    cases = [
        ((program, "--print-cod"), "unrecognized arguments: --print-cod"),
        ((program, "-v"), "unrecognized arguments: -v"),
        ((binary, ), "not UTF-8 text"),
        ((), "required: file"),
        ((tmp_path / "absent.phyk", ), "No such file"),
        ((tmp_path, ), "Is a directory"),
    ]
    for args, message in cases:
        result = _physika(*args)
        assert result.returncode == 2
        assert message in result.stderr
        assert "Traceback" not in result.stderr
        assert result.stdout == ""


def test_unverified_definitions_are_counted_and_listed(tmp_path):
    path = tmp_path / "deferred.phyk"
    path.write_text("def f(x: ℝ): ℝ:\n    return real(x)\nf(2.0)\n",
                    encoding="utf-8")
    summary = "(CIC: 1 definition(s) or statement(s) not verified"
    note = "In function 'f': call to 'real'"
    quiet = _physika(path).stdout
    assert summary in quiet and "--verbose" in quiet
    assert note not in quiet and "MVar" not in quiet
    verbose = _physika(path, "--verbose").stdout
    assert summary in verbose and note in verbose


def test_error_missed_by_both_checkers_keeps_a_notice(tmp_path):
    """The fallback checker does not know the result type of ``roll``."""
    path = tmp_path / "missed.phyk"
    path.write_text("def g(x: ℝ[4]): ℝ[5]:\n    return roll(x, 1)\n",
                    encoding="utf-8")
    assert "not verified" in _physika(path).stdout


def test_verified_program_prints_no_notice(program):
    assert "CIC" not in _physika(program).stdout
