import subprocess
import sys

import pytest

from tests.conftest import run_phyk


@pytest.mark.parametrize("source, line, column, message", [
    ("x = 1\ny = 2 * / 2\n", 2, 9, "Syntax error at '/'"),
    ("def f(x: ℝ): ℝ:\n    y = x +\n    return y\n", 2, 12,
     "Syntax error at the end of the line"),
    ("x = 1\n    y = 2\n", 2, 5, "Syntax error: unexpected indentation"),
    ("def f(x: ℝ): ℝ:\n    for k : ℕ(3):\nf(1.0)\n", 3, 1, "Syntax error"),
    ("x = 2 $ 3\n", 1, 7, "Illegal character '$'"),
    ("# ok\n\nψ = 1.0\nψ = ψ * / ψ\n", 4, 9, "Syntax error at '/'"),
])
def test_position(source, line, column, message):
    """The error points at the token, counted in characters."""
    with pytest.raises(SyntaxError) as info:
        run_phyk(source)
    error = info.value
    assert (error.lineno, error.offset) == (line, column)
    assert error.msg.startswith(message)
    assert error.text == source.splitlines()[line - 1]


@pytest.mark.parametrize("source, hint", [
    ("x = (1 +\ny : ℝ = 2\n", "the '(' on line 1 is not closed"),
    ("x = 2^3\n", "`x**2`"),
    ("def f(x):\n    return x\n", "type of each parameter"),
    ("def f(x: ℝ, y): ℝ:\n    return x\n", "type of each parameter"),
    ("def f(x: ℝ):\n    return x\n", "declare the return type"),
    ("x = [1.0, 2.0]\ny = torch.sum(x, dim=0)\n", "arguments are positional"),
    ("x = [k for k in y]\n", "build an array with"),
    ("while x < 1:\n    x = 2\n", "no while loop"),
])
def test_hint(source, hint):
    """Common mistakes are answered with the Physika form."""
    with pytest.raises(SyntaxError, match="Syntax error|Illegal") as info:
        run_phyk(source)
    assert hint in info.value.msg


def _run(path):
    return subprocess.run([sys.executable, "-m", "physika.execute",
                           str(path)],
                          capture_output=True,
                          text=True)


def test_command_line(tmp_path):
    """The command reports the error on stderr, without a traceback."""
    path = tmp_path / "bad.phyk"
    path.write_text("x = 1\ny = 2 * / 2\n", encoding="utf-8")
    result = _run(path)
    assert result.returncode == 1
    assert result.stderr.endswith(
        f"{path}:2:9: SyntaxError: Syntax error at '/'\n"
        "    y = 2 * / 2\n"
        "            ^\n")
    assert "Traceback" not in result.stderr


def test_error_in_imported_module(tmp_path):
    """An error in a module names the file of the module."""
    (tmp_path / "helper.phyk").write_text(
        "def g(x: ℝ): ℝ:\n    return x * / x\n", encoding="utf-8")
    main = tmp_path / "main.phyk"
    main.write_text("from helper import g\ng(1.0)\n", encoding="utf-8")
    result = _run(main)
    assert result.returncode == 1
    assert "helper.phyk:2:16: SyntaxError" in result.stderr
