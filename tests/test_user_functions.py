"""A function of the program is used instead of the builtin of that name."""

import pytest

import physika.runtime
from physika.core.inductive import mk_builtin_env
from physika.execute import main
from physika.parser import symbol_table
from physika.utils.type_checker_utils import CODEGEN_FUNCTIONS
from physika.utils.user_functions import BUILTIN_NAMES
from tests.conftest import type_errors


@pytest.fixture
def run(tmp_path, monkeypatch, capsys):
    """Run files as the ``physika`` command does, return the printed values."""

    def run_files(program, **modules):
        for name, source in {"main": program, **modules}.items():
            (tmp_path / f"{name}.phyk").write_text(source, encoding="utf-8")
        monkeypatch.setattr("sys.argv",
                            ["physika", str(tmp_path / "main.phyk")])
        symbol_table.clear()
        main()
        lines = capsys.readouterr().out.splitlines()
        return [line.split(" ∈ ")[0] for line in lines if " ∈ " in line]

    return run_files


used_everywhere = """
def before(x: ℝ): ℝ:
    y: ℝ = {f}(x)
    return y + {f}(x)

class C(w: ℝ):
    def λ(x: ℝ) → ℝ:
        return this.w * {f}(x)
    def method(x: ℝ) → ℝ:
        s: ℝ = 0.0
        for i: ℕ(2):
            s += {f}(x)
        return s

def {f}(x: ℝ): ℝ:
    return x + 100.0

def after(x: ℝ): ℝ:
    if x > 0.0:
        return {f}(x)
    else:
        return 0.0

{f}(1.0)
before(1.0)
after(1.0)
c: C = C(2.0)
c(1.0)
c.method(1.0)
{f}({f}(1.0))
"""


@pytest.mark.parametrize(
    "name",
    sorted(BUILTIN_NAMES | {"reshape", "concat", "max", "detach", "mean"}))
def test_every_name(run, name):
    """Before and after the definition, in functions and in methods."""
    assert run(used_everywhere.format(f=name)) == [
        "101.0", "202.0", "101.0", "202.0", "202.0", "201.0"
    ]


def test_names_are_complete():
    """Names the CIC environment and the code generator know are listed."""
    constants = {n for n in mk_builtin_env().constants if "." not in n}
    assert constants | CODEGEN_FUNCTIONS <= BUILTIN_NAMES


def test_other_signature(run):
    """The number and the types of the arguments are those of the program."""
    assert run("""
def fft(a: ℝ, b: ℝ): ℝ:
    return a - b
def exp(v: ℝ[n]): ℝ:
    return v[0]
def sum(v: ℝ[n], k: ℝ): ℝ[n]:
    return v * k
def zeros(n: ℕ): ℕ:
    return n + 1
fft(3.0, 1.0)
exp([5.0, 6.0])
sum([1.0, 2.0], 3.0)
zeros(2)
""") == ["2.0", "5.0", "[3.0, 6.0]", "3"]


def test_type_errors():
    """Calls are checked against the definition, by its own name."""
    define = "def exp(x: ℝ): ℝ:\n    return x\n"
    assert type_errors(define + "exp(1.0)\n") == []
    errors = type_errors(define + "exp(1.0, 2.0)\n")
    assert len(errors) == 1
    assert "Function 'exp' expects 1 args, got 2" in errors[0]


def test_symbols_keep_their_meaning(run):
    """``|x|``, ``∑``, ``∇`` and implicit lengths do not call the program."""
    assert run("""
def abs(x: ℝ): ℝ:
    return |x| + 7.0
def sum(v: ℝ[n]): ℝ:
    return ∑(v) + 0.5
def grad(x: ℝ): ℝ:
    return 0.0
def slope(x: ℝ): ℝ:
    return ∇(x ** 2, x)
def len(v: ℝ[n]): ℝ:
    return 42.0
def doubled(v: ℝ[n]): ℝ[n]:
    return for i → v[i] * 2.0
class C(w: ℝ):
    def abs(x: ℝ) → ℝ:
        return |x| + this.w
v: ℝ[2] = [1.0, 2.0]
abs(-1.0)
sum(v)
len(v)
doubled(v)
for i → v[i] * 3.0
x: ℝ = 3.0
slope(x)
∇(x ** 2, x)
c: C = C(1.0)
c.abs(-2.0)
""") == [
        "8.0", "3.5", "42.0", "[2.0, 4.0]", "[3.0, 6.0]", "6.0", "6.0", "3.0"
    ]


def test_variables(run):
    """A number of that name does not hide a call, a callable does."""
    assert run("""
def mean(v: ℝ[n]): ℝ:
    return v[0]
def exp(x: ℝ): ℝ:
    return x + 100.0
def centred(v: ℝ[n]): ℝ:
    mean = mean(v)
    return mean * 2.0
def apply(g: ℝ → ℝ, x: ℝ): ℝ:
    return g(x)
def shadow(exp: ℝ): ℝ:
    return exp + 1.0
centred([3.0, 5.0])
apply(exp, 1.0)
shadow(1.0)
mean = mean([3.0, 5.0])
mean + 1.0
mean([4.0, 5.0])
""") == ["6.0", "101.0", "2.0", "4.0", "4.0"]


def test_gradient(run):
    """The gradient is that of the program's function."""
    assert run("""
def exp(x: ℝ): ℝ:
    return x ** 2 + 1.0
x: ℝ = 3.0
∇(exp(x), x)
""") == ["6.0"]


def test_runtime_is_not_affected(run):
    """``train`` calls ``max``, which must be the one of Python."""
    assert run("""
class Net(w: ℝ):
    def λ(x: ℝ) → ℝ:
        return this.w * x
    def loss(y: ℝ, t: ℝ) → ℝ:
        return (y - t) ** 2.0
def max(v: ℝ[n]): ℝ:
    return v[0]
X: ℝ[2] = [1.0, 2.0]
y: ℝ[2] = [2.0, 4.0]
net: Net = Net(2.0)
trained: Net = train(net, X, y, 1, 0.1)
max([8.0, 9.0])
""")[-1] == "8.0"
    assert "max" not in vars(physika.runtime)


module = """
def exp(x: ℝ): ℝ:
    return x + 1000.0
def shifted(x: ℝ): ℝ:
    return exp(x) + 1.0
"""


@pytest.mark.parametrize(
    "program, expected",
    [
        ("from m import exp\nexp(1.0)\n", ["1001.0"]),
        ("from m import exp, shifted\nexp(1.0)\nshifted(1.0)\n",
         ["1001.0", "1002.0"]),
        # `exp` was not asked for: the program still has the builtin
        ("from m import shifted\nexp(0.0)\nshifted(1.0)\n", ["1.0", "1002.0"]),
        ("def exp(x: ℝ): ℝ:\n    return x + 5.0\n"
         "from m import shifted\nexp(0.0)\nshifted(1.0)\n", ["5.0", "1002.0"]),
    ])
def test_import(run, program, expected):
    """The importing program and the module each use their own ``exp``."""
    assert run(program, m=module) == expected
