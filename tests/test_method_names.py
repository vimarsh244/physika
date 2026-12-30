"""A variable of a method hides the class field of the same name."""

import pytest
import torch

from physika.execute import main
from physika.features.classes import method_locals
from tests.conftest import run_phyk

plain_class = """
class A(x: ℝ, k: ℝ):
    def param(x: ℝ) → ℝ:
        return this.x + x
    def after(y: ℝ) → ℝ:
        return x + y
    def declared(y: ℝ) → ℝ:
        x: ℝ = y * 2.0
        x = x + 1.0
        return x + this.x
    def branches(y: ℝ) → ℝ:
        if y > 0.0:
            x: ℝ = 10.0
        else:
            x: ℝ = 20.0
        return x + this.x
    def unpacked(y: ℝ) → ℝ:
        x: ℝ, z: ℝ = y, 7.0
        return x + z + this.x
    def loops(y: ℝ) → ℝ:
        s: ℝ = 0.0
        for x : ℕ(3):
            for k : ℕ(2):
                s += x * k
        return s + this.x
    def loop_declared(v: ℝ[3]) → ℝ:
        s: ℝ = 0.0
        for j : ℕ(3):
            x: ℝ = v[j]
            s += x + this.x
        return s
    def for_expr(v: ℝ[3]) → ℝ[3]:
        r: ℝ[3] = for x : ℕ(3) → v[x] * 2.0 + x
        return r * x
    def implicit_for_expr(v: ℝ[2]) → ℝ[2]:
        r: ℝ[2] = for k → v[k] * 2.0
        return r * k
    def d_param(x: ℝ) → ℝ:
        return ∇(x * x * this.x, x)
    def d_field(y: ℝ) → ℝ:
        return ∇(x * x * y, x)
    def early(y: ℝ) → ℝ:
        z: ℝ = x
        x: ℝ = y
        return z + x
    def assign(y: ℝ):
        x = y
    def assign_param(x: ℝ) → ℝ:
        x = x + 1.0
        return x
a: A = A(3.0, 5.0)
"""


@pytest.mark.parametrize("call, expected", [
    ("a.param(5.0)", 8.0),
    ("a.after(5.0)", 8.0),
    ("a.declared(5.0)", 14.0),
    ("a.branches(1.0)", 13.0),
    ("a.branches(-1.0)", 23.0),
    ("a.unpacked(1.0)", 11.0),
    ("a.loops(0.0)", 6.0),
    ("a.loop_declared([1.0, 2.0, 3.0])", 15.0),
    ("a.for_expr([1.0, 2.0, 3.0])", [6.0, 15.0, 24.0]),
    ("a.implicit_for_expr([1.0, 2.0])", [10.0, 20.0]),
    ("a.d_param(2.0)", 12.0),
    ("a.d_field(2.0)", 12.0),
    ("a.assign_param(5.0)", 6.0),
])
def test_method_variables(call, expected):
    """The variable is used in the method, and the field keeps its value."""
    ns = run_phyk(f"{plain_class}r = {call}\n")
    assert torch.as_tensor(ns["r"]).tolist() == expected
    assert float(ns["a"].x) == 3.0
    assert float(ns["a"].k) == 5.0


def test_untyped_assignment_changes_the_field():
    """``x = y`` without a variable ``x`` is an update of the field."""
    ns = run_phyk(f"{plain_class}a.assign(9.0)\n")
    assert float(ns["a"].x) == 9.0


def test_read_before_declaration_is_an_error():
    """The field does not stand in for a variable without a value."""
    with pytest.raises(UnboundLocalError, match="'x'"):
        run_phyk(f"{plain_class}a.early(1.0)\n")


def test_module_with_forward_and_loss():
    """λ and loss of a class with learnable parameters."""
    ns = run_phyk("""
class Net(x: ℝ, w: ℝ):
    def λ(x: ℝ) → ℝ:
        return w * x
    def loss(y: ℝ) → ℝ:
        x: ℝ = 3.0
        return this(x) - y
net: Net = Net(1.0, 2.0)
out = net(5.0)
l = net.loss(1.0)
""")
    assert float(ns["out"]) == 10.0
    assert float(ns["l"]) == 5.0
    assert float(ns["net"].x) == 1.0
    ns["out"].backward()
    assert ns["net"].w.grad.item() == 5.0
    assert ns["net"].x.grad is None


def test_differentiate_by_field_named_like_forward_parameter():
    """Without a variable ``x`` in ``dx``, ∇ is by the field ``x``."""
    ns = run_phyk("""
class Net(x: ℝ, w: ℝ):
    def λ(x: ℝ) → ℝ:
        return w * x
    def dx(y: ℝ) → ℝ:
        return ∇(x * x * y, x)
net: Net = Net(3.0, 2.0)
d = net.dx(2.0)
""")
    assert float(ns["d"]) == 12.0


def test_symbolic_size(tmp_path, monkeypatch, capsys):
    """Fields with a symbolic size, whose size is read from the field."""
    program = tmp_path / "sizes.phyk"
    program.write_text("""
class D():
    x: ℝ[n]
    def f(x: ℝ) → ℝ[n]:
        r: ℝ[n] = for k : ℕ(n) → this.x[k] + x
        return r
    def total(y: ℝ) → ℝ:
        s: ℝ = y
        for x : ℕ(n):
            s += this.x[x]
        return s
    def scaled(y: ℝ) → ℝ[n]:
        r: ℝ[n] = for x : ℕ(n) → this.x[x] * x
        return r * y
def mk(v: ℝ[m]): D:
    d: D = D()
    d.x = v
    return d
d: D = mk([1.0, 2.0])
d.f(5.0)
d.total(0.0)
d.scaled(3.0)
""",
                       encoding="utf-8")
    monkeypatch.setattr("sys.argv", ["physika", str(program)])
    main()
    assert capsys.readouterr().out.splitlines()[-3:] == [
        "[6.0, 7.0] ∈ ℝ[2]", "3.0 ∈ ℝ", "[0.0, 6.0] ∈ ℝ[2]"
    ]


def test_method_locals():
    """Untyped statements declare nothing, for-expressions have a scope."""
    x = ("var", "x")
    statements = [("body_assign", "a", x), ("body_tuple_unpack", ["b"], x),
                  ("body_tuple_unpack", [("c", "ℝ")], x),
                  ("body_for_range", "d", x, x, [("loop_assign", "e", x),
                                                 ("loop_decl", "f", "ℝ", x)]),
                  ("sample", "g", x), ("typed_sample", "h", "ℝ", x),
                  ("body_decl", "k", "ℝ", ("for_expr", "l", x, x))]
    method = {"params": [("x", "ℝ")], "statements": statements}
    assert sorted(method_locals(method)) == ["c", "d", "f", "h", "k", "x"]
