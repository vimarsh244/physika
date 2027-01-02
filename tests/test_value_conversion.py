"""Values convert by declared type in class parameters and fields."""

import pytest
import torch

from tests.conftest import run_phyk


@pytest.fixture(params=[torch.float32, torch.float64], ids=["f32", "f64"])
def dtype(request):
    """Run a test with each default precision."""
    previous = torch.get_default_dtype()
    torch.set_default_dtype(request.param)
    yield request.param
    torch.set_default_dtype(previous)


COMPLEX = {torch.float32: torch.complex64, torch.float64: torch.complex128}

complex_src = """
class Rot(w: ℂ):
    def mag(z: ℂ) → ℝ:
        return abs(z)
    def scale(z: ℂ[2]) → ℂ[2]:
        return z * 2.0
class Pure(w: ℂ):
    def get() → ℂ:
        return this.w * 1.0
class Model(w: ℂ[2]):
    def λ(x: ℝ) → ℂ:
        return this.w[0] * x
r = Rot(1.0)
m = r.mag(3.0 + 4j)
s = r.scale([1 + 2j, 3 + 1j])
p = Pure(1 + 2j)
z = p.get()
model = Model([1 + 1j, 2 + 2j])
c = model(2.0)
"""


class TestComplexParameters:
    """ℂ and ℂ[...] parameters keep their imaginary part."""

    def test_scalar_and_array_method_params(self, dtype):
        ns = run_phyk(complex_src)
        assert ns["m"].item() == 5.0
        assert ns["s"].tolist() == [2 + 4j, 6 + 2j]
        assert ns["s"].dtype == COMPLEX[dtype]

    def test_constructor_params(self, dtype):
        ns = run_phyk(complex_src)
        assert ns["p"].w.dtype == COMPLEX[dtype]
        assert ns["z"].dtype == COMPLEX[dtype]
        assert ns["z"].item() == 1 + 2j
        assert ns["model"].w.dtype == COMPLEX[dtype]
        assert ns["c"].dtype == COMPLEX[dtype]

    def test_symbolic_complex_params(self, dtype):
        src = """
class Wave(w: ℂ[n]):
    def λ(x: ℝ) → ℂ[n]:
        return this.w * x
    def identity(z: ℂ[n]) → ℂ[n]:
        return z * 1.0
class Plane(w: ℂ[m, k]):
    def identity(z: ℂ[m, k]) → ℂ[m, k]:
        return z * 1.0
wave = Wave([1.0 + 0j, 2.0 + 0j])
scaled = wave(2.0)
w = wave.identity([3.0 + 0j, 4.0 + 0j])
plane = Plane([[1.0 + 0j, 2.0 + 0j], [3.0 + 0j, 4.0 + 0j]])
p = plane.identity([[5.0 + 0j, 6.0 + 0j], [7.0 + 0j, 8.0 + 0j]])
"""
        ns = run_phyk(src)
        assert ns["wave"].w.dtype == COMPLEX[dtype]
        assert ns["wave"].w.tolist() == [1 + 0j, 2 + 0j]
        assert ns["scaled"].dtype == COMPLEX[dtype]
        assert ns["scaled"].tolist() == [2 + 0j, 4 + 0j]
        assert ns["w"].dtype == COMPLEX[dtype]
        assert ns["w"].tolist() == [3 + 0j, 4 + 0j]
        assert ns["plane"].w.dtype == COMPLEX[dtype]
        assert ns["p"].dtype == COMPLEX[dtype]
        assert ns["p"].tolist() == [[5 + 0j, 6 + 0j], [7 + 0j, 8 + 0j]]

    def test_real_array_input_keeps_real_dtype(self, dtype):
        src = """
class Wave(w: ℂ[2]):
    def identity(z: ℂ[2]) → ℂ[2]:
        return z * 1.0
wave = Wave([1.0, 2.0])
w = wave.identity([3.0, 4.0])
"""
        ns = run_phyk(src)
        assert ns["wave"].w.dtype == dtype
        assert ns["wave"].w.tolist() == [1.0, 2.0]
        assert ns["w"].dtype == dtype
        assert ns["w"].tolist() == [3.0, 4.0]


oscillator = """
class Osc(k: ℝ):
    h: ℝ[2]
    M: ℝ[2, 3]
    t: ℝ
    c: ℂ
    def λ(x: ℝ[2]) → ℝ[2]:
        this.h = [this.k, 2.0]
        this.c = 3.0 + 4j
        return x * this.k + this.h
    def reset() → ℝ:
        this.t = 0.0
        this.t = this.t + 1.0
        return this.t
    def count(n: ℕ) → ℝ:
        for j : ℕ(n):
            this.t = 1
        return this.t
o = Osc(2.0)
"""


class TestBufferFields:
    """Fixed-size declared fields are buffers converted on assignment."""

    def test_initial_values(self, dtype):
        osc = run_phyk(oscillator)["o"]
        buffers = dict(osc.named_buffers())
        assert {
            n: tuple(b.shape)
            for n, b in buffers.items()
        } == {
            "h": (2, ),
            "M": (2, 3),
            "t": (),
            "c": (),
        }
        assert buffers["h"].dtype == dtype
        assert buffers["c"].dtype == COMPLEX[dtype]

    def test_assign_scalars_and_expressions(self, dtype):
        ns = run_phyk(oscillator + "a = o.reset()\nb = o.count(2)\n"
                      "y = o([1.0, 2.0])\nc = o.c\n")
        assert ns["a"].item() == ns["b"].item() == 1.0
        assert ns["y"].tolist() == [4.0, 6.0]
        assert ns["c"].item() == 3 + 4j
        assert ns["c"].dtype == COMPLEX[dtype]
        assert ns["o"].h.tolist() == [2.0, 2.0]

    def test_assign_from_outside(self):
        src = (oscillator + "for j : ℕ(2):\n"
               "    o.t = 7.0\n"
               "    o.h = [1, 2]\n"
               "t = o.t\nh = o.h\n")
        ns = run_phyk(src)
        assert ns["t"].item() == 7.0
        assert ns["h"].tolist() == [1.0, 2.0]

    def test_computed_field_expressions(self):
        src = """
class Box(k: ℝ):
    x: ℝ
    def set(v: ℝ) → ℝ:
        this.x = v + 1.0
        return this.x
    def copy_to(other: Box, v: ℝ):
        other.x = v + 1.0
box = Box(1.0)
a = box.set(2.0)
other = Box(1.0)
box.copy_to(other, 3.0)
b = other.x
v: ℝ = 4.0
for j : ℕ(1):
    other.x = v + 1.0
c = other.x
"""
        ns = run_phyk(src)
        assert ns["a"].item() == 3.0
        assert ns["b"].item() == 4.0
        assert ns["c"].item() == 5.0
        assert ns["other"].x.item() == 5.0


class TestFieldGradients:
    """∇(…, this.field) works for fields that are not parameters."""

    def test_buffer_field(self):
        ns = run_phyk("class A(k: ℝ):\n"
                      "    t: ℝ\n"
                      "    def d() → ℝ:\n"
                      "        this.t = 3.0\n"
                      "        E: ℝ = this.t * this.t\n"
                      "        return ∇(E, this.t)\n"
                      "a = A(1.0)\ng = a.d()\n")
        assert ns["g"].item() == 6.0
        assert ns["a"].t.requires_grad

    def test_constructor_field(self):
        ns = run_phyk("class DotProduct:\n"
                      "    p: ℝ[3]\n"
                      "    def dot(q: ℝ[3]): ℝ:\n"
                      "        return ∑(for i:ℕ(3) → this.p[i] * q[i])\n"
                      "    def grad_p(q: ℝ[3]): ℝ[3]:\n"
                      "        return ∇(this.dot(q), this.p)\n"
                      "p: ℝ[3] = [1.0, 2.0, 3.0]\n"
                      "q: ℝ[3] = [4.0, 5.0, 6.0]\n"
                      "obj: DotProduct = DotProduct(p)\n"
                      "g: ℝ[3] = obj.grad_p(q)\n")
        assert ns["g"].tolist() == [4.0, 5.0, 6.0]
        assert not ns["p"].requires_grad

    def test_unused_field_keeps_requires_grad_false(self):
        ns = run_phyk("class A:\n"
                      "    x: ℝ\n"
                      "    y: ℝ\n"
                      "    def d(): ℝ:\n"
                      "        return ∇(this.x * this.y, this.x)\n"
                      "a = A(2.0, 3.0)\ng = a.d()\n")
        assert ns["g"].item() == 3.0
        assert ns["a"].x.requires_grad and not ns["a"].y.requires_grad


def test_heterogeneous_learnable_grads():
    """Gradients of parameters with different shapes stay a list."""
    src = """
class Net(W: ℝ[2, 3], b: ℝ[3]):
    def λ(x: ℝ[2]) → ℝ:
        return sum(x @ this.W + this.b)
    def step(lr: ℝ, learnable_grads: ℝ[m]):
        for idx:
            this.learnable_params[idx] = (this.learnable_params[idx] -
                                          lr * learnable_grads[idx])
    def fit(x: ℝ[2], lr: ℝ) → ℝ:
        L: ℝ = this(x)
        learnable_grads: list = ∇(L, this.learnable_params)
        this.step(lr, learnable_grads)
        return this(x)
net = Net([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], [0.0, 0.0, 0.0])
y = net.fit([1.0, 2.0], 0.1)
"""
    assert run_phyk(src)["y"].item() == pytest.approx(1.2)


def test_heterogeneous_list_constructor_param():
    """A list of differently-shaped tensors stays a list."""
    src = """
class Holder(items: list):
    def first() → list:
        return this.items[0]
    def second() → list:
        return this.items[1]
x: ℝ[2] = [1.0, 2.0]
y: ℝ[1, 1] = [[3.0]]
items: list = [x, y]
holder = Holder(items)
a = holder.first()
b = holder.second()
"""
    ns = run_phyk(src)
    holder = ns["holder"]
    assert not isinstance(holder.items, torch.Tensor)
    assert len(holder.items) == 2
    assert holder.items[0].tolist() == [1.0, 2.0]
    assert holder.items[1].tolist() == [[3.0]]
    assert ns["a"].tolist() == [1.0, 2.0]
    assert ns["b"].tolist() == [[3.0]]
