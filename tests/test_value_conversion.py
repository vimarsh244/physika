"""Values are converted by their declared type: parameters and fields."""

import copy

import pytest
import torch

from physika.runtime import (compute_grad, phyk_array, phyk_list, phyk_real,
                             phyk_set_field)
from tests.conftest import capture_output, run_phyk
from tests.test_codegen import parse_source_to_ast
from tests.virtual_device import GPU, location, run_on_virtual_gpu


@pytest.fixture(params=[torch.float32, torch.float64], ids=["f32", "f64"])
def dtype(request):
    """Run a test with each default precision."""
    previous = torch.get_default_dtype()
    torch.set_default_dtype(request.param)
    yield request.param
    torch.set_default_dtype(previous)


COMPLEX = {torch.float32: torch.complex64, torch.float64: torch.complex128}

complex_params = """
class Rot(w: ℝ):
    def λ(x: ℝ) → ℝ:
        return this.w * x
    def mag(z: ℂ) → ℝ:
        return abs(z)
    def ident(z: ℂ) → ℂ:
        return z * 1.0
    def scale(z: ℂ[2]) → ℂ[2]:
        return z * 2.0
r = Rot(1.0)
"""


class TestComplexParameters:
    """ℂ parameters keep their imaginary part."""

    def test_method_scalar(self, dtype):
        ns = run_phyk(complex_params + "m = r.mag(3.0+4j)\n"
                      "z = r.ident(3.0+4j)\n"
                      "t = r.ident(torch.tensor(3.0+4j))\n"
                      "n = r.ident(2)\n")
        assert ns["m"].item() == 5.0
        for name in "zt":
            assert ns[name].item() == 3 + 4j
            assert ns[name].dtype == COMPLEX[dtype]
        # a real value given for ℂ is complex as well
        assert ns["n"].dtype == COMPLEX[dtype]

    def test_precision(self, dtype):
        value = 1.12345678912345 + 0.12345678912345j
        ns = run_phyk(complex_params + f"z = r.ident({value.real} + "
                      f"{value.imag}j)\n")
        exact = dtype == torch.float64
        assert (ns["z"].item() == value) is exact
        assert ns["z"].item() == pytest.approx(value)

    def test_method_array(self, dtype):
        ns = run_phyk(complex_params + "w: ℂ[2] = [1 + 2j, 3 + 1j]\n"
                      "a = r.scale(w)\n"
                      "b = r.scale([1 + 2j, 3 + 1j])\n")
        for name in "ab":
            assert ns[name].tolist() == [2 + 4j, 6 + 2j]
            assert ns[name].dtype == COMPLEX[dtype]

    @pytest.mark.parametrize(
        "forward",
        ["", "    def λ(x: ℝ) → ℂ:\n"
         "        return this.s * x\n"])
    def test_constructor(self, forward, dtype):
        ns = run_phyk("class A(s: ℂ):\n" + forward +
                      "    def get() → ℂ:\n        return this.s * 1.0\n"
                      "a = A(1 + 2j)\nz = a.get()\n"
                      "b = A(2)\ny = b.get()\n")
        assert ns["z"].item() == 1 + 2j
        assert ns["z"].dtype == ns["y"].dtype == COMPLEX[dtype]

    def test_function(self, dtype):
        # Functions pass arguments through unconverted
        ns = run_phyk("def f(z: ℂ): ℂ:\n    return z * exp(z)\n"
                      "z = f(2j)\n")
        assert ns["z"].dtype == COMPLEX[dtype]
        assert ns["z"].item() == pytest.approx(-1.8185949 - 0.8322937j)

    def test_grad_in_method(self):
        ns = run_phyk("class A(s: ℝ):\n"
                      "    def d(z: ℂ) → ℂ:\n"
                      "        L: ℝ = abs(z) * abs(z)\n"
                      "        return ∇(L, z)\n"
                      "a = A(1.0)\ng = a.d(3 + 4j)\n")
        assert ns["g"].item() == pytest.approx(6 + 8j)

    def test_complex_for_real_is_an_error(self):
        # Used to continue with 3.0
        with pytest.raises(TypeError, match="where ℝ is declared"):
            run_phyk("class A(s: ℝ):\n"
                     "    def f(x: ℝ) → ℝ:\n        return x * this.s\n"
                     "a = A(1.0)\na.f(3 + 4j)\n")

    def test_callable_gradient(self):
        z = torch.tensor([1 + 2j, 3 + 1j])
        grad = compute_grad(lambda x: (x.abs()**2).sum(), z)
        assert torch.allclose(grad.cpu(), 2 * z)


class TestComplexBuiltins:
    """PHY-14: scalar complex arguments of math functions."""

    def test_exp(self, dtype):
        ns = run_phyk("def f(): ℂ:\n    return exp(2j)\nz = f()\n")
        assert ns["z"].dtype == COMPLEX[dtype]
        assert ns["z"].item() == pytest.approx(-0.4161468 + 0.9092974j)

    def test_abs(self, dtype):
        ns = run_phyk("def f(z: ℂ): ℝ:\n    return abs(z)\n"
                      "a = f(3.0+4j)\nb = f(torch.tensor(3.0+4j))\n")
        assert ns["a"].item() == ns["b"].item() == 5.0
        assert ns["a"].dtype == dtype

    def test_real_argument_is_unchanged(self, dtype):
        ns = run_phyk("def f(x: ℝ): ℝ:\n    return sqrt(x)\ny = f(4)\n")
        assert ns["y"].item() == 2.0
        assert ns["y"].dtype == dtype


oscillator = """
class Osc(k: ℝ):
    h: ℝ[2]
    M: ℝ[2, 3]
    t: ℝ
    c: ℂ
    def λ(x: ℝ[2]) → ℝ[2]:
        this.h = [this.k, 2.0]
        this.t = this.k * 2.0
        this.c = 3.0 + 4j
        return x * this.k + this.h
    def energy(x: ℝ[2]) → ℝ:
        y: ℝ[2] = this(x)
        return this.t * sum(this.h)
    def dk(x: ℝ[2]) → ℝ:
        return ∇(this.energy(x), this.k)
    def reset() → ℝ:
        this.t = 0.0
        this.t = this.t + 1.0
        return this.t
    def count(n: ℕ) → ℝ:
        for j : ℕ(n):
            this.t = 1
        return this.t
"""


class TestBufferFields:
    """Fields of a class with a constructor are buffers."""

    def test_initial_values(self, dtype):
        osc = run_phyk(oscillator + "o = Osc(3.0)\n")["o"]
        buffers = dict(osc.named_buffers())
        assert {
            n: tuple(b.shape)
            for n, b in buffers.items()
        } == {
            "h": (2, ),
            "M": (2, 3),
            "t": (),
            "c": ()
        }
        assert buffers["h"].dtype == dtype
        assert buffers["c"].dtype == COMPLEX[dtype]

    def test_assign_numbers(self, dtype):
        ns = run_phyk(oscillator + "o = Osc(3.0)\na = o.reset()\n"
                      "b = o.count(2)\n")
        assert ns["a"].item() == ns["b"].item() == 1.0
        assert ns["b"].dtype == dtype

    def test_assign_tensors_keeps_gradient(self):
        # energy = 2k (k + 2)
        ns = run_phyk(oscillator + "o = Osc(3.0)\ng = o.dk([1.0, 1.0])\n"
                      "c = o.c\n")
        assert ns["g"].item() == 16.0
        assert ns["c"].item() == 3 + 4j

    def test_module_features(self):
        """The assigned fields are still buffers for torch."""
        ns = run_phyk(oscillator + "a = Osc(3.0)\nb = Osc(1.0)\n"
                      "a.reset()\n")
        a, b = ns["a"], ns["b"]
        with torch.no_grad():
            a(torch.ones(2))
        assert set(a.state_dict()) == {"k", "h", "M", "t", "c"}
        b.load_state_dict(a.state_dict())
        assert b.h.tolist() == [3.0, 2.0] and b.t.item() == 6.0
        assert a.to("meta").h.device.type == "meta"
        assert copy.deepcopy(b).t.item() == 6.0

    def test_assign_from_outside(self):
        src = (oscillator + "class P:\n"
               "    m: ℝ\n"
               "    def swap(q: P): ℝ:\n"
               "        q.m = 5.0\n"
               "        return q.m + this.m\n"
               "def g(p: P): ℝ:\n    p.m = 9.0\n    return p.m\n"
               "o = Osc(3.0)\n"
               "for j : ℕ(2):\n"
               "    o.t = 7.0\n"
               "    o.k = 4\n"
               "    o.h = [1, 2]\n"
               "a = P(1.0)\nb = P(1.0)\n"
               "s = a.swap(b)\nu = g(b)\n")
        ns = run_phyk(src)
        assert ns["o"].t.item() == 7.0
        assert ns["o"].h.tolist() == [1.0, 2.0]
        assert isinstance(ns["o"].k, torch.nn.Parameter)
        assert ns["o"].k.item() == 4.0
        assert ns["s"].item() == 6.0
        assert ns["u"].item() == 9.0

    def test_device(self, monkeypatch):
        """Fields, converted parameters and assigned values are placed."""
        source = (oscillator + complex_params + "o = Osc(3.0)\n"
                  "a = o.reset()\nb = o.dk([1.0, 1.0])\nm = r.mag(3.0+4j)\n"
                  "s = r.scale([1 + 2j, 3 + 1j])\n"
                  "for j : ℕ(2):\n    o.t = 7.0\n    o.h = [1, 2]\n")
        ns, mismatches = run_on_virtual_gpu(parse_source_to_ast(source),
                                            monkeypatch)
        assert mismatches == []
        tensors = [ns[name] for name in "abms"] + list(ns["o"].buffers())
        assert len(tensors) == 8
        assert {location(t) for t in tensors} == {GPU}

    def test_number_for_constructor_field(self):
        output = capture_output("class P:\n    m: ℝ\n"
                                "    def f(): ℝ:\n"
                                "        this.m = 2.0\n"
                                "        return this.m\n"
                                "p = P(1.0)\np.f()\n")
        assert output == "2.0 ∈ ℝ\n"

    def test_set_field_keeps_gradient(self):
        module = torch.nn.Module()
        module.register_buffer("t", torch.tensor(0.0))
        x = torch.tensor(2.0, requires_grad=True)
        phyk_set_field(module, "t", x * 3)
        module.t.backward()
        assert x.grad.item() == 3.0


class TestFieldGradients:
    """∇(…, this.field) for fields that are not ``nn.Parameter``."""

    def test_sum(self):
        ns = run_phyk("class DotProduct:\n"
                      "  p: ℝ[3]\n"
                      "  def dot(q: ℝ[3]): ℝ:\n"
                      "      return ∑(for i:ℕ(3) → this.p[i] * q[i])\n"
                      "  def grad_p(q: ℝ[3]): ℝ[3]:\n"
                      "      return ∇(this.dot(q), this.p)\n"
                      "p: ℝ[3] = [1.0, 2.0, 3.0]\n"
                      "q: ℝ[3] = [4.0, 5.0, 6.0]\n"
                      "obj: DotProduct = DotProduct(p)\n"
                      "g: ℝ[3] = obj.grad_p(q)\n")
        assert ns["g"].tolist() == [4, 5, 6]
        # the caller's array is not turned into a differentiation target
        assert not ns["p"].requires_grad

    def test_abs(self):
        ns = run_phyk("class A:\n"
                      "    x: ℝ\n"
                      "    def grad_x(): ℝ:\n"
                      "        return ∇(|this.x|, this.x)\n"
                      "obj: A = A(-4.0)\n"
                      "g: ℝ = obj.grad_x()\n")
        assert ns["g"].item() == -1

    def test_assigned_buffer(self):
        ns = run_phyk("class A(k: ℝ):\n"
                      "    t: ℝ\n"
                      "    def d() → ℝ:\n"
                      "        this.t = 3.0\n"
                      "        E: ℝ = this.t * this.t\n"
                      "        return ∇(E, this.t)\n"
                      "a = A(1.0)\ng = a.d()\n")
        assert ns["g"].item() == 6.0

    def test_other_fields_do_not_require_grad(self):
        ns = run_phyk("class A:\n"
                      "    x: ℝ\n"
                      "    y: ℝ\n"
                      "    def d(): ℝ:\n"
                      "        return ∇(this.x * this.y, this.x)\n"
                      "a = A(2.0, 3.0)\ng = a.d()\n")
        assert ns["g"].item() == 3.0
        assert ns["a"].x.requires_grad and not ns["a"].y.requires_grad


def network(grads_type: str) -> str:
    """Network whose gradients have the shapes (2, 3) and (3,)."""
    return f"""
class Net(W: ℝ[2, 3], b: ℝ[3]):
    def λ(x: ℝ[2]) → ℝ:
        return sum(x @ this.W + this.b)
    def step(lr: ℝ, G: {grads_type}):
        for idx:
            this.learnable_params[idx] = this.learnable_params[idx] - lr * G[idx]
    def fit(x: ℝ[2], lr: ℝ) → ℝ:
        L: ℝ = this(x)
        G: list = ∇(L, this.learnable_params)
        this.step(lr, G)
        return this(x)
net = Net([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], [0.0, 0.0, 0.0])
y = net.fit([1.0, 2.0], 0.1)
"""  # noqa: E501


class TestLists:
    """Lists of tensors."""

    def test_gradients_declared_list(self):
        # L = 3, |∇L|² = 3·(1 + 4) + 3 = 18
        assert run_phyk(network("list"))["y"].item() == pytest.approx(1.2)

    def test_gradients_declared_array(self):
        with pytest.raises(TypeError, match=r"\(2, 3\), \(3,\).*`list`"):
            run_phyk(network("ℝ[P]"))

    def test_equal_shapes_stack(self):
        x = torch.tensor([1.0, 2.0], requires_grad=True)
        value = phyk_array([x, [3, 4]])
        assert value.tolist() == [[1.0, 2.0], [3.0, 4.0]]
        value.sum().backward()
        assert x.grad.tolist() == [1.0, 1.0]
        assert phyk_array([torch.tensor(1.0), 2j]).tolist() == [1, 2j]

    def test_constructor_list(self):
        assert phyk_list([1, 2.0]).tolist() == [1.0, 2.0]
        weights = [torch.ones(2, 3), torch.ones(3)]
        assert phyk_list(weights) == weights

    def test_real_rejects_complex_entries(self):
        with pytest.raises(TypeError, match="declare ℂ"):
            phyk_real([1.0, 2j])
