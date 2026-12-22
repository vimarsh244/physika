"""
Tensors created by Physika live on ``DEVICE``.

CI has no GPU, so most tests run on a virtual one, see
``tests/virtual_device.py``.
"""

import sys
from pathlib import Path

import pytest
import torch

import physika.runtime as runtime
from physika.codegen import from_ast_to_torch
from physika.execute import main
from physika.parser import symbol_table
from physika.runtime import (DEVICE, phyk_math_arg, phyk_params, phyk_stack,
                             phyk_tensor)
from tests.conftest import run_phyk
from tests.test_codegen import parse_source_to_ast
from tests.virtual_device import (GPU, exec_on_virtual_gpu, location,
                                  run_on_virtual_gpu, unplaced_tensors)

ROOT = Path(__file__).parent.parent
EXAMPLES = sorted((ROOT / "examples").glob("*.phyk"))
# One training epoch runs the same operations as a thousand
FEWER_EPOCHS = {
    "hnn": ("epochs: ℕ = 1000", "epochs: ℕ = 1"),
    "train_fully_connected": ("epochs : ℕ = 1000", "epochs : ℕ = 1"),
}


def run(source, monkeypatch, path=None, cic=True):
    """Run Physika source on the virtual GPU."""
    return run_on_virtual_gpu(parse_source_to_ast(source, path), monkeypatch,
                              cic)


def cpu_tensors(namespace):
    """Names of the top-level tensors not known to be on the virtual GPU."""
    return [
        name for name, value in namespace.items()
        if isinstance(value, torch.Tensor) and location(value) != GPU
    ]


def reduced(path, changes):
    """Program source with smaller sizes. Every pattern must be present."""
    source = path.read_text()
    for old, new in changes:
        assert old in source, f"{path.name} no longer contains {old!r}"
        source = source.replace(old, new)
    return source


class TestVirtualDevice:
    """The harness reports what CUDA rejects, and nothing else."""

    SETUP = ("import torch\n"
             "from physika.runtime import DEVICE\n"
             "g = torch.zeros(3, device=DEVICE)\n")

    @pytest.mark.parametrize("line", [
        "torch.ones(3) + g",
        "torch.stack([torch.as_tensor(0.0), g[0]])",
        "torch.ones(2, 3) @ g",
        "torch.distributions.Normal(g, torch.tensor(1.0)).rsample()",
        "g.numpy()",
        "g.index_put((torch.as_tensor([0]),), torch.ones(1))",
        "g[torch.tensor([0, 1])] = torch.ones(2)",
        "g[[0, 1]] = torch.ones(2)",
        "torch.tensor(1.0).add_(g[0])",
    ])
    def test_rejected(self, line, monkeypatch):
        _, mismatches = exec_on_virtual_gpu(self.SETUP + line, monkeypatch)
        assert mismatches and mismatches[0].endswith(f"in {line}")

    @pytest.mark.parametrize("line", [
        "torch.tensor(2.0) * g",
        "torch.ones(3).to(DEVICE) + g",
        "g.cpu().numpy()",
        "g[torch.tensor([0, 1])]",
        "g.index_put((torch.as_tensor(0),), torch.tensor(1.0))",
        "g[torch.tensor([0, 1])] = g[:2] + 1.0",
        "g[0:2] = torch.ones(2)",
        "g.add_(torch.tensor(1.0))",
    ])
    def test_accepted(self, line, monkeypatch):
        _, mismatches = exec_on_virtual_gpu(self.SETUP + line, monkeypatch)
        assert mismatches == []

    @pytest.mark.parametrize("line, found", [
        ("torch.as_tensor(1.0)", 1),
        ("torch.distributions.Normal(0.0, 1.0)", 1),
        ("torch.zeros(3, device=DEVICE)", 0),
        ("torch.distributions.Normal(*phyk_params(0.0, 1.0))", 0),
        ("torch.zeros(2, dtype=torch.tensor(1j).dtype, device=DEVICE)", 0),
        ("x.index_put((torch.as_tensor(int(i)),), y)", 0),
        ("x.index_put((torch.as_tensor(int(i)),), torch.as_tensor(y))", 1),
    ])
    def test_unplaced_tensors(self, line, found):
        assert len(unplaced_tensors(line)) == found


class TestHelpers:
    """Contracts of the ``phyk_*`` runtime helpers."""

    def test_tensor_keeps_dtype_and_identity(self):
        x = torch.tensor([1, 2], device=DEVICE)
        assert phyk_tensor(x) is x
        assert phyk_tensor(3).dtype == torch.int64
        assert phyk_tensor(3, torch.float64).dtype == torch.float64

    @pytest.mark.parametrize("value, dtype", [
        (2, torch.float32),
        (2.5, torch.float32),
        (2 + 1j, torch.complex64),
        (torch.tensor(2.0, dtype=torch.float64), torch.float64),
        (torch.tensor(1j), torch.complex64),
        ([1.0, 2.0], torch.float32),
    ])
    def test_math_arg_dtype(self, value, dtype):
        result = phyk_math_arg(value)
        assert result.dtype == dtype
        assert result.device.type == DEVICE.type

    def test_math_arg_keeps_imaginary_part(self):
        assert phyk_math_arg(3 + 4j).item() == 3 + 4j

    def test_math_arg_rejects_non_numbers(self):
        with pytest.raises((TypeError, ValueError)):
            phyk_math_arg("x")

    def test_stack_is_differentiable(self):
        x = torch.tensor(2.0, device=DEVICE, requires_grad=True)
        phyk_stack([1.0, x * x]).sum().backward()
        assert x.grad.item() == 4.0

    def test_params(self):
        sigma = torch.tensor(0.5, dtype=torch.float64, requires_grad=True)
        mu, scale = phyk_params(0.1, sigma)
        # 0.1 is not rounded to float32 when sigma is float64
        assert mu.item() == 0.1
        torch.distributions.Normal(mu, scale).rsample((3, )).sum().backward()
        assert sigma.grad is not None


class TestGeneratedCode:
    """Small programs whose tensors must all be on the device."""

    @pytest.mark.parametrize(
        "source",
        [
            ("a: ℕ = 3\nx: ℝ[a, 2] ~ Normal(0.0, 1.0, a, 2)\n"
             "y: ℝ[a, 2] = x + zeros(a, 2)\n"),
            ("n: ℕ = 4\nμ: ℝ[n, n] = zeros(n, n)\nσ: ℝ = 1.0 / sqrt(n)\n"
             "y: ℝ[n, n] ~ Normal(μ, σ)\n"),
            "x: ℝ[2] ~ Uniform(0.0, 1.0, 2)\ny: ℝ[2] = x + zeros(2)\n",
            "x: ℝ[2] ~ Beta(1.0, 2.0, 2)\ny: ℝ[2] = x + zeros(2)\n",
            "x: ℝ[2] ~ Gamma(1.0, 2.0, 2)\ny: ℝ[2] = x + zeros(2)\n",
            "x: ℝ[2] ~ Bernoulli(0.5, 2)\ny: ℝ[2] = x + zeros(2)\n",
            ("b: ℝ[4], lp: ℝ[4] ~ Bernoulli(0.5, 4, \"score-function\")\n"
             "y = b + lp + zeros(4)\n"),
            ("z: ℝ[3] = zeros(3)\nloss: ℝ = sum(z * z)\nep: ℕ = 2\n"
             "y = [ep + 1, loss]\ny\n"),
            "c: ℂ[2] = [1.0 + 2.0j, 3.0]\ny = c + zeros(2)\n",
            ("def f(x: ℝ): ℝ:\n    return x ** 2.0\n"
             "t: ℝ = 3.0\ny = grad(f(t), t)\n"),
            ("def f(x: ℝ[2]): ℂ[2]:\n    return x * i\n"
             "w: ℂ[2] = f([1.0, 2.0])\nz: ℂ = 2.0\ny = w * z\n"),
            # Compiled from terms the CIC elaborator verified
            ("def f(x: ℝ[3], v: ℝ): ℝ[3]:\n    x[1] = v\n    return x\n"
             "y = f([1.0, 2.0, 3.0], 5.0)\n"),
            ("def f(x: ℝ): ℝ:\n    return abs(x) + sin(x)\ny = f(2.0)\n"),
            ("def f(n: ℕ): ℝ[n]:\n    return zeros(n)\ny = f(3)\n"),
            ("def f(x: ℝ[3]): ℝ[3]:\n    return for k : ℕ(3) → x[k] * 2.0\n"
             "y = f([1.0, 2.0, 3.0])\n"),
            ("def f(x: ℝ[2]): ℝ[2]:\n    if sum(x) > 0.0:\n        return x\n"
             "    else:\n        return zeros(2)\ny = f([1.0, 2.0])\n"),
        ],
        ids=[
            "normal_shape", "tensor_sigma", "uniform", "beta", "gamma",
            "bernoulli", "dual_sample", "mixed_list", "complex_array",
            "grad_scalar", "complex_values", "set_element", "abs_sin", "zeros",
            "for_expr", "branches"
        ])
    @pytest.mark.parametrize("cic", [True, False])
    def test_program(self, source, cic, monkeypatch):
        namespace, mismatches = run(source, monkeypatch, cic=cic)
        assert mismatches == []
        assert cpu_tensors(namespace) == []

    CLASS = ("class Lin(W: ℝ[2, 2], s: ℝ):\n"
             "    t: ℝ\n"
             "    def λ(x: ℝ[2]) → ℝ[2]:\n"
             "        return this.W @ x + this.s + this.t\n")

    @pytest.mark.parametrize("declaration", ["m", "m: Lin"])
    def test_instance(self, declaration, monkeypatch):
        """Instances are on the device with and without a type annotation."""
        source = (self.CLASS +
                  f"{declaration} = Lin([[1.0, 0.0], [0.0, 1.0]], 2.0)\n"
                  "y = m([1.0, 2.0])\n")
        namespace, mismatches = run(source, monkeypatch)
        assert mismatches == []
        module = namespace["m"]
        tensors = list(module.parameters()) + list(module.buffers())
        assert len(tensors) == 3
        assert {location(t) for t in tensors} == {GPU}

    def test_plain_attributes(self, monkeypatch):
        """Tensors of a class without λ are not parameters or buffers."""
        source = ("class P:\n    mass: ℝ\n    v: ℝ[2]\n"
                  "    def p() : ℝ[2]:\n        return this.mass * this.v\n"
                  "a = P(2.0, [1.0, 2.0])\ny = a.p()\n")
        namespace, mismatches = run(source, monkeypatch)
        assert mismatches == []
        assert location(namespace["a"].mass) == GPU
        assert location(namespace["a"].v) == GPU

    def test_list_parameter(self, monkeypatch):
        source = ("class Poly(cs: list):\n"
                  "    def at(x: ℝ[2]) → ℝ:\n"
                  "        return sum(this.cs * x)\n"
                  "p = Poly([1.0, 2.0])\ny = p.at([1.0, 2.0])\n")
        namespace, mismatches = run(source, monkeypatch)
        assert mismatches == []
        assert location(namespace["p"].cs) == GPU
        assert namespace["y"].item() == 5.0

    def test_method_parameters(self, monkeypatch):
        source = ("class Bowl(k: ℝ):\n"
                  "    def force(x: ℝ[2]) → ℝ[2]:\n"
                  "        E = sum(this.k * x * x)\n"
                  "        return ∇(E, x)\n"
                  "b = Bowl(3.0)\ny = b.force([1.0, 2.0])\n")
        namespace, mismatches = run(source, monkeypatch)
        assert mismatches == []
        assert namespace["y"].tolist() == [6.0, 12.0]
        assert location(namespace["y"]) == GPU

    def test_array_grad_target_is_a_leaf(self, monkeypatch):
        """``.to(DEVICE)`` after ``requires_grad_`` returned a non-leaf."""
        source = ("def f(x: ℝ[2]): ℝ:\n    return sum(x * x)\n"
                  "x: ℝ[2] = [1.0, 2.0]\ny = f(x)\ng = grad(y, x)\n")
        namespace, mismatches = run(source, monkeypatch)
        assert mismatches == []
        assert namespace["x"].is_leaf
        assert location(namespace["x"]) == GPU
        assert namespace["g"].tolist() == [2.0, 4.0]


class TestRuntime:
    """Runtime functions called with Python values."""

    @pytest.mark.parametrize("call", [
        "runtime.tanh(1.0)", "runtime.imag(1j)", "runtime.imag(1.0)",
        "runtime.atan2(1.0, 2.0)", "runtime.solve('y = 2 * x', y=6.0)[0]",
        "runtime.random_complex(2, 3)",
        "runtime.compute_grad(lambda t: t * t, 3.0)",
        "runtime.compute_grad(lambda t: (t * t).sum(), torch.ones(2))"
    ])
    def test_result_on_device(self, call, monkeypatch):
        code = f"import torch, physika.runtime as runtime\ny = {call}\n"
        namespace, mismatches = exec_on_virtual_gpu(code, monkeypatch)
        assert mismatches == []
        assert location(namespace["y"]) == GPU

    @pytest.mark.parametrize("x0", ["[0.5, 0.0, 1.0]", "[0.5]"])
    def test_simulate_plots_cpu_arrays(self, x0, monkeypatch):
        import matplotlib.pyplot as plt
        monkeypatch.setattr(plt, "show", lambda: plt.close("all"))
        code = ("import torch\nfrom physika.runtime import DEVICE, simulate\n"
                f"damping = torch.tensor({x0}, device=DEVICE)\n"
                f"simulate(lambda x: x * damping, {x0}, 5, 0.1)\n")
        _, mismatches = exec_on_virtual_gpu(code, monkeypatch)
        assert mismatches == []

    def test_animate(self, monkeypatch):
        """Fixed arguments and time can be combined with device tensors."""
        import matplotlib.pyplot as plt
        monkeypatch.setattr(plt, "show", lambda: plt.close("all"))
        monkeypatch.setitem(sys.modules, "pyvista", None)
        code = ("import torch\n"
                "from physika.runtime import DEVICE, animate\n"
                "zero = torch.zeros((), device=DEVICE)\n"
                "def f(a, b, t, c):\n"
                "    return torch.stack([zero, a, b, t, c]).sum()\n"
                "animate(f, 1.0, 2.0, 3.0, 0.0, 1.0, 10)\n")
        _, mismatches = exec_on_virtual_gpu(code, monkeypatch)
        assert mismatches == []

    def test_train(self, monkeypatch):
        source = ("class Lin(w: ℝ, b: ℝ):\n"
                  "    def λ(x: ℝ) → ℝ:\n"
                  "        return this.w * x + this.b\n"
                  "X: ℝ[2] = [1.0, 2.0]\ny: ℝ[2] = [2.0, 4.0]\n"
                  "m = Lin(1.0, 0.0)\nt = train(m, X, y, 1, 0.1)\n"
                  "e = evaluate(t, X, y)\n")
        _, mismatches = run(source, monkeypatch)
        assert mismatches == []

    def test_sampled_math_argument_draws_once(self):
        """The argument used to be evaluated twice, drawing two samples."""
        source = "physika.seed(0)\na: ℝ = exp({})\nb: ℝ = {}\n".replace(
            "{}", "Normal(0.0, 1.0)")
        namespace = run_phyk(source)
        torch.manual_seed(0)
        samples = run_phyk("a: ℝ = {}\nb: ℝ = {}\n".replace(
            "{}", "Normal(0.0, 1.0)"))
        assert torch.equal(namespace["a"], samples["a"].exp())
        assert torch.equal(namespace["b"], samples["b"])

    def test_seeded_samples_unchanged(self):
        """Tensor parameters draw the same stream as Python numbers."""
        namespace = run_phyk(
            "physika.seed(0)\nx: ℝ[3] ~ Normal(1.0, 2.0, 3)\n")
        torch.manual_seed(0)
        if DEVICE.type == "cpu":
            expected = torch.distributions.Normal(1.0, 2.0).rsample((3, ))
            assert torch.equal(namespace["x"], expected)


class TestPrograms:
    """Examples, and the tutorials that failed on CUDA machines."""

    @pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.stem)
    def test_example(self, path, monkeypatch):
        import matplotlib.pyplot as plt
        monkeypatch.setattr(plt, "show", lambda: plt.close("all"))
        changes = [FEWER_EPOCHS[path.stem]
                   ] if path.stem in FEWER_EPOCHS else []
        namespace, mismatches = run(reduced(path, changes), monkeypatch,
                                    path.resolve())
        assert mismatches == []
        assert cpu_tensors(namespace) == []

    @pytest.mark.parametrize("stem, changes", [
        ("sir", [("timesteps: ℝ = 200", "timesteps: ℝ = 5")]),
        ("selkov_glycolysis", [("timesteps: ℝ = 600", "timesteps: ℝ = 5")]),
        ("single_particle_model", [("train_substeps_per_sample: ℕ = 90",
                                    "train_substeps_per_sample: ℕ = 1"),
                                   ("validation_substeps_per_sample: ℕ = 45",
                                    "validation_substeps_per_sample: ℕ = 1"),
                                   ("epochs: ℕ = 5", "epochs: ℕ = 1")]),
        ("tfn_tutorial", [("num_points: ℝ = 15", "num_points: ℝ = 3"),
                          ("eval_samples: ℕ = 30", "eval_samples: ℕ = 1")]),
        ("vae_mnist", [("784", "12"), ("256", "8"), ("20", "3"), ("1000", "2"),
                       ("epochs : ℕ = 2", "epochs : ℕ = 1")]),
    ],
                             ids=lambda v: v if isinstance(v, str) else "")
    def test_tutorial(self, stem, changes, monkeypatch):
        path = ROOT / "tutorials" / f"{stem}.phyk"
        namespace, mismatches = run(reduced(path, changes), monkeypatch, path)
        assert mismatches == []
        assert cpu_tensors(namespace) == []


def test_helpers_imported_only_when_used():
    ast = parse_source_to_ast("x: ℝ = 1.0\n")
    assert "phyk_" not in from_ast_to_torch(ast, print_code=False)
    ast = parse_source_to_ast("x: ℝ = sqrt(2.0)\n")
    code = from_ast_to_torch(ast, print_code=False)
    assert "from physika.runtime import phyk_math_arg" in code
    assert hasattr(runtime, "phyk_math_arg")


class TestReservedNames:
    """Names chosen by a program cannot break the code Physika generates."""

    @pytest.mark.parametrize("name", [
        "tuple", "isinstance", "torch", "DEVICE", "phyk_tensor",
        "phyk_math_arg", "Union", "re", "builtins"
    ])
    def test_helpers_and_runtime_are_isolated(self, name, tmp_path,
                                              monkeypatch, capsys):
        """Runs through the CLI, which shares names with ``runtime.py``."""
        path = tmp_path / "case.phyk"
        path.write_text(f"def g(x: ℝ): ℝ:\n    return x\n{name}: ℝ = 3.0\n"
                        "g(1.0)\n")
        monkeypatch.setattr(sys, "argv", ["physika", str(path)])
        symbol_table.clear()  # main() expects a new process
        before = dict(vars(runtime))
        if name.startswith("phyk_"):
            with pytest.raises(SyntaxError, match=f"'{name}' is used by"):
                main()
        else:
            main()
            assert "1.0 ∈ ℝ" in capsys.readouterr().out
        assert vars(runtime) == before

    @pytest.mark.parametrize("name", ["tuple", "isinstance", "DEVICE", "re"])
    def test_math_call(self, name):
        namespace = run_phyk(f"{name}: ℝ = 3.0\ny: ℝ = exp(0.0)\n")
        assert namespace["y"].item() == 1.0

    @pytest.mark.parametrize("source", [
        "DEVICE: ℝ = 3.0\ny = zeros(2)\n",
        "torch: ℝ = 3.0\ny = exp(1.0)\n",
        "def phyk_stack(x: ℝ): ℝ:\n    return x\n",
        "def f(phyk_tensor: ℝ): ℝ:\n    return phyk_tensor\n",
    ])
    def test_clash_with_generated_code(self, source):
        with pytest.raises(SyntaxError, match="is used by generated code"):
            run_phyk(source)
