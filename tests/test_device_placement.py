"""Tensor creation in Physika runtime and execution respects DEVICE."""

import sys
from types import SimpleNamespace

import pytest
import torch

import physika.execute as execute
import physika.runtime as runtime

META = torch.device("meta")


@pytest.fixture
def meta_device(monkeypatch):
    """Use PyTorch's meta device so placement is observable without a GPU."""
    monkeypatch.setattr(runtime, "DEVICE", META)
    return META


def assert_on_device(value, device=META):
    """Assert a tensor or tuple of tensors lives on *device*."""
    if isinstance(value, tuple):
        assert all(item.device == device for item in value)
    else:
        assert value.device == device


def test_math_tensor_places_results_on_device(meta_device):
    assert_on_device(runtime._math_tensor(3.0))
    assert_on_device(runtime._math_tensor(3))
    assert_on_device(runtime._math_tensor(1 + 2j))
    assert_on_device(runtime._math_tensor(torch.tensor([1.0])))
    on_device = torch.empty(2, device=META)
    assert runtime._math_tensor(on_device) is on_device


def test_runtime_helpers_place_results_on_device(meta_device):
    assert_on_device(runtime.tanh(0.5))
    assert_on_device(runtime.tanh(torch.tensor([0.5])))
    assert_on_device(runtime.imag(0.5))
    assert_on_device(runtime.imag(1 + 2j))
    assert_on_device(runtime.atan2(1.0, 2.0))
    assert_on_device(runtime.solve("y = 2 * x", y=6.0))
    assert_on_device(runtime.random_complex(2, 3))


def test_compute_grad_places_results_on_device(meta_device):
    assert_on_device(runtime.compute_grad(lambda t: t * t, 3.0))
    assert_on_device(
        runtime.compute_grad(lambda t: t * t, torch.tensor([1.0, 2.0])))
    x = torch.tensor(3.0, device=META, requires_grad=True)
    assert_on_device(runtime.compute_grad(x * x, x))


def test_execute_main_uses_device_context_and_namespace_copy(
        tmp_path, monkeypatch):
    monkeypatch.setattr(runtime, "DEVICE", META)
    generated = """
import torch
import physika.runtime as _runtime

tensor = torch.tensor([1.0, 2.0])
zeros = torch.zeros(3)
normal = torch.distributions.Normal(0.0, 1.0, validate_args=False)
uniform = torch.distributions.Uniform(0.0, 1.0, validate_args=False)
parameter = torch.nn.Parameter(torch.ones(2))
_runtime._captured = {
    "tensor": tensor,
    "zeros": zeros,
    "normal_mean": normal.mean,
    "normal_scale": normal.scale,
    "uniform_low": uniform.low,
    "uniform_high": uniform.high,
    "parameter": parameter,
    "default_device": torch.get_default_device(),
}
print = "program variable"
DEVICE = "program variable"
"""
    monkeypatch.setattr(execute, "from_ast_to_torch",
                        lambda *args, **kwargs: generated)
    source = tmp_path / "program.phyk"
    source.write_text("x: ℝ = 1.0\n")
    monkeypatch.setattr(sys, "argv", ["physika", str(source)])
    original_print = runtime.print
    original_device = runtime.DEVICE
    try:
        execute.main()
        captured = runtime._captured
        assert captured["default_device"] == META
        for name in ("tensor", "zeros", "normal_mean", "normal_scale",
                     "uniform_low", "uniform_high", "parameter"):
            assert captured[name].device == META, name
        assert runtime.print is original_print
        assert runtime.DEVICE == original_device
    finally:
        if hasattr(runtime, "_captured"):
            del runtime._captured


def test_run_phyk_uses_device_context(meta_device):
    from tests.conftest import run_phyk
    ns = run_phyk("x_tensor: R[2] = [1.0, 2.0]\n")
    assert ns["x_tensor"].device == META


def test_simulate_moves_states_to_cpu(monkeypatch):
    original_stack = torch.stack
    cpu_calls = []

    class Stacked:

        def __init__(self, tensor):
            self._tensor = tensor

        def cpu(self):
            cpu_calls.append(True)
            return self._tensor.cpu()

    def fake_stack(trajectory, *args, **kwargs):
        return Stacked(original_stack(trajectory, *args, **kwargs))

    fake_plt = SimpleNamespace(
        **{
            name: (lambda *args, **kwargs: None)
            for name in ("figure", "plot", "ylabel", "xlabel", "title", "grid",
                         "show")
        })
    monkeypatch.setitem(sys.modules, "matplotlib",
                        SimpleNamespace(pyplot=fake_plt))
    monkeypatch.setitem(sys.modules, "matplotlib.pyplot", fake_plt)
    monkeypatch.setattr(runtime.torch, "stack", fake_stack)

    runtime.simulate(lambda state: state * 0.5, [1.0], 2, 0.1)
    assert cpu_calls == [True]
