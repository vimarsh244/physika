"""Regression tests for complex scalar arguments (PHY-14)."""

import cmath

import pytest
import torch

from tests.conftest import run_phyk


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_complex_scalar_builtins(dtype: torch.dtype) -> None:
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(dtype)
        ns = run_phyk("def magnitude(z: ℂ): ℝ:\n"
                      "    return abs(z)\n"
                      "a = magnitude(3.0+4j)\n"
                      "b = exp(2j)\n"
                      "c = real(3.0+4j)\n"
                      "d = mean(3)\n")
        assert ns["a"].item() == 5.0
        assert ns["b"].item() == pytest.approx(cmath.exp(2j))
        assert ns["b"].real.dtype == dtype
        assert ns["c"].item() == 3.0
        assert ns["d"].item() == 3.0
    finally:
        torch.set_default_dtype(previous)


def test_tensor_gradient() -> None:
    ns = run_phyk("def f(z: ℂ): ℝ:\n    return abs(z)\n")
    z = torch.tensor(3 + 4j, requires_grad=True)
    ns["f"](z).backward()
    assert z.grad is not None
    assert z.grad.item() == pytest.approx(0.6 + 0.8j)
