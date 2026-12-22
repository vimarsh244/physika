"""
Broadcast matrix products give the result of ``torch.matmul`` without copying
the broadcast operand.
"""

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from physika.runtime import phyk_matmul
from tests.conftest import run_phyk


class NewStorage(TorchDispatchMode):
    """Count the elements of all storages that operations allocate."""

    def __init__(self):
        super().__init__()
        self.total = 0
        self.seen = set()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        known = {
            a.untyped_storage().data_ptr()
            for a in args if isinstance(a, torch.Tensor)
        }
        if (isinstance(out, torch.Tensor)
                and out.untyped_storage().data_ptr() not in known):
            self.total += out.untyped_storage().nbytes() // out.itemsize
        return out


SHAPES = [
    ((3, ), (3, )),
    ((4, 3), (3, )),
    ((4, 3), (3, 2)),
    ((5, 4, 3), (5, 3, 2)),
    ((4, 3), (5, 3, 2)),
    ((5, 4, 3), (3, )),
    ((2, 1, 4, 3), (1, 5, 3, 2)),
    # large enough for einsum
    ((8, 1, 64, 64), (8, 16, 64, 1)),
    ((1, 8, 64, 64), (16, 8, 64, 1)),
    ((8, 1, 64, 64), (16, 64, 1)),
    ((1, 64, 32), (64, 32, 2)),
    ((8, 16, 1, 64), (8, 1, 64, 64)),
    ((8, 1, 64, 64), (1, 16, 64, 1)),
    ((8, 1, 64, 64), (8, 16, 64, 64)),
]


@pytest.mark.parametrize("dtype", [torch.float64, torch.complex128])
@pytest.mark.parametrize("shape_a, shape_b", SHAPES)
def test_matmul_values_and_gradients(shape_a, shape_b, dtype):
    torch.manual_seed(0)
    a = torch.randn(shape_a, dtype=dtype, requires_grad=True)
    b = torch.randn(shape_b, dtype=dtype, requires_grad=True)
    actual, expected = phyk_matmul(a, b), torch.matmul(a, b)
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    assert torch.allclose(actual, expected)
    weight = torch.randn(expected.shape, dtype=dtype)
    for got, want in zip(
            torch.autograd.grad((actual * weight).sum().abs(), (a, b)),
            torch.autograd.grad((expected * weight).sum().abs(), (a, b))):
        assert got.shape == want.shape
        assert torch.allclose(got, want)


@pytest.mark.parametrize("a, b", [
    (torch.ones(8, 1, 64, 64), torch.ones(8, 16, 63, 1)),
    (torch.ones(8, 1, 64, 64), torch.ones(7, 16, 64, 1)),
    (torch.ones(8, 1, 64, 64), torch.ones(8, 16, 64, 1).double()),
    (torch.ones(2, 3), torch.ones(2, 3)),
    (torch.tensor(1.0), torch.ones(3)),
    (2.0, 3.0),
])
def test_matmul_errors(a, b):
    with pytest.raises((RuntimeError, TypeError)) as expected:
        a @ b
    with pytest.raises(expected.type) as actual:
        phyk_matmul(a, b)
    assert str(actual.value) == str(expected.value)


def test_broadcast_matrix_is_not_copied():
    source = (
        "def powers(A: ℝ[h, 1, n, n], V: ℝ[h, b, n, 1]): ℝ[h, b, n, 1]:\n"
        "    return A @ V\n")
    A, V = torch.ones(8, 1, 64, 64), torch.ones(8, 16, 64, 1)
    powers = run_phyk(source)["powers"]
    with NewStorage() as plain:
        torch.matmul(A, V)
    with NewStorage() as lowered:
        powers(A, V)
    assert plain.total >= 8 * 16 * 64 * 64
    assert lowered.total <= 2 * V.numel()
