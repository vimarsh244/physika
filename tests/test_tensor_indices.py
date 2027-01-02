"""Regression tests for advanced tensor selection in Physika."""

import pytest
import torch

from tests.conftest import run_phyk, type_errors


@pytest.mark.parametrize("limit, rows", [(0.0, []), (2.0, [[1.0, 2.0]]),
                                         (4.0, [[1.0, 2.0], [3.0, 4.0]])])
def test_row_mask(limit: float, rows: list[list[float]]) -> None:
    source = ("a = [[1.0, 2.0], [3.0, 4.0]]\n"
              f"b = a[torch.lt(a[:,0], {limit})]\n")
    assert type_errors(source) == []
    result = run_phyk(source)["b"]
    assert result.shape == (len(rows), 2)
    assert result.tolist() == rows


def test_integer_vector() -> None:
    source = ("def f(x: ℝ[3]): ℝ[4]:\n"
              "    idx = [2, 0, 2, -2].long()\n"
              "    return x[idx]\n"
              "v = f([1.0, 2.0, 3.0])\n")
    assert type_errors(source) == []
    assert run_phyk(source)["v"].tolist() == [3, 1, 3, 2]


def test_singleton_and_scalar() -> None:
    ns = run_phyk("a = [3.0, 4.0]\n"
                  "idx = torch.arange(1)\n"
                  "v = a[idx]\n"
                  "s = a[torch.tensor(1.0)]\n")
    assert torch.equal(ns["v"], torch.tensor([3.0]))
    assert ns["s"].item() == 4.0


def test_mask_after_subtraction() -> None:
    source = ("a = [1.0, 2.0, 3.0]\n"
              "b = a - 2.0\n"
              "selected = a[torch.lt(b, 0.5)]\n")
    assert run_phyk(source)["selected"].tolist() == [1, 2]


def test_mixed_axes_and_assignment() -> None:
    source = ("a = [[1.0, 2.0], [3.0, 4.0]]\n"
              "idx = 1 - torch.arange(2)\n"
              "b = a[idx, 0]\n"
              "a[idx, 0] = b + 1.0\n"
              "c = a[None, :, :]\n")
    assert type_errors(source) == []
    ns = run_phyk(source)
    assert ns["b"].tolist() == [3, 1]
    assert ns["c"].tolist() == [[[2, 2], [4, 4]]]


def test_invalid_float_vector() -> None:
    with pytest.raises(IndexError):
        run_phyk("a = [1.0, 2.0]\nb = a[torch.ones(1)]\n")


def test_nested_cat() -> None:
    source = ("a = [1.0, 2.0]\n"
              "b = torch.cat([a[None, :], a[None, :]], 0)\n"
              "c = torch.cat([torch.cat([b, b], 1), "
              "torch.cat([a[None, :], a[None, :]], 1)], 0)\n")
    assert run_phyk(source)["c"].tolist() == [[1, 2, 1, 2]] * 3


def test_torch_log_scalar_and_tensor() -> None:
    source = ("x = 2.0\n"
              "a = torch.log(4.0 / x)\n"
              "b = torch.log([1.0, 2.0])\n")
    ns = run_phyk(source)
    assert ns["a"].ndim == 0
    torch.testing.assert_close(ns["a"], ns["b"][1])
