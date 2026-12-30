from functools import reduce
from pathlib import Path

import numpy as np
import pytest
import torch

from physika.runtime import DEVICE
from tests.conftest import exec_phyk, run_phyk, type_errors

X = np.array([[0, 1], [1, 0]])
Y = np.array([[0, -1j], [1j, 0]])
Z = np.diag([1, -1])
MINUS = np.array([[0, 0], [1, 0]])


@pytest.fixture(scope="module")
def quantum():
    """The namespace of std/quantum.phyk."""
    return exec_phyk("quantum")


def chain(operators, n):
    """Product of operators, given as {spin: matrix}, on n spins."""
    return reduce(np.kron, [operators.get(k, np.eye(2)) for k in range(n)])


def close(result, expected):
    """Compare at single precision."""
    return np.allclose(result.cpu().numpy(), expected, atol=2e-5)


def tensor(a):
    """A complex tensor."""
    return torch.tensor(np.asarray(a), dtype=torch.complex64, device=DEVICE)


def random_state(d):
    """A random density matrix."""
    rng = np.random.default_rng(1)
    m = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    return m @ m.conj().T / np.trace(m @ m.conj().T)


def test_types():
    """The module has no type errors."""
    module = Path("physika/std/quantum.phyk").read_text(encoding="utf-8")
    assert type_errors(module) == []


def test_spin_operators(quantum):
    """Matrices in the basis |up⟩, |down⟩."""
    for name, matrix in (("sigmax", X), ("sigmay", Y), ("sigmaz", Z),
                         ("sigmam", MINUS)):
        assert close(quantum[name](), matrix)


def test_ladder_operator(quantum):
    """a†a counts, and [a, a†] = 1 below the cutoff."""
    a = quantum["destroy"](5).cpu().numpy()
    assert np.allclose(a.conj().T @ a, np.diag(range(5)), atol=1e-5)
    commutator = a @ a.conj().T - a.conj().T @ a
    assert np.allclose(commutator[:4, :4], np.eye(4), atol=1e-5)


@pytest.mark.parametrize("k", [0, 1, 2])
def test_site(quantum, k):
    """The first and the last spin included."""
    assert close(quantum["site"](tensor(Y), k, 3), chain({k: Y}, 3))


@pytest.mark.parametrize("n", [2, 3, 5])
def test_chains(quantum, n):
    """Against sums built with NumPy."""
    bonds = {
        name: sum(chain({
            k: m,
            k + 1: m
        }, n) for k in range(n - 1))
        for name, m in (("x", X), ("y", Y), ("z", Z))
    }
    field = sum(chain({k: X}, n) for k in range(n))
    assert close(quantum["ising_chain"](1.5, 0.7, n),
                 -1.5 * bonds["z"] - 0.7 * field)
    assert close(quantum["heisenberg_chain"](2.0, n),
                 0.5 * sum(bonds.values()))


def test_heisenberg_dimer(quantum):
    """A singlet at -3J/4 and a triplet at J/4."""
    E = torch.linalg.eigvalsh(quantum["heisenberg_chain"](1.0, 2))
    assert close(E, [-0.75, 0.25, 0.25, 0.25])


def test_evolve(quantum):
    """Rabi oscillation."""
    psi = quantum["evolve"](tensor(0.5 * X), tensor([1, 0]), 0.8)
    assert close(psi, [np.cos(0.4), -1j * np.sin(0.4)])


def test_thermal_state(quantum):
    """Boltzmann populations."""
    p = np.exp([-0.6, 0.6])
    assert close(quantum["thermal_state"](tensor(Z), 0.6),
                 np.diag(p / p.sum()))


def test_lindblad(quantum):
    """Against NumPy; the trace is conserved."""
    rho = random_state(2)
    LL = MINUS.T @ MINUS
    expected = (-1j * (X @ rho - rho @ X) + 0.3 *
                (MINUS @ rho @ MINUS.T - 0.5 * (LL @ rho + rho @ LL)))
    result = quantum["lindblad"](tensor(X), tensor(MINUS), 0.3, tensor(rho))
    assert close(result, expected)
    assert abs(np.trace(expected)) < 1e-12


def test_example():
    """The decay in the example follows exp(-γt)."""
    path = Path("examples/spin_chain.phyk")
    ns = run_phyk(path.read_text(encoding="utf-8"), str(path))
    assert float(ns["decay"](0.7, 2.0, 40)) == pytest.approx(np.exp(-1.4),
                                                             abs=1e-5)
    H = -1.0 * sum(chain({k: Z, k + 1: Z}, 6) for k in range(5))
    H = H - 0.5 * sum(chain({k: X}, 6) for k in range(6))
    assert close(ns["E"], np.linalg.eigvalsh(H))
