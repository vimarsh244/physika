import numpy as np
import pytest
import torch

from physika import linalg
from tests.conftest import run_phyk, type_errors

HEAD = """
X : ℂ[2,2] = [[0.0, 1.0], [1.0, 0.0]]
Y : ℂ[2,2] = [[0.0, -1j], [1j, 0.0]]
Sz : ℂ[2,2] = [[1.0, 0.0], [0.0, -1.0]]
A : ℝ[2,3] = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
φ = [1.0, 1j]
ψ = [2.0, 1.0 + 1j]
u : ℝ[3] = [1.0, 2.0, 3.0]
"""

PHI, PSI = np.array([1, 1j]), np.array([2, 1 + 1j])
SX = np.array([[0, 1], [1, 0]])
SY = np.array([[0, -1j], [1j, 0]])
SZ = np.diag([1, -1])
A = np.array([[1, 2, 3], [4, 5, 6]])

CASES = [
    ("A†", A.T),
    ("Y†", SY),
    ("(X @ Y)†", (SX @ SY).conj().T),
    ("Sz ⊗ X", np.kron(SZ, SX)),
    ("φ ⊗ ψ", np.kron(PHI, PSI)),
    ("X ⊗ X + Y ⊗ Y", np.kron(SX, SX) + np.kron(SY, SY)),
    ("X - 2.0 * Sz ⊗ eye(1) @ X", SX - 2 * SZ @ SX),
    ("X - Y† @ X", SX - SY @ SX),
    ("-(1j * X)†", 1j * SX),
    ("⟨φ|ψ⟩", PHI.conj() @ PSI),
    ("⟨φ|Y|ψ⟩", PHI.conj() @ SY @ PSI),
    ("⟨φ|X @ Sz|ψ⟩", PHI.conj() @ SX @ SZ @ PSI),
    ("|ψ⟩⟨φ|", np.outer(PSI, PHI.conj())),
    ("2.0 * |ψ⟩⟨ψ| + X", 2 * np.outer(PSI, PSI.conj()) + SX),
    ("|⟨φ|ψ⟩|**2", abs(PHI.conj() @ PSI)**2),
    ("comm(X, Y)", 2j * SZ),
    ("acomm(X, Y)", 0 * SZ),
    ("trace(Sz @ Sz)", 2),
    ("det(X)", -1),
    ("inv(Y)", SY),
    ("expm(-0.5j * X)", np.cos(0.5) * np.eye(2) - 1j * np.sin(0.5) * SX),
    ("eigvalsh(X + Sz)", [-(2**0.5), 2**0.5]),
    ("norm(u)", 14**0.5),
    ("eye(2)", np.eye(2)),
    ("diag(u)", np.diag([1, 2, 3])),
    ("inner(φ, ψ)", PHI.conj() @ PSI),
    ("expect(ψ, X)", PSI.conj() @ SX @ PSI),
]


def close(value, expected):
    """Compare a result with NumPy at single precision."""
    value = torch.as_tensor(value).detach().cpu().numpy()
    return np.shape(value) == np.shape(expected) and np.allclose(
        value, expected, atol=1e-5)


@pytest.mark.parametrize("expr, expected", CASES)
def test_top_level(expr, expected):
    """At program level."""
    src = f"{HEAD}x = {expr}\n"
    assert type_errors(src) == []
    assert close(run_phyk(src)["x"], expected)


@pytest.mark.parametrize("expr, expected", CASES)
def test_in_function(expr, expected):
    """In functions, which have their own grammar."""
    src = f"{HEAD}def f(a: ℝ): ℂ:\n    r = {expr}\n    return r\nx = f(0.0)\n"
    assert close(run_phyk(src)["x"], expected)


def test_absolute_value_is_unchanged():
    """``|x|`` is still the absolute value."""
    assert float(run_phyk("x = |2.0 - 5.0| + |-1.0|\n")["x"]) == 4.0


def test_eigh():
    """The columns of V are the eigenvectors, and the types are known."""
    src = (f"{HEAD}E, V = eigh(Y)\n"
           "M = V @ (0j + diag(E)) @ V†\nground = V[:, 0]\n")
    assert type_errors(src) == []
    ns = run_phyk(src)
    assert close(ns["E"], [-1, 1]) and close(ns["M"], SY)
    assert type_errors(f"{HEAD}E, V = eigh(Y)\nx : ℝ[3] = E\n") != []


@pytest.mark.parametrize("t", [0.05, 0.5, 3.0, 10.0])
def test_expm_accuracy(t):
    """Accurate to single precision, and differentiable."""
    x = torch.tensor(t, requires_grad=True)
    U = linalg.expm(-1j * x * torch.tensor(SX, dtype=torch.complex64))
    assert U.dtype == torch.complex64
    expected = np.cos(t) * np.eye(2) - 1j * np.sin(t) * SX
    assert np.allclose(U.detach().numpy(), expected, rtol=0, atol=2e-7)
    grad, = torch.autograd.grad(U[0, 0].real, x)
    assert float(grad) == pytest.approx(-np.sin(t), abs=1e-6)


def test_partial_trace():
    """Each subsystem of a product state is recovered."""
    rng = np.random.default_rng(0)
    parts = []
    for d in (2, 3, 2):
        m = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
        parts.append(m @ m.conj().T / np.trace(m @ m.conj().T))
    rho = torch.tensor(np.kron(np.kron(parts[0], parts[1]), parts[2]))
    for k, part in enumerate(parts):
        assert close(linalg.ptrace(rho, [2, 3, 2], k), part)


def test_entanglement_entropy():
    """ln 2 for a Bell pair, 0 for a product state."""
    ns = run_phyk("up : ℝ[2] = [1.0, 0.0]\ndn : ℝ[2] = [0.0, 1.0]\n"
                  "bell = (up ⊗ up + dn ⊗ dn) / sqrt(2.0)\n"
                  "a = entropy(ptrace(|bell⟩⟨bell|, [2, 2], 1))\n"
                  "p = up ⊗ dn\n"
                  "b = entropy(ptrace(|p⟩⟨p|, [2, 2], 1))\n")
    assert float(ns["a"]) == pytest.approx(np.log(2), abs=1e-5)
    assert float(ns["b"]) == pytest.approx(0, abs=1e-5)


def test_gradient_of_energy():
    """Expectation values are differentiable."""
    ns = run_phyk(f"{HEAD}def energy(t: ℝ): ℝ:\n"
                  "    s = [cos(t), sin(t)]\n"
                  "    return real(⟨s|Sz|s⟩)\n"
                  "t : ℝ = 0.3\ng = grad(energy(t), t)\n")
    assert float(ns["g"]) == pytest.approx(-2 * np.sin(0.6), abs=1e-5)


@pytest.mark.parametrize("statement, message", [
    ("x = ⟨φ|u⟩", "states of the same size"),
    ("x = ⟨φ|A|ψ⟩", "matching sizes"),
    ("x = ⟨X|φ⟩", "a state is a vector"),
    ("x = φ†", "needs a matrix"),
    ("x : ℝ[2,2] = X ⊗ X", "declared"),
    ("x = kron(X)", "expects 2 args"),
])
def test_type_errors(statement, message):
    """Wrong shapes are found before the program runs."""
    errors = type_errors(f"{HEAD}{statement}\n")
    assert len(errors) == 1 and message in errors[0]


@pytest.mark.parametrize("call, message", [
    ("eigvalsh(X @ Sz)", "needs a Hermitian matrix"),
    ("det(A)", "needs a square matrix"),
    ("ptrace(X, [2, 2], 0)", "do not multiply to 2"),
])
def test_runtime_errors(call, message):
    """What the types do not say is checked when the program runs."""
    with pytest.raises(ValueError, match=message):
        run_phyk(f"{HEAD}x = {call}\n")


def test_own_definition_wins():
    """A program keeps its own functions; the notation keeps its meaning."""
    ns = run_phyk(f"{HEAD}def kron(a: ℝ, b: ℝ): ℝ:\n    return a + b\n"
                  "x = kron(1.0, 2.0)\ny = X ⊗ Sz\n")
    assert ns["x"] == 3.0
    assert close(ns["y"], np.kron(SX, SZ))


def test_complex_array_literal():
    """Real and complex numbers can be mixed in one array."""
    assert type_errors("x : ℂ[2] = [1.0, 1j]\n") == []
    assert type_errors("x = [[1.0, 0.0], [1j, 0.0]]\n") == []
    assert type_errors("x = [[1.0, 0.0], [1j]]\n") != []


def test_declared_complex_array():
    """An array of ℂ is complex, even if its entries are real."""
    src = ("a : ℂ[2] = [1.0, 0.0]\nb = (1j * a) @ a\n"
           "def f(x: ℝ): ℂ:\n    c : ℂ[2] = [x, 0.0]\n"
           "    return (1j * c) @ c\nd = f(2.0)\n")
    ns = run_phyk(src)
    assert ns["a"].is_complex()
    assert close(ns["b"], 1j) and close(ns["d"], 4j)
