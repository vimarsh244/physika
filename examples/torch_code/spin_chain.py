import torch
import torch.nn as nn
import torch.optim as optim
from physika.runtime import DEVICE

from physika.runtime import print
from physika.runtime import _math_tensor
from physika.linalg import comm, acomm, expm, eigh, eye
from physika import linalg as _linalg

# === Functions ===
def decay(γ, t, steps):
    H = (0.5 * sigmaz())
    L = sigmam()
    ρ = _linalg.outer(up, up)
    dt = (t / steps)
    for k in range(int(0), int(steps)):
        k1 = lindblad(H, L, γ, ρ)
        k2 = lindblad(H, L, γ, (ρ + ((0.5 * dt) * k1)))
        k3 = lindblad(H, L, γ, (ρ + ((0.5 * dt) * k2)))
        k4 = lindblad(H, L, γ, (ρ + (dt * k3)))
        ρ = (ρ + ((dt * (((k1 + (2.0 * k2)) + (2.0 * k3)) + k4)) / 6.0))
    return torch.real(_math_tensor(_linalg.braket(up, ρ, up)))

def sigmax():
    σ = torch.tensor([[0.0, 1.0], [1.0, 0.0]], device=DEVICE).to(torch.tensor(1j).dtype)
    return σ

def sigmaz():
    σ = torch.tensor([[1.0, 0.0], [0.0, (-1.0)]], device=DEVICE).to(torch.tensor(1j).dtype)
    return σ

def site(A, k, n):
    return _linalg.kron(_linalg.kron(eye((2 ** k)), A), eye((2 ** ((n - k) - 1))))

def ising_chain(J, h, n):
    X = sigmax()
    Z2 = _linalg.kron(sigmaz(), sigmaz())
    H = ((-h) * site(X, (n - 1), n))
    for k in range(int(0), int((n - 1))):
        H = (H - (h * site(X, k, n)))
        H = (H - (J * _linalg.kron(_linalg.kron(eye((2 ** k)), Z2), eye((2 ** ((n - k) - 2))))))
    return H

def sigmam():
    σ = torch.tensor([[0.0, 0.0], [1.0, 0.0]], device=DEVICE).to(torch.tensor(1j).dtype)
    return σ

def evolve(H, ψ, t):
    U = expm((((-1j) * t) * H))
    return (U @ ψ)

def lindblad(H, L, γ, ρ):
    return (((-1j) * comm(H, ρ)) + (γ * (((L @ ρ) @ _linalg.dag(L)) - (0.5 * acomm((_linalg.dag(L) @ L), ρ)))))

# === Program ===
H = ising_chain(1.0, 0.5, 6)
E, V = eigh(H)
print(E[int(0)])
print((E[int(1)] - E[int(0)]))
ψ0 = V[:, int(0)]
C = (site(sigmaz(), 0, 6) @ site(sigmaz(), 5, 6))
print(_linalg.braket(ψ0, C, ψ0))
up = torch.tensor([1.0, 0.0], device=DEVICE).to(torch.tensor(1j).dtype)
ψ = _linalg.kron(_linalg.kron(_linalg.kron(_linalg.kron(_linalg.kron(up, up), up), up), up), up)
φ = evolve(H, ψ, 1.0)
print(_linalg.braket(φ, site(sigmaz(), 0, 6), φ))
print(torch.real(_math_tensor(_linalg.braket(φ, H, φ))))
print(decay(0.7, 2.0, 40))
print(torch.exp(_math_tensor(((-0.7) * 2.0))))