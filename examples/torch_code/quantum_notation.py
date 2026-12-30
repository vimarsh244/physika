import torch
import torch.nn as nn
import torch.optim as optim
from physika.runtime import DEVICE

from physika.runtime import print
from physika.runtime import _math_tensor
from physika.linalg import comm, expm, eye, ptrace, entropy
from physika import linalg as _linalg

# === Functions ===
def flip_probability(Ω, t):
    H = ((0.5 * Ω) * σx)
    U = expm((((-1j) * t) * H))
    ψ = (U @ up)
    return (torch.abs(_math_tensor(_linalg.inner(down, ψ))) ** 2)

# === Program ===
σx = torch.tensor([[0.0, 1.0], [1.0, 0.0]], device=DEVICE).to(torch.tensor(1j).dtype)
σy = torch.tensor([[0.0, (-1j)], [1j, 0.0]], dtype=torch.tensor(1j).dtype)
σz = torch.tensor([[1.0, 0.0], [0.0, (-1.0)]], device=DEVICE).to(torch.tensor(1j).dtype)
up = torch.tensor([1.0, 0.0], device=DEVICE).to(torch.tensor(1j).dtype)
down = torch.tensor([0.0, 1.0], device=DEVICE).to(torch.tensor(1j).dtype)
print(comm(σx, σy))
bell = ((_linalg.kron(up, up) + _linalg.kron(down, down)) / torch.sqrt(_math_tensor(2.0)))
print(_linalg.braket(bell, _linalg.kron(σz, eye(2)), bell))
print(_linalg.braket(bell, _linalg.kron(σz, σz), bell))
ρ = _linalg.outer(bell, bell)
print(entropy(ptrace(ρ, torch.tensor([2, 2], device=DEVICE), 0)))
print(flip_probability(2.0, 0.5))
print((torch.sin(_math_tensor(0.5)) ** 2))