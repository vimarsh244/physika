import torch
import torch.nn as nn
import torch.optim as optim
from physika.runtime import DEVICE

from physika.runtime import print
from physika.runtime import compute_grad
from physika.runtime import phyk_tensor
from physika.runtime import phyk_stack

# === Functions ===
def single_arg_jacobian(x, m=None):
    if m is None:
        m = int(x.shape[0])
    a = x[int(0)]
    b = x[int(1)]
    return phyk_stack([(a * b), (a + b)])

def double_arg_jacobians(state, theta):
    x = state[int(0)]
    y = state[int(1)]
    α = theta[int(0)]
    β = theta[int(1)]
    γ = theta[int(2)]
    δ = theta[int(3)]
    dx = ((α * x) - ((β * x) * y))
    dy = (((δ * x) * y) - (γ * y))
    return phyk_stack([dx, dy])

def three_arg_jacobians(a, b, c, m=None, n=None, o=None):
    if m is None:
        m = int(a.shape[0])
    if n is None:
        n = int(b.shape[0])
    if o is None:
        o = int(c.shape[0])
    x1 = a[int(0)]
    x2 = b[int(0)]
    x3 = c[int(0)]
    y1 = ((x1 * x2) + x3)
    y2 = (x1 + (x2 * x3))
    return phyk_stack([y1, y2])

# === Program ===
x = phyk_tensor(torch.tensor([2.0, 3.0], device=DEVICE)).requires_grad_(True)
J = compute_grad(single_arg_jacobian, x)
print(J)
state = phyk_tensor(torch.tensor([1.0, 2.0], device=DEVICE)).requires_grad_(True)
θ = phyk_tensor(torch.tensor([1.0, 0.3, 1.3, 0.5], device=DEVICE)).requires_grad_(True)
J_state = compute_grad(lambda _dstate: double_arg_jacobians(_dstate, θ), state)
J_theta = compute_grad(lambda _dθ: double_arg_jacobians(state, _dθ), θ)
print(J_state)
print(J_theta)
a = phyk_tensor(torch.tensor([1.0, 2.0], device=DEVICE)).requires_grad_(True)
b = phyk_tensor(torch.tensor([3.0, 4.0], device=DEVICE)).requires_grad_(True)
c = phyk_tensor(torch.tensor([5.0, 6.0], device=DEVICE)).requires_grad_(True)
J_a = compute_grad(lambda _da: three_arg_jacobians(_da, b, c, 2, 2, 2), a)
J_b = compute_grad(lambda _db: three_arg_jacobians(a, _db, c, 2, 2, 2), b)
J_c = compute_grad(lambda _dc: three_arg_jacobians(a, b, _dc, 2, 2, 2), c)
print(J_a)
print(J_b)
print(J_c)