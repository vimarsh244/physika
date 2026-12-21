import torch
import torch.nn as nn
import torch.optim as optim
from physika.runtime import DEVICE

from physika.runtime import print
from physika.runtime import compute_grad
from physika.runtime import phyk_math_arg
from physika.runtime import phyk_stack

# === Functions ===
def torch_funcs_with_scalar_R(x):
    result_sin = torch.sin(phyk_math_arg(x))
    result_cos = torch.cos(phyk_math_arg(x))
    result_exp = torch.exp(phyk_math_arg(x))
    result_sqrt = torch.sqrt(phyk_math_arg(x))
    result_log = torch.log(phyk_math_arg(x))
    result_abs = torch.abs(phyk_math_arg(x))
    return phyk_stack([result_sin, result_cos, result_exp, result_sqrt, result_log, result_abs])

def check_diff_torch_funcs(x):
    results = compute_grad(torch_funcs_with_scalar_R, x)
    return results

def f(x):
    if x > 0:
        return torch.cos(phyk_math_arg(x))
    else:
        return torch.sin(phyk_math_arg(x))

# === Program ===
x = 1.0
print(torch_funcs_with_scalar_R(x))
print(check_diff_torch_funcs(5.0))
x_matrix = torch.tensor([[1, (-1), 0], [(-1), 0, 0], [0, 0, 0]], device=DEVICE)
rolled_neg = torch.roll(x_matrix, (-1))
rolled_pos = torch.roll(x_matrix, 1)
print(rolled_neg)
print(rolled_pos)
x0 = torch.tensor((-1.5), device=DEVICE, requires_grad=True)
print(f(x0))
print(compute_grad(lambda _dx0: f(_dx0), x0))
x1 = torch.tensor((-0.5), device=DEVICE, requires_grad=True)
print(f(x1))
print(compute_grad(lambda _dx1: f(_dx1), x1))
x2 = torch.tensor(0.5, device=DEVICE, requires_grad=True)
print(f(x2))
print(compute_grad(lambda _dx2: f(_dx2), x2))
x3 = torch.tensor(1.5, device=DEVICE, requires_grad=True)
print(f(x3))
print(compute_grad(lambda _dx3: f(_dx3), x3))
x4 = torch.tensor(3.14, device=DEVICE, requires_grad=True)
print(f(x4))
print(compute_grad(lambda _dx4: f(_dx4), x4))