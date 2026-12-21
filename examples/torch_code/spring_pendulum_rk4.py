import torch
import torch.nn as nn
import torch.optim as optim
from physika.runtime import DEVICE

from physika.runtime import print
from physika.runtime import simulate
from physika.runtime import phyk_tensor
from physika.runtime import phyk_math_arg
from physika.runtime import phyk_stack

# === Functions ===
def spring_pendulum(x):
    return phyk_stack([x[int(2)], x[int(3)], ((((x[int(0)] * x[int(3)]) * x[int(3)]) - (9.81 * torch.cos(phyk_math_arg(x[int(1)])))) - (50.0 * (x[int(0)] - 1.0))), (((0.0 - ((2.0 * x[int(2)]) * x[int(3)])) - (9.81 * torch.sin(phyk_math_arg(x[int(1)])))) / x[int(0)])])

# === Classes ===
class RK4(nn.Module):
    def __init__(self, dt):
        super().__init__()
        self.dt = nn.Parameter(phyk_tensor(dt))
        self.learnable_params = list(self.parameters())

    def forward(self, x):
        this = self
        x = torch.as_tensor(x, device=DEVICE).to(torch.get_default_dtype())
        k1 = spring_pendulum(x)
        k2 = spring_pendulum((x + ((0.5 * self.dt) * k1)))
        k3 = spring_pendulum((x + ((0.5 * self.dt) * k2)))
        k4 = spring_pendulum((x + (self.dt * k3)))
        x = (x + ((self.dt / 6.0) * (((k1 + (2.0 * k2)) + (2.0 * k3)) + k4)))
        return x

# === Program ===
dt = 0.01
solver = RK4(dt)
print(solver(torch.tensor([1.2, 0.3, 0.0, 0.0], device=DEVICE)))
print(solver(torch.tensor([1.3, 0.8, 0.0, 0.0], device=DEVICE)))
step = RK4(dt)
simulate(step, torch.tensor([1.2, 0.3, 0.0, 0.0], device=DEVICE), 500, dt)