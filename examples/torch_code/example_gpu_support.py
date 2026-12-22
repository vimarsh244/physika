import torch
import torch.nn as nn
import torch.optim as optim
from physika.runtime import DEVICE

from physika.runtime import print
from physika.runtime import phyk_tensor
from physika.runtime import phyk_math_arg
from physika.runtime import phyk_stack
from physika.runtime import phyk_range
from physika.runtime import phyk_matmul

# === Classes ===
class MatrixMultiply(nn.Module):
    def __init__(self, x):
        super().__init__()
        self.x = nn.Parameter(phyk_tensor(x))
        self.learnable_params = list(self.parameters())

    def forward(self, A, B):
        this = self
        A = torch.as_tensor(A, device=DEVICE).to(torch.get_default_dtype())
        B = torch.as_tensor(B, device=DEVICE).to(torch.get_default_dtype())
        return phyk_matmul(A, B)

# === Program ===
x_tensor = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0], device=DEVICE)
n_values = 10
x_matrix = phyk_stack([phyk_stack([(i * 1) for _fi_j in range(int(n_values))]) for _fi_i, i in phyk_range(0, int(n_values))])
for i in range(int(0), int(100)):
    x_matrix = torch.sin(phyk_math_arg(x_matrix))
    x_matrix = torch.exp(phyk_math_arg(x_matrix))
    x_matrix = torch.log(phyk_math_arg(x_matrix))
n_values = 10
A = phyk_stack([phyk_stack([(i * 1) for _fi_j in range(int(n_values))]) for _fi_i, i in phyk_range(0, int(n_values))])
B = phyk_stack([phyk_stack([(i * 1) for _fi_j in range(int(n_values))]) for _fi_i, i in phyk_range(0, int(n_values))])
obj = MatrixMultiply(1.0).to(DEVICE)
results = obj(A, B)