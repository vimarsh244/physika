import torch
import torch.nn as nn
import torch.optim as optim
from physika.runtime import DEVICE

from physika.runtime import print
from physika.runtime import compute_grad
from physika.runtime import phyk_tensor
from physika.runtime import phyk_math_arg
from physika.runtime import phyk_stack

# === Functions ===
def magnitude(z):
    return torch.abs(phyk_math_arg(z))

def f(x):
    return torch.abs(phyk_math_arg((x ** 2)))

# === Classes ===
class A(nn.Module):
    def __init__(self, x):
        super().__init__()
        self.x = nn.Parameter(phyk_tensor(x))
        self.learnable_params = list(self.parameters())

    def f(self, y):
        this = self
        y = torch.as_tensor(y, device=DEVICE).to(torch.get_default_dtype())
        return torch.abs(phyk_math_arg((self.x ** y)))

    def forward(self, y):
        this = self
        y = torch.as_tensor(y, device=DEVICE).to(torch.get_default_dtype())
        f_value = self.f(y)
        return compute_grad(f_value, self.x)

# === Program ===
x = torch.tensor((3 + 1j), dtype=torch.tensor(1j).dtype, device=DEVICE)
y = torch.tensor((5 + 3j), dtype=torch.tensor(1j).dtype, device=DEVICE)
print(x)
print(y)
complex_add = torch.tensor((x + y), dtype=torch.tensor(1j).dtype, device=DEVICE)
print(complex_add)
print((x - y))
complex_mul = torch.tensor((x * y), dtype=torch.tensor(1j).dtype, device=DEVICE)
print(complex_mul)
print(magnitude(x))
array_imag = torch.tensor([1j, 2j, 3j], dtype=torch.tensor(1j).dtype, device=DEVICE)
array_complex = phyk_stack([(1 + 9j), (7 + 2j), (3 + 5j)], dtype=torch.tensor(1j).dtype)
nested_complex = torch.tensor([[(1 + 2j), (3 + 4j)], [(4 + 9j), (7 + 2j)]], dtype=torch.tensor(1j).dtype, device=DEVICE)
print(array_imag)
print(array_complex)
print(nested_complex)
scalar_x = torch.tensor((1 + 3j), dtype=torch.tensor(1j).dtype, device=DEVICE)
scalar_grad = compute_grad(f, scalar_x)
print(scalar_grad)
z = phyk_tensor(phyk_stack([(1 + 2j), (3 + 1j)], dtype=torch.tensor(1j).dtype)).requires_grad_(True)
loss = torch.sum(phyk_math_arg((torch.abs(phyk_math_arg(z)) * torch.abs(phyk_math_arg(z)))))
tensor_grad = compute_grad(loss, z)
print(tensor_grad)
objA = A((1 + 2j)).to(DEVICE)
class_grad = objA(2)
print(class_grad)