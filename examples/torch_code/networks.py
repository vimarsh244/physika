import torch
import torch.nn as nn
import torch.optim as optim
from physika.runtime import DEVICE

from physika.runtime import print
from physika.runtime import phyk_math_arg
from physika.runtime import phyk_stack
from physika.runtime import phyk_real
from physika.runtime import phyk_array
from physika.runtime import phyk_range
from physika.runtime import phyk_matmul

# === Functions ===
def get_1d_array_length(x):
    total = 0
    temp = 0
    for i in range(len(x)):
        temp = x[int(i)]
        total = total + 1
    return total

def get_2d_array_num_rows(x):
    total = 0
    temp = 0
    for i in range(len(x)):
        temp = x[int(i)]
        total = total + 1
    return total

def zero_2d_array(rows, cols):
    results = phyk_stack([phyk_stack([(j * 0) for _fi_j, j in phyk_range(0, int(cols))]) for _fi_i in range(int(rows))])
    return results

def σ(x):
    rows = get_2d_array_num_rows(x)
    cols = get_1d_array_length(x[int(0)])
    results = zero_2d_array(rows, cols)
    for i in range(int(0), int(rows)):
        for j in range(int(0), int(cols)):
            results[int(i), int(j)] = (1.0 / (1.0 + torch.exp(phyk_math_arg(x[int(i), int(j)]))))
    return results

# === Classes ===
class OneLayerNet(nn.Module):
    def __init__(self, W0, b0, W1, b1):
        super().__init__()
        self.W0 = nn.Parameter(phyk_array(W0))
        self.b0 = nn.Parameter(phyk_array(b0))
        self.W1 = nn.Parameter(phyk_array(W1))
        self.b1 = nn.Parameter(phyk_real(b1))
        self.learnable_params = list(self.parameters())

    def forward(self, x):
        this = self
        x = phyk_array(x)
        return (phyk_matmul(self.W1, σ((phyk_matmul(self.W0, x) + self.b0))) + self.b1)

    def loss(self, y, target):
        this = self
        y = phyk_real(y)
        target = phyk_real(target)
        return ((y - target) ** 2.0)

class FullyConnectedNetwork(nn.Module):
    def __init__(self, W, B, w, b, n):
        super().__init__()
        self.W = nn.Parameter(phyk_array(W))
        self.B = nn.Parameter(phyk_array(B))
        self.w = nn.Parameter(phyk_array(w))
        self.b = nn.Parameter(phyk_real(b))
        self.n = int(n)
        self.learnable_params = list(self.parameters())

    def forward(self, x):
        this = self
        x = phyk_array(x)
        for k in range(len(self.W)):
            x = σ((phyk_matmul(self.W[int(k)], x) + self.B[int(k)]))
        return (phyk_matmul(self.w, x) + self.b)

    def loss(self, y, target):
        this = self
        y = phyk_real(y)
        target = phyk_real(target)
        return ((y - target) ** 2.0)

# === Program ===
W0 = torch.tensor([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]], device=DEVICE)
c0 = torch.tensor([[0.1], [0.2]], device=DEVICE)
w1 = torch.tensor([[0.7, 0.8]], device=DEVICE)
b1 = 0.3
net1 = OneLayerNet(W0, c0, w1, b1)
x = torch.tensor([[1.0], [2.0], [3.0]], device=DEVICE)
print(net1(x))
W = torch.tensor([[[0.1, 0.2, 0.3], [0.4, 0.5, 0.6], [0.7, 0.8, 0.9]], [[0.2, 0.3, 0.4], [0.5, 0.6, 0.7], [0.8, 0.9, 0.1]]], device=DEVICE)
B = torch.tensor([[[0.1], [0.2], [0.3]], [[0.1], [0.2], [0.3]]], device=DEVICE)
w = torch.tensor([[0.5, 0.5, 0.5]], device=DEVICE)
b = 0.1
net2 = FullyConnectedNetwork(W, B, w, b, 2)
print(net2(torch.tensor([[1.0], [2.0], [3.0]], device=DEVICE)))
print(net2(torch.tensor([[0.0], [0.0], [0.0]], device=DEVICE)))
print(net2(torch.tensor([[1.0], [1.0], [1.0]], device=DEVICE)))