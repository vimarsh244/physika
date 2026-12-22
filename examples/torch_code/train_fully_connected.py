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
    total, temp = 0, 0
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

def get_3d_array_depth(x):
    depth = get_1d_array_length(X)
    return depth

def sigma(x):
    rows = get_2d_array_num_rows(x)
    cols = get_1d_array_length(x[int(0)])
    results = zero_2d_array(rows, cols)
    for i in range(int(0), int(rows)):
        for j in range(int(0), int(cols)):
            results[int(i), int(j)] = (1.0 / (1.0 + torch.exp(phyk_math_arg((0.0 - x[int(i), int(j)])))))
    return results

# === Classes ===
class FullyConnectedNetwork(nn.Module):
    def __init__(self, W, B, w, b):
        super().__init__()
        self.W = nn.Parameter(phyk_array(W))
        self.B = nn.Parameter(phyk_array(B))
        self.w = nn.Parameter(phyk_array(w))
        self.b = nn.Parameter(phyk_real(b))
        self.learnable_params = list(self.parameters())

    def forward(self, x):
        this = self
        x = phyk_array(x)
        for k in range(int(0), int(2)):
            x = sigma((phyk_matmul(self.W[int(k)], x) + self.B[int(k)]))
        results = (phyk_matmul(self.w, x) + self.b)
        return results[int(0), int(0)]

    def loss(self, y, target):
        this = self
        y = phyk_real(y)
        target = phyk_real(target)
        return ((y - target) ** 2.0)

    def train(self, X, y, epochs, lr):
        this = self
        X = phyk_array(X)
        y = phyk_array(y)
        lr = phyk_real(lr)
        len_dataset = get_3d_array_depth(X)
        last_loss = 0
        for i in range(int(0), int(epochs)):
            epoch_loss = 0
            for j in range(int(0), int(len_dataset)):
                pred = self(X[int(j)])
                current_loss = self.loss(pred, y[int(j)])
                epoch_loss = (epoch_loss + current_loss)
                learnable_grads = compute_grad(current_loss, self.learnable_params)
                self.update_params(lr, learnable_grads)
            last_loss = (epoch_loss / len_dataset)
        return last_loss

    def evaluate(self, X, y):
        this = self
        X = phyk_array(X)
        y = phyk_array(y)
        x = 1.5
        len_dataset = get_3d_array_depth(X)
        total_loss = 0
        for j in range(int(0), int(len_dataset)):
            pred = self(X[int(j)])
            current_loss = self.loss(pred, y[int(j)])
            total_loss = (total_loss + current_loss)
        return (total_loss / len_dataset)

    def update_params(self, lr, learnable_grads):
        this = self
        lr = phyk_real(lr)
        for idx in range(len(learnable_grads)):
            with torch.no_grad():
                self.learnable_params[int(idx)].copy_((self.learnable_params[int(idx)] - (lr * learnable_grads[int(idx)])))

# === Program ===
X = torch.tensor([[[1.0], [0.0], [0.0]], [[0.0], [1.0], [0.0]], [[0.0], [0.0], [1.0]], [[1.0], [1.0], [1.0]]], device=DEVICE)
y = torch.tensor([0.2, 0.4, 0.6, 0.9], device=DEVICE)
W = torch.tensor([[[0.1, 0.2, 0.3], [0.4, 0.5, 0.6], [0.7, 0.8, 0.9]], [[0.2, 0.3, 0.4], [0.5, 0.6, 0.7], [0.8, 0.9, 0.1]]], device=DEVICE)
B = torch.tensor([[[0.1], [0.2], [0.3]], [[0.1], [0.2], [0.3]]], device=DEVICE)
w = torch.tensor([[0.5, 0.5, 0.5]], device=DEVICE)
b = 0.1
net = FullyConnectedNetwork(W, B, w, b)
loss_before = net.evaluate(X, y)
print(loss_before)
epochs = 1000
lr = 0.1
net_trained = net.train(X, y, epochs, lr)
print(net_trained)
loss_after = net.evaluate(X, y)
print(loss_after)
print(net(torch.tensor([1.0, 0.0, 0.0], device=DEVICE)))
print(net(torch.tensor([0.0, 1.0, 0.0], device=DEVICE)))
print(net(torch.tensor([0.0, 0.0, 1.0], device=DEVICE)))
print(net(torch.tensor([1.0, 1.0, 1.0], device=DEVICE)))