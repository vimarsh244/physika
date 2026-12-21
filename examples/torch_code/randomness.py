import torch
import torch.nn as nn
import torch.optim as optim
from physika.runtime import DEVICE

from physika.runtime import print
from physika.runtime import compute_grad
from physika.runtime import phyk_math_arg
from physika.runtime import phyk_params

# === Functions ===
def sample_normal1D(x):
    t = torch.distributions.Normal(*phyk_params(0, 1)).rsample((int(x),))
    return t

def sample_normal2D(x):
    t = torch.stack([torch.distributions.Normal(*phyk_params(μ, σ)).rsample((int(2),)) for _fi_i in range(int(x)) for i in [torch.tensor(float(_fi_i), device=DEVICE)]])
    return t

# === Program ===
m_true = 3.0
b_true = 1.0
m_hat = 2.0
b_hat = 0.0
μ = torch.tensor(2.0, device=DEVICE, requires_grad=True)
σ = torch.tensor(0.5, device=DEVICE, requires_grad=True)
n = int(100)
x = torch.distributions.Normal(*phyk_params(μ, σ)).rsample((int(n),))
y_true = ((m_true * x) + b_true)
y_pred = ((m_hat * x) + b_hat)
loss = (torch.sum(phyk_math_arg(((y_pred - y_true) ** 2))) / n)
print(loss)
grad_mu = compute_grad(loss, μ)
grad_sigma = compute_grad(loss, σ)
print(grad_mu)
print(grad_sigma)
lr = 0.01
for step in range(int(0), int(300)):
    x = torch.distributions.Normal(*phyk_params(μ, σ)).rsample((int(n),))
    y_true = ((m_true * x) + b_true)
    y_pred = ((m_hat * x) + b_hat)
    loss = (torch.sum(phyk_math_arg(((y_pred - y_true) ** 2))) / n)
    grad_mu = compute_grad(loss, μ)
    grad_sigma = compute_grad(loss, σ)
    μ = (μ - (lr * grad_mu))
    σ = (σ - (lr * grad_sigma))
print(μ)
print(σ)
x = torch.distributions.Normal(*phyk_params(μ, σ)).rsample((int(n),))
y_true = ((m_true * x) + b_true)
y_pred = ((m_hat * x) + b_hat)
loss = (torch.sum(phyk_math_arg(((y_pred - y_true) ** 2))) / n)
print(loss)
z = torch.stack([torch.distributions.Normal(*phyk_params(μ, σ)).rsample((int(2),)) for _fi_i in range(int(10)) for i in [torch.tensor(float(_fi_i), device=DEVICE)]])
print(z)
z_3d = torch.stack([torch.stack([torch.distributions.Normal(*phyk_params(μ, σ)).rsample((int(2),)) for _fi_j in range(int(5)) for j in [torch.tensor(float(_fi_j), device=DEVICE)]]) for _fi_i in range(int(10)) for i in [torch.tensor(float(_fi_i), device=DEVICE)]])
print(z_3d)
x = 3
y = sample_normal1D(x)
print(y)
y = sample_normal2D(x)
print(y)
u = torch.distributions.Normal(*phyk_params(0.0, 1.0)).rsample()
print(u)
u_vec = torch.distributions.Normal(*phyk_params(0.0, 1.0)).rsample((int(5),))
print(u_vec)
v = torch.distributions.Uniform(*phyk_params(0.0, 1.0)).rsample()
print(v)
v_vec = torch.distributions.Uniform(*phyk_params(0.0, 1.0)).rsample((int(5),))
print(v_vec)
α = 2.0
β_b = 5.0
bs = torch.distributions.Beta(*phyk_params(α, β_b)).rsample()
print(bs)
bs_vec = torch.distributions.Beta(*phyk_params(α, β_b)).rsample((int(5),))
print(bs_vec)
conc = 2.0
rate = 1.0
gs = torch.distributions.Gamma(*phyk_params(conc, rate)).rsample()
print(gs)
gs_vec = torch.distributions.Gamma(*phyk_params(conc, rate)).rsample((int(5),))
print(gs_vec)
p = 0.5
coin = torch.distributions.Bernoulli(*phyk_params(p)).sample().detach()
print(coin)
coin_vec = torch.distributions.Bernoulli(*phyk_params(p)).sample((int(10),)).detach()
print(coin_vec)