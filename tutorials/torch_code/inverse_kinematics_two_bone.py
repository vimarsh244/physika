import torch
import torch.nn as nn
import torch.optim as optim
from physika.runtime import DEVICE

from physika.runtime import print
from physika.runtime import _math_tensor
from physika.runtime import atan2
from physika.runtime import compute_grad
from physika.runtime import _physika_index
from physika.runtime import _matmul

# === Functions ===
def hand(θ, l, n):
    x, y, φ = 0.0, 0.0, 0.0
    for i in range(int(0), int(n)):
        φ = (φ + θ[int(i)])
        x = (x + (l[int(i)] * torch.cos(_math_tensor(φ))))
        y = (y + (l[int(i)] * torch.sin(_math_tensor(φ))))
    return torch.stack([torch.as_tensor(x), torch.as_tensor(y)])

def L(θ, l, n, target):
    d = (hand(θ, l, n) - target)
    return torch.sum(_math_tensor((d * d)))

def clip_reach(t, reach):
    dist = torch.sqrt(_math_tensor(torch.sum(_math_tensor((t * t)))))
    return torch.where(torch.as_tensor(dist > reach), (t * (reach / dist)), t)

def closed_form(t, l1, l2):
    r2 = ((t[int(0)] * t[int(0)]) + (t[int(1)] * t[int(1)]))
    ca = ((((l1 * l1) + r2) - (l2 * l2)) / ((2.0 * l1) * torch.sqrt(_math_tensor(r2))))
    cb = ((((l1 * l1) + (l2 * l2)) - r2) / ((2.0 * l1) * l2))
    a = atan2(torch.sqrt(_math_tensor(torch.abs(_math_tensor((1.0 - (ca * ca)))))), ca)
    b = atan2(torch.sqrt(_math_tensor(torch.abs(_math_tensor((1.0 - (cb * cb)))))), cb)
    ψ = atan2(t[int(1)], t[int(0)])
    return torch.stack([torch.as_tensor((ψ - a)), torch.as_tensor((π - b))])

def make_obs(angs, l_true):
    p = int(angs.shape[0])
    m = int(l_true.shape[0])
    obs = torch.zeros(int(p), int(2), device=DEVICE)
    for k in range(int(0), int(p)):
        obs[int(k)] = hand(angs[int(k)], l_true, m)
    return obs

def fit_loss(guess, angs, obs):
    m = int(guess.shape[0])
    p = int(angs.shape[0])
    total = 0.0
    for k in range(int(0), int(p)):
        d = (hand(angs[int(k)], guess, m) - obs[int(k)])
        total = (total + torch.sum(_math_tensor((d * d))))
    return total

# === Program ===
l = torch.tensor([4.0, 4.0], device=DEVICE)
n_bones = 2
reach = torch.sum(_math_tensor(l))
target = torch.tensor([5.0, 5.0], device=DEVICE)
θ = torch.as_tensor(torch.tensor([0.1, 0.5], device=DEVICE)).requires_grad_(True).to(DEVICE)
η = 0.005
steps = 1000
J = compute_grad(lambda _dθ: hand(_dθ, l, n_bones), θ)
print(print(J))
d = (hand(θ, l, n_bones) - target)
print(print(compute_grad(lambda _dθ: L(_dθ, l, n_bones, target), θ)))
print(print((2.0 * _matmul(d, J))))
history = torch.zeros(int(steps), int(n_bones), device=DEVICE)
gradients = torch.zeros(int(steps), int(n_bones), device=DEVICE)
for i in range(int(0), int(steps)):
    history[_physika_index(i)] = θ
    g = compute_grad(lambda _dθ: L(_dθ, l, n_bones, target), θ)
    gradients[_physika_index(i)] = g
    θ = (θ - (η * g))
print(print(θ))
print(print(hand(θ, l, n_bones)))
print(print(target))
print(print(L(θ, l, n_bones, target)))
π = 3.141592653589793
goal = clip_reach(target, reach)
exact = closed_form(goal, l[int(0)], l[int(1)])
print(print(exact))
print(print(hand(exact, l, n_bones)))
n_obs = 4
angs = torch.tensor([[0.2, 0.6], [0.9, (-0.4)], [1.4, 0.8], [2.0, (-0.7)]], device=DEVICE)
obs = make_obs(angs, l)
l_fit = torch.as_tensor(torch.tensor([3.0, 5.0], device=DEVICE)).requires_grad_(True).to(DEVICE)
η_l = 0.02
length_steps = 500
for s in range(int(0), int(length_steps)):
    g_fit = compute_grad(lambda _dl_fit: fit_loss(_dl_fit, angs, obs), l_fit)
    l_fit = (l_fit - (η_l * g_fit))
print(print(l_fit))