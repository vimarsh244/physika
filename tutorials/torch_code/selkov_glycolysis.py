import torch
import torch.nn as nn
import torch.optim as optim
from physika.runtime import DEVICE

from physika.runtime import print
from physika.runtime import _math_tensor
from physika.runtime import _physika_index
from physika.runtime import _loop_range
from physika.runtime import _matmul

# === Functions ===
def zero_1d_array(len):
    results = torch.stack([(i * 0) for _fi_i, i in _loop_range(0, int(len))])
    return results

def get_1d_array_length(x):
    total = 0
    temp = 0
    for i in range(len(x)):
        temp = x[int(i)]
        total = total + 1
    return total

def append(x, var):
    new_length = (len(x) + 1)
    results = zero_1d_array(new_length)
    len_x = get_1d_array_length(x)
    for i in range(int(0), int(new_length)):
        if i < len_x:
            results[int(i)] = x[int(i)]
        else:
            results[int(i)] = var
    return results

def f(state, θ):
    x = state[int(0)]
    y = state[int(1)]
    a = θ[int(0)]
    b = θ[int(1)]
    dx = (((a * y) + ((x ** 2) * y)) - x)
    dy = ((b - (a * y)) - ((x ** 2) * y))
    return torch.stack([torch.as_tensor(dx), torch.as_tensor(dy)])

def rk4_step(state, θ):
    k1 = f(state, θ)
    k2_state = (state + ((0.5 * dt) * k1))
    k2 = f(k2_state, θ)
    k3_state = (state + ((0.5 * dt) * k2))
    k3 = f(k3_state, θ)
    k4_state = (state + (dt * k3))
    k4 = f(k4_state, θ)
    return (state + ((dt / 6.0) * (((k1 + (2.0 * k2)) + (2.0 * k3)) + k4)))

def solver(θ):
    state = torch.tensor([1.0, 1.0], device=DEVICE)
    x_array = torch.tensor([1.0], device=DEVICE)
    y_array = torch.tensor([1.0], device=DEVICE)
    for i in range(int(0), int(timesteps)):
        results = rk4_step(state, θ)
        x = results[int(0)]
        y = results[int(1)]
        x_array = append(x_array, x)
        y_array = append(y_array, y)
        state = results
    return torch.stack([torch.as_tensor(x_array), torch.as_tensor(y_array)])

def adjoint_grad(θ):
    states = solver(θ)
    x_array = states[int(0)]
    y_array = states[int(1)]
    m = get_1d_array_length(x_array)
    s = torch.stack([torch.as_tensor(((x_array[_physika_index((m - 1))] - true_x[_physika_index((m - 1))]) / m)), torch.as_tensor(0.0)])
    L = zero_1d_array(2)
    for i in range(int(0), int((m - 1))):
        idx = ((m - 2) - i)
        x = x_array[_physika_index(idx)]
        y = y_array[_physika_index(idx)]
        state = torch.stack([torch.as_tensor(x), torch.as_tensor(y)])
        J_state = compute_grad(lambda _dstate: rk4_step(_dstate, θ), state)
        J_theta = compute_grad(lambda _dθ: rk4_step(state, _dθ), θ)
        L = L + _matmul(s, J_theta)
        residual = torch.stack([torch.as_tensor(((x_array[_physika_index(idx)] - true_x[_physika_index(idx)]) / m)), torch.as_tensor(0.0)])
        s = (residual + _matmul(s, J_state))
    return L

# === Program ===
dt = 0.05
timesteps = 600
true_theta = torch.tensor([0.1, 0.6], device=DEVICE)
true_results = solver(true_theta)
true_x = true_results[int(0)]
true_y = true_results[int(1)]
θ = torch.tensor([0.2, 0.45], device=DEVICE)
learning_rate = 0.01
beta1 = 0.9
beta2 = 0.999
eps_adam = 1e-08
m_adam = torch.tensor([0.0, 0.0], device=DEVICE)
v_adam = torch.tensor([0.0, 0.0], device=DEVICE)
t_adam = 0.0
epochs = 1
for i in range(int(0), int(epochs)):
    g = adjoint_grad(θ)
    t_adam = (t_adam + 1.0)
    m_adam = ((beta1 * m_adam) + ((1.0 - beta1) * g))
    v_adam = ((beta2 * v_adam) + ((1.0 - beta2) * (g * g)))
    mhat = (m_adam / (1.0 - (beta1 ** t_adam)))
    vhat = (v_adam / (1.0 - (beta2 ** t_adam)))
    θ = (θ - ((learning_rate * mhat) / (torch.sqrt(_math_tensor(vhat)) + eps_adam)))
pred_results = solver(θ)