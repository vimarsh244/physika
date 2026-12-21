import torch
import torch.nn as nn
import torch.optim as optim
from physika.runtime import DEVICE

from physika.runtime import print
from physika.runtime import phyk_tensor
from physika.runtime import phyk_math_arg
from physika.runtime import phyk_params
from physika.runtime import _physika_index

# === Functions ===
def tanh(z):
    num = (torch.exp(phyk_math_arg(z)) - torch.exp(phyk_math_arg((-z))))
    denom = (torch.exp(phyk_math_arg(z)) + torch.exp(phyk_math_arg((-z))))
    res = (num / denom)
    return res

def H(J, h, spins, n):
    n = (n - 1)
    nn_bulk = torch.stack([(spins[int(i)] * spins[_physika_index((i + 1))]) for _fi_i in range(int(n)) for i in [torch.tensor(float(_fi_i), device=DEVICE)]])
    nn_sum = (torch.sum(phyk_math_arg(nn_bulk)) + (spins[_physika_index(n)] * spins[int(0)]))
    field_sum = torch.sum(phyk_math_arg(spins))
    return (((-J) * nn_sum) - (h * field_sum))

def neg_entropy_per_site(p):
    return ((p * torch.log(phyk_math_arg(p))) + ((1.0 - p) * torch.log(phyk_math_arg((1.0 - p)))))

def mean_field_reference(J, h, β, iters):
    m = 0.0
    for it in range(int(0), int(iters)):
        m = tanh((β * (((2.0 * J) * m) + h)))
    return ((1.0 + m) * 0.5)

# === Classes ===
class MeanFieldIsing(nn.Module):
    def __init__(self, logit_p):
        super().__init__()
        self.logit_p = nn.Parameter(phyk_tensor(logit_p))
        self.learnable_params = list(self.parameters())
        self.register_buffer('baseline', torch.tensor(0.0, device=DEVICE))

    def forward(self, n):
        this = self
        p = (1.0 / (1.0 + torch.exp(phyk_math_arg((-self.logit_p)))))
        _dist_b_s = torch.distributions.Bernoulli(*phyk_params(p))
        b_s = _dist_b_s.sample((int(n),)).detach()
        log_prob = _dist_b_s.log_prob(b_s)
        spins = torch.stack([((2.0 * b_s[int(i)]) - 1.0) for _fi_i in range(int(n)) for i in [torch.tensor(float(_fi_i), device=DEVICE)]])
        return (spins, log_prob)

    def loss(self, spins, log_prob, J, h, β, size):
        this = self
        n = int(spins.shape[0])
        spins = torch.as_tensor(spins, device=DEVICE).to(torch.get_default_dtype())
        log_prob = torch.as_tensor(log_prob, device=DEVICE).to(torch.get_default_dtype())
        J = torch.as_tensor(J, device=DEVICE).to(torch.get_default_dtype())
        h = torch.as_tensor(h, device=DEVICE).to(torch.get_default_dtype())
        β = torch.as_tensor(β, device=DEVICE).to(torch.get_default_dtype())
        size = torch.as_tensor(size, device=DEVICE).to(torch.get_default_dtype())
        p = (1.0 / (1.0 + torch.exp(phyk_math_arg((-self.logit_p)))))
        energy_ps = (H(J, h, spins, size) / n)
        energy_term = ((β * (energy_ps - self.baseline)) * torch.sum(phyk_math_arg(log_prob)))
        entropy_term = neg_entropy_per_site(p)
        return (energy_term + entropy_term)

    def train(self, n, n_steps, n_batch, lr, J, h, β, size):
        this = self
        lr = torch.as_tensor(lr, device=DEVICE).to(torch.get_default_dtype())
        J = torch.as_tensor(J, device=DEVICE).to(torch.get_default_dtype())
        h = torch.as_tensor(h, device=DEVICE).to(torch.get_default_dtype())
        β = torch.as_tensor(β, device=DEVICE).to(torch.get_default_dtype())
        spins_0, log_prob_0 = self(n)
        self.baseline = (H(J, h, spins_0, size) / n)
        for step in range(int(0), int(n_steps)):
            batch_loss = 0.0
            mean_energy_ps = 0.0
            for k in range(int(0), int(n_batch)):
                spins, log_prob = self(n)
                mean_energy_ps = (mean_energy_ps + ((H(J, h, spins, size) / n) / n_batch))
                batch_loss = (batch_loss + (self.loss(spins, log_prob, J, h, β, size) / n_batch))
            learnable_grads = compute_grad(batch_loss, self.learnable_params)
            self.baseline = ((0.9 * self.baseline) + (0.1 * mean_energy_ps))
            self.update(lr, learnable_grads)

    def update(self, lr, learnable_grads):
        this = self
        lr = torch.as_tensor(lr, device=DEVICE).to(torch.get_default_dtype())
        with torch.no_grad():
            self.logit_p.copy_((self.logit_p - (lr * learnable_grads[int(0)])))

# === Program ===
torch.manual_seed(int(0))
n = 20
J = 1.0
h = 0.5
β = 5.0
steps = 100
batch = 32
logit_init = 0.0
lr = 0.05
ising = MeanFieldIsing(logit_init).to(DEVICE)
p_before = (1.0 / (1.0 + torch.exp(phyk_math_arg((0.0 - ising.logit_p)))))
print(ising.train(n, steps, batch, lr, J, h, β, n))
p_after = (1.0 / (1.0 + torch.exp(phyk_math_arg((0.0 - ising.logit_p)))))
p_ref = mean_field_reference(J, h, β, 200)
print(p_before)
print(p_after)
print(p_ref)