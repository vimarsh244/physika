import torch
import torch.nn as nn
import torch.optim as optim
from physika.runtime import DEVICE

from physika.runtime import print
from physika.runtime import phyk_tensor
from physika.runtime import phyk_math_arg
from physika.runtime import phyk_stack
from physika.runtime import phyk_params

# === Functions ===
def tanh(z):
    num = (torch.exp(phyk_math_arg(z)) - torch.exp(phyk_math_arg((-z))))
    denom = (torch.exp(phyk_math_arg(z)) + torch.exp(phyk_math_arg((-z))))
    res = (num / denom)
    return res

def sigmoid(z):
    res = (1.0 / (1.0 + torch.exp(phyk_math_arg((-z)))))
    return res

def rand_array(n, m, μ):
    return torch.stack([torch.stack([(μ * torch.distributions.Normal(*phyk_params(0.0, 1.0)).rsample()) for _fi_j in range(int(m)) for j in [torch.tensor(float(_fi_j), device=DEVICE)]]) for _fi_i in range(int(n)) for i in [torch.tensor(float(_fi_i), device=DEVICE)]])

def zeros(n, m):
    return torch.stack([torch.stack([0.0 for _fi_j in range(int(m)) for j in [torch.tensor(float(_fi_j), device=DEVICE)]]) for _fi_i in range(int(n)) for i in [torch.tensor(float(_fi_i), device=DEVICE)]])

# === Classes ===
class Encoder(nn.Module):
    def __init__(self, We, be, Wμ, bμ, Wl, bl):
        super().__init__()
        self.We = nn.Parameter(phyk_tensor(We))
        self.be = nn.Parameter(phyk_tensor(be))
        self.Wμ = nn.Parameter(phyk_tensor(Wμ))
        self.bμ = nn.Parameter(phyk_tensor(bμ))
        self.Wl = nn.Parameter(phyk_tensor(Wl))
        self.bl = nn.Parameter(phyk_tensor(bl))
        self.learnable_params = list(self.parameters())

    def forward(self, x):
        this = self
        x = torch.as_tensor(x, device=DEVICE).to(torch.get_default_dtype())
        he = tanh(((x @ self.We) + self.be))
        μ = ((he @ self.Wμ) + self.bμ)
        lv = ((he @ self.Wl) + self.bl)
        return (μ, lv)

    def update_params(self, lr, learnable_grads):
        this = self
        lr = torch.as_tensor(lr, device=DEVICE).to(torch.get_default_dtype())
        with torch.no_grad():
            self.We.copy_((self.We - (lr * learnable_grads[int(0)])))
        with torch.no_grad():
            self.be.copy_((self.be - (lr * learnable_grads[int(1)])))
        with torch.no_grad():
            self.Wμ.copy_((self.Wμ - (lr * learnable_grads[int(2)])))
        with torch.no_grad():
            self.bμ.copy_((self.bμ - (lr * learnable_grads[int(3)])))
        with torch.no_grad():
            self.Wl.copy_((self.Wl - (lr * learnable_grads[int(4)])))
        with torch.no_grad():
            self.bl.copy_((self.bl - (lr * learnable_grads[int(5)])))

class Decoder(nn.Module):
    def __init__(self, Wa, ba, Wo, bo):
        super().__init__()
        self.Wa = nn.Parameter(phyk_tensor(Wa))
        self.ba = nn.Parameter(phyk_tensor(ba))
        self.Wo = nn.Parameter(phyk_tensor(Wo))
        self.bo = nn.Parameter(phyk_tensor(bo))
        self.learnable_params = list(self.parameters())

    def forward(self, z):
        this = self
        z = torch.as_tensor(z, device=DEVICE).to(torch.get_default_dtype())
        hid = tanh(((z @ self.Wa) + self.ba))
        return sigmoid(((hid @ self.Wo) + self.bo))

    def update_params(self, lr, learnable_grads):
        this = self
        lr = torch.as_tensor(lr, device=DEVICE).to(torch.get_default_dtype())
        with torch.no_grad():
            self.Wa.copy_((self.Wa - (lr * learnable_grads[int(0)])))
        with torch.no_grad():
            self.ba.copy_((self.ba - (lr * learnable_grads[int(1)])))
        with torch.no_grad():
            self.Wo.copy_((self.Wo - (lr * learnable_grads[int(2)])))
        with torch.no_grad():
            self.bo.copy_((self.bo - (lr * learnable_grads[int(3)])))

class VariationalAutoEncoder(nn.Module):
    def __init__(self, enc, dec, lat):
        super().__init__()
        self.add_module('enc', enc)
        self.add_module('dec', dec)
        self.lat = nn.Parameter(phyk_tensor(lat))
        self.learnable_params = list(self.parameters())
        self.μ = None
        self.lv = None

    def forward(self, x):
        this = self
        x = torch.as_tensor(x, device=DEVICE).to(torch.get_default_dtype())
        self.μ, self.lv = self.enc(x)
        self.μ = self.μ
        self.lv = self.lv
        ε = torch.distributions.Normal(*phyk_params(0.0, 1.0)).rsample((int(1), int(self.lat),))
        σ = torch.exp(phyk_math_arg((self.lv * 0.5)))
        z = (self.μ + (σ * ε))
        x_hat = self.dec(z)
        return x_hat

    def loss(self, target, x_hat):
        this = self
        target = torch.as_tensor(target, device=DEVICE).to(torch.get_default_dtype())
        x_hat = torch.as_tensor(x_hat, device=DEVICE).to(torch.get_default_dtype())
        kl = ((-0.5) * torch.sum(phyk_math_arg((((1.0 + self.lv) - (self.μ ** 2)) - torch.exp(phyk_math_arg(self.lv))))))
        recon = (-torch.sum(phyk_math_arg(((target * torch.log(phyk_math_arg((x_hat + 1e-07)))) + ((1.0 - target) * torch.log(phyk_math_arg(((1.0 - x_hat) + 1e-07))))))))
        return (kl + recon)

    def train(self, X, epochs, lr, images):
        this = self
        X = torch.as_tensor(X, device=DEVICE).to(torch.get_default_dtype())
        lr = torch.as_tensor(lr, device=DEVICE).to(torch.get_default_dtype())
        images = torch.as_tensor(images, device=DEVICE).to(torch.get_default_dtype())
        for epoch in range(int(0), int(epochs)):
            for i in range(int(0), int(images)):
                x = phyk_stack([X[int(i)]])
                preds = self(x)
                elbo = self.loss(x, preds)
                denc = compute_grad(elbo, self.enc.learnable_params)
                ddec = compute_grad(elbo, self.dec.learnable_params)
                self.enc.update_params(lr, denc)
                self.dec.update_params(lr, ddec)

# === Program ===
torch.manual_seed(int(42))
We = rand_array(784, 256, 0.05)
be = torch.zeros(int(1), int(256), device=DEVICE)
Wμ = rand_array(256, 20, 0.01)
bμ = torch.zeros(int(1), int(20), device=DEVICE)
Wl = rand_array(256, 20, 0.01)
bl = torch.zeros(int(1), int(20), device=DEVICE)
Wa = rand_array(20, 256, 0.2)
ba = torch.zeros(int(1), int(256), device=DEVICE)
Wo = rand_array(256, 784, 0.05)
bo = torch.zeros(int(1), int(784), device=DEVICE)
enc = Encoder(We, be, Wμ, bμ, Wl, bl)
dec = Decoder(Wa, ba, Wo, bo)
lat = 20.0
vae = VariationalAutoEncoder(enc, dec, lat)
images = 1000
X = rand_array(images, 784, 0.1)
x0 = phyk_stack([X[int(0)]])
recon_before = vae(x0)
elbo_before = vae.loss(x0, recon_before)
print(elbo_before)
epochs = 2
lr = 0.0002
print(vae.train(X, epochs, lr, images))
recon_after = vae(x0)
elbo_after = vae.loss(x0, recon_after)
print(elbo_after)