import torch
import torch.nn as nn
import torch.optim as optim
from physika.runtime import DEVICE

from physika.runtime import print

# === Functions ===
def fft_core(x, sign):
    n_pts = len(x)
    n_stages = ((torch.log(n_pts if isinstance(n_pts, torch.Tensor) else torch.tensor(float(n_pts))) / torch.log(2 if isinstance(2, torch.Tensor) else torch.tensor(float(2)))) + 0.5)
    X = torch.stack([x for _fi_o in range(int(1)) for o in [torch.tensor(float(_fi_o), device=DEVICE)]])
    k = torch.stack([torch.stack([((0.0 * o) + 0j) for _fi_p in range(int(1)) for p in [torch.tensor(float(_fi_p), device=DEVICE)]]) for _fi_o in range(int(1)) for o in [torch.tensor(float(_fi_o), device=DEVICE)]])
    for stage in range(int(0), int(n_stages)):
        rows = len(X)
        cols = len(X[int(0)])
        h = (cols / 2)
        E = X[:, int(0):int(h)]
        O = X[:, int(h):int(cols)]
        ones_row = ((0.0 * X[int(0):int(1), int(0):int(h)]) + 1.0)
        ω = torch.exp(((((sign * 1j) * π) * (k @ ones_row)) / rows) if isinstance(((((sign * 1j) * π) * (k @ ones_row)) / rows), torch.Tensor) else torch.tensor(float(((((sign * 1j) * π) * (k @ ones_row)) / rows))))
        X = torch.cat([(E + (ω * O)), (E - (ω * O))])
        k = torch.cat([k, (k + rows)])
    return X[:, int(0)]

def ct_fft(x, n=None):
    if n is None:
        n = int(x.shape[0])
    return fft_core(x, (-1.0))

def ct_ifft(X):
    return (fft_core(X, 1.0) / len(X))

def dft(x):
    s = len(x)
    return torch.stack([torch.sum(torch.stack([(x[int(j)] * torch.exp((((((-2j) * π) * k) * j) / s) if isinstance((((((-2j) * π) * k) * j) / s), torch.Tensor) else torch.tensor(float((((((-2j) * π) * k) * j) / s))))) for _fi_j in range(int(s)) for j in [torch.tensor(float(_fi_j), device=DEVICE)]]) if isinstance(torch.stack([(x[int(j)] * torch.exp((((((-2j) * π) * k) * j) / s) if isinstance((((((-2j) * π) * k) * j) / s), torch.Tensor) else torch.tensor(float((((((-2j) * π) * k) * j) / s))))) for _fi_j in range(int(s)) for j in [torch.tensor(float(_fi_j), device=DEVICE)]]), torch.Tensor) else torch.tensor(float(torch.stack([(x[int(j)] * torch.exp((((((-2j) * π) * k) * j) / s) if isinstance((((((-2j) * π) * k) * j) / s), torch.Tensor) else torch.tensor(float((((((-2j) * π) * k) * j) / s))))) for _fi_j in range(int(s)) for j in [torch.tensor(float(_fi_j), device=DEVICE)]])))) for _fi_k in range(int(s)) for k in [torch.tensor(float(_fi_k), device=DEVICE)]])

def pad(u):
    u_c = (u + 0j)
    return torch.cat([u_c, (0.0 * u_c)])

def fft_conv(u_hat, K_hat, L):
    y_full = torch.real(ct_ifft((u_hat * K_hat)) if isinstance(ct_ifft((u_hat * K_hat)), torch.Tensor) else torch.tensor(float(ct_ifft((u_hat * K_hat)))))
    return y_full[int(0):int(L)]

def causal_conv(u, K):
    L = len(u)
    return fft_conv(ct_fft(pad(u)), ct_fft(pad(K)), L)

def oscillator(f):
    L = len(f)
    h = (Δt / 4)
    x = 0.0
    v = 0.0
    out = (0.0 * f)
    for k in range(int(0), int(L)):
        F = ((ω0 ** 2) * f[int(k)])
        for r in range(int(0), int(4)):
            k1x = v
            k1v = ((F - ((2 * γ) * v)) - ((ω0 ** 2) * x))
            k2x = (v + ((0.5 * h) * k1v))
            k2v = ((F - ((2 * γ) * k2x)) - ((ω0 ** 2) * (x + ((0.5 * h) * k1x))))
            k3x = (v + ((0.5 * h) * k2v))
            k3v = ((F - ((2 * γ) * k3x)) - ((ω0 ** 2) * (x + ((0.5 * h) * k2x))))
            k4x = (v + (h * k3v))
            k4v = ((F - ((2 * γ) * k4x)) - ((ω0 ** 2) * (x + (h * k3x))))
            x = (x + ((h / 6) * (((k1x + (2 * k2x)) + (2 * k3x)) + k4x)))
            v = (v + ((h / 6) * (((k1v + (2 * k2v)) + (2 * k3v)) + k4v)))
        out[int(k)] = x
    return out

# === Classes ===
class S4D(nn.Module):
    def __init__(self, log_A_re, A_im, C_re, C_im, D, dt):
        super().__init__()
        self.log_A_re = nn.Parameter(torch.as_tensor(log_A_re))
        self.A_im = nn.Parameter(torch.as_tensor(A_im))
        self.C_re = nn.Parameter(torch.as_tensor(C_re))
        self.C_im = nn.Parameter(torch.as_tensor(C_im))
        self.D = nn.Parameter(torch.as_tensor(D))
        self.dt = nn.Parameter(torch.as_tensor(dt))
        self.learnable_params = list(self.parameters())

    def poles(self):
        this = self
        return ((-torch.exp(self.log_A_re if isinstance(self.log_A_re, torch.Tensor) else torch.tensor(float(self.log_A_re)))) + (1j * self.A_im))

    def residues(self):
        this = self
        return (self.C_re + (1j * self.C_im))

    def kernel(self, L):
        this = self
        A = self.poles()
        C = self.residues()
        dA = torch.exp((self.dt * A) if isinstance((self.dt * A), torch.Tensor) else torch.tensor(float((self.dt * A))))
        dB = ((dA - 1.0) / A)
        steps = torch.stack([torch.stack([(l + (0j * o)) for _fi_o in range(int(1)) for o in [torch.tensor(float(_fi_o), device=DEVICE)]]) for _fi_l in range(int(L)) for l in [torch.tensor(float(_fi_l), device=DEVICE)]])
        dtA = torch.stack([(self.dt * A) for _fi_o in range(int(1)) for o in [torch.tensor(float(_fi_o), device=DEVICE)]])
        V = torch.exp((steps @ dtA) if isinstance((steps @ dtA), torch.Tensor) else torch.tensor(float((steps @ dtA))))
        n_modes = len(A)
        w = torch.stack([torch.stack([(C[int(n)] * dB[int(n)]) for _fi_o in range(int(1)) for o in [torch.tensor(float(_fi_o), device=DEVICE)]]) for _fi_n in range(int(n_modes)) for n in [torch.tensor(float(_fi_n), device=DEVICE)]])
        Kc = (V @ w)
        K = (2.0 * torch.real(Kc[:, int(0)] if isinstance(Kc[:, int(0)], torch.Tensor) else torch.tensor(float(Kc[:, int(0)]))))
        return K

    def forward(self, u):
        this = self
        u = torch.as_tensor(u, device=DEVICE).float()
        L = len(u)
        K = self.kernel(L)
        return (causal_conv(u, K) + (self.D * u))

    def recurrent(self, u):
        this = self
        u = torch.as_tensor(u, device=DEVICE).float()
        L = len(u)
        A = self.poles()
        C = self.residues()
        dA = torch.exp((self.dt * A) if isinstance((self.dt * A), torch.Tensor) else torch.tensor(float((self.dt * A))))
        dB = ((dA - 1.0) / A)
        x = (0.0 * dA)
        y = (0.0 * u)
        for k in range(int(0), int(L)):
            x = ((dA * x) + (dB * u[int(k)]))
            y[int(k)] = ((2.0 * torch.real(torch.sum((C * x) if isinstance((C * x), torch.Tensor) else torch.tensor(float((C * x)))) if isinstance(torch.sum((C * x) if isinstance((C * x), torch.Tensor) else torch.tensor(float((C * x)))), torch.Tensor) else torch.tensor(float(torch.sum((C * x) if isinstance((C * x), torch.Tensor) else torch.tensor(float((C * x)))))))) + (self.D * u[int(k)]))
        return y

    def loss(self, pred, target):
        this = self
        pred = torch.as_tensor(pred, device=DEVICE).float()
        target = torch.as_tensor(target, device=DEVICE).float()
        return torch.mean(((pred - target) ** 2) if isinstance(((pred - target) ** 2), torch.Tensor) else torch.tensor(float(((pred - target) ** 2))))

    def train(self, U, Y, epochs, lr):
        this = self
        U = torch.as_tensor(U, device=DEVICE).float()
        Y = torch.as_tensor(Y, device=DEVICE).float()
        lr = torch.as_tensor(lr, device=DEVICE).float()
        n_seq = len(U)
        L = len(U[int(0)])
        U_hat = torch.stack([ct_fft(pad(U[int(j)])) for _fi_j in range(int(n_seq)) for j in [torch.tensor(float(_fi_j), device=DEVICE)]])
        last_loss = 0.0
        for e in range(int(0), int(epochs)):
            K_hat = ct_fft(pad(self.kernel(L)))
            total = 0.0
            for j in range(int(0), int(n_seq)):
                pred = (fft_conv(U_hat[int(j)], K_hat, L) + (self.D * U[int(j)]))
                total = (total + self.loss(pred, Y[int(j)]))
            total = (total / n_seq)
            grads = compute_grad(total, self.learnable_params)
            self.update_params(lr, grads)
            last_loss = total
        return last_loss

    def update_params(self, lr, g):
        this = self
        lr = torch.as_tensor(lr, device=DEVICE).float()
        with torch.no_grad():
            self.log_A_re.copy_((self.log_A_re - (lr * g[int(0)])))
        with torch.no_grad():
            self.A_im.copy_((self.A_im - (lr * g[int(1)])))
        with torch.no_grad():
            self.C_re.copy_((self.C_re - (lr * g[int(2)])))
        with torch.no_grad():
            self.C_im.copy_((self.C_im - (lr * g[int(3)])))
        with torch.no_grad():
            self.D.copy_((self.D - (lr * g[int(4)])))

# === Program ===
π = 3.141592653589793
torch.manual_seed(int(0))
x_chk = (torch.tensor([1, 2, 0, (-1), 3, 0.5, 2, 1], device=DEVICE) + 0j)
print(max(torch.abs((ct_fft(x_chk) - dft(x_chk)) if isinstance((ct_fft(x_chk) - dft(x_chk)), torch.Tensor) else torch.tensor(float((ct_fft(x_chk) - dft(x_chk)))))))
print(max(torch.abs((ct_ifft(ct_fft(x_chk)) - x_chk) if isinstance((ct_ifft(ct_fft(x_chk)) - x_chk), torch.Tensor) else torch.tensor(float((ct_ifft(ct_fft(x_chk)) - x_chk))))))
ω0 = 2.0
γ = 0.3
Δt = 0.1
n_seq = 8
seq_len = 128
U = torch.stack([torch.stack([torch.distributions.Normal(0, 1).rsample() for _fi_j in range(int(seq_len)) for j in [torch.tensor(float(_fi_j), device=DEVICE)]]) for _fi_i in range(int(n_seq)) for i in [torch.tensor(float(_fi_i), device=DEVICE)]])
Y = torch.stack([oscillator(U[int(i)]) for _fi_i in range(int(n_seq)) for i in [torch.tensor(float(_fi_i), device=DEVICE)]])
s_dim = 4
log_A_re = torch.stack([((0.0 * n) + torch.log(0.5 if isinstance(0.5, torch.Tensor) else torch.tensor(float(0.5)))) for _fi_n in range(int(s_dim)) for n in [torch.tensor(float(_fi_n), device=DEVICE)]])
A_im = torch.stack([(π * n) for _fi_n in range(int(s_dim)) for n in [torch.tensor(float(_fi_n), device=DEVICE)]])
C_re = torch.stack([((0.0 * n) + 0.1) for _fi_n in range(int(s_dim)) for n in [torch.tensor(float(_fi_n), device=DEVICE)]])
C_im = torch.stack([(0.0 * n) for _fi_n in range(int(s_dim)) for n in [torch.tensor(float(_fi_n), device=DEVICE)]])
ssm = S4D(log_A_re, A_im, C_re, C_im, 0.0, Δt).to(DEVICE)
y_conv = ssm(U[int(0)])
y_rec = ssm.recurrent(U[int(0)])
print(max(torch.abs((y_conv - y_rec) if isinstance((y_conv - y_rec), torch.Tensor) else torch.tensor(float((y_conv - y_rec))))))
loss_before = ssm.loss(y_conv, Y[int(0)])
print(loss_before)
epochs = 400
lr = 0.5
final_loss = ssm.train(U, Y, epochs, lr)
print(final_loss)
ω_d = torch.sqrt(((ω0 ** 2) - (γ ** 2)) if isinstance(((ω0 ** 2) - (γ ** 2)), torch.Tensor) else torch.tensor(float(((ω0 ** 2) - (γ ** 2)))))
true_pole = ((-γ) + (1j * ω_d))
print(true_pole)
true_residue = ((ω0 ** 2) / (2 * ω_d))
print(true_residue)
learned_poles = ssm.poles()
print(learned_poles)
learned_residues = torch.abs(ssm.residues() if isinstance(ssm.residues(), torch.Tensor) else torch.tensor(float(ssm.residues())))
print(learned_residues)
f_test = torch.stack([torch.sin((0.15 * ((k * Δt) ** 2)) if isinstance((0.15 * ((k * Δt) ** 2)), torch.Tensor) else torch.tensor(float((0.15 * ((k * Δt) ** 2))))) for _fi_k in range(int(seq_len)) for k in [torch.tensor(float(_fi_k), device=DEVICE)]])
x_true = oscillator(f_test)
x_pred = ssm(f_test)
print(max(torch.abs((x_pred - x_true) if isinstance((x_pred - x_true), torch.Tensor) else torch.tensor(float((x_pred - x_true))))))