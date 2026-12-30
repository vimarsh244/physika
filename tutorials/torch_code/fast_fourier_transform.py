import torch
import torch.nn as nn
import torch.optim as optim
from physika.runtime import DEVICE

from physika.runtime import print
from physika.runtime import concat
from physika.runtime import compute_grad
from physika.runtime import phyk_tensor
from physika.runtime import phyk_math_arg
from physika.runtime import phyk_stack
from physika.runtime import phyk_range
from physika.runtime import _physika_index

# === Functions ===
def dft(x):
    s = len(x)
    coeffs = phyk_stack([torch.sum(phyk_math_arg(phyk_stack([(x[int(_fi_n)] * (torch.cos(phyk_math_arg(((((2 * π) * k) * n) / s))) - (1j * torch.sin(phyk_math_arg(((((2 * π) * k) * n) / s)))))) for _fi_n, n in phyk_range(0, int(s))]))) for _fi_k, k in phyk_range(0, int(s))])
    return coeffs

def idft(X):
    s = len(X)
    samples = phyk_stack([(torch.sum(phyk_math_arg(phyk_stack([(X[int(_fi_k)] * (torch.cos(phyk_math_arg(((((2 * π) * k) * n) / s))) + (1j * torch.sin(phyk_math_arg(((((2 * π) * k) * n) / s)))))) for _fi_k, k in phyk_range(0, int(s))]))) / s) for _fi_n, n in phyk_range(0, int(s))])
    return samples

def ct_fft(x, s):
    if s == 1.0:
        return x
    half_size = (s / 2)
    even = phyk_stack([x[_physika_index((2 * _fi_a))] for _fi_a in range(int(half_size))])
    odd = phyk_stack([x[_physika_index(((2 * _fi_a) + 1))] for _fi_a in range(int(half_size))])
    E = ct_fft(even, half_size)
    O = ct_fft(odd, half_size)
    twiddle = phyk_stack([(torch.cos(phyk_math_arg((((2 * π) * k) / s))) - (1j * torch.sin(phyk_math_arg((((2 * π) * k) / s))))) for _fi_k, k in phyk_range(0, int(half_size))])
    first_half = phyk_stack([(E[int(_fi_k)] + (twiddle[int(_fi_k)] * O[int(_fi_k)])) for _fi_k in range(int(half_size))])
    second_half = phyk_stack([(E[int(_fi_k)] - (twiddle[int(_fi_k)] * O[int(_fi_k)])) for _fi_k in range(int(half_size))])
    return concat(first_half, second_half)

def ict_fft(X, total_size):
    s = len(X)
    if s == 1.0:
        return X
    half_size = (s / 2)
    even = phyk_stack([X[_physika_index((2 * _fi_a))] for _fi_a in range(int(half_size))])
    odd = phyk_stack([X[_physika_index(((2 * _fi_a) + 1))] for _fi_a in range(int(half_size))])
    E = ict_fft(even, total_size)
    O = ict_fft(odd, total_size)
    inv_twiddle = phyk_stack([(torch.cos(phyk_math_arg((((2 * π) * k) / s))) + (1j * torch.sin(phyk_math_arg((((2 * π) * k) / s))))) for _fi_k, k in phyk_range(0, int(half_size))])
    first_half = phyk_stack([(E[int(_fi_k)] + (inv_twiddle[int(_fi_k)] * O[int(_fi_k)])) for _fi_k in range(int(half_size))])
    second_half = phyk_stack([(E[int(_fi_k)] - (inv_twiddle[int(_fi_k)] * O[int(_fi_k)])) for _fi_k in range(int(half_size))])
    combined = concat(first_half, second_half)
    if s == total_size:
        return (combined / total_size)
    return combined

# === Program ===
π = 3.141592653589793
signal = phyk_stack([torch.cos(phyk_math_arg((((2 * π) * n) / 4))) for _fi_n, n in phyk_range(0, int(4))])
dft_spectrum = dft(signal)
print(dft_spectrum)
print(torch.abs(phyk_math_arg(dft_spectrum)))
print(idft(dft_spectrum))
fft_spectrum = ct_fft(signal, 4)
print(fft_spectrum)
print(torch.abs(phyk_math_arg(fft_spectrum)))
print(ict_fft(fft_spectrum, 4))
print(dft(signal))
print(ct_fft(signal, 4))
print(torch.fft.fft(signal))
print(idft(dft_spectrum))
print(ict_fft(fft_spectrum, 4))
print(torch.fft.ifft(fft_spectrum))
Ns = 9
center = 4.0
signal_1d = phyk_stack([(torch.cos(phyk_math_arg((((2 * π) * (n - center)) / Ns))) + (0.5 * torch.cos(phyk_math_arg(((((2 * π) * 3) * (n - center)) / Ns))))) for _fi_n, n in phyk_range(0, int(Ns))])
spectrum_1d = torch.fft.fft(signal_1d)
print(torch.abs(phyk_math_arg(spectrum_1d)))
print(torch.fft.ifft(spectrum_1d))
matrix = torch.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]], device=DEVICE)
spectrum_2d = torch.fft.fft2(matrix)
print(spectrum_2d)
print(torch.fft.ifft2(spectrum_2d))
tensor = torch.tensor([[[1, 2], [3, 4]], [[5, 6], [7, 8]]], device=DEVICE)
spectrum_Nd = torch.fft.fftn(tensor)
print(spectrum_Nd)
print(torch.fft.ifftn(spectrum_Nd))
x = phyk_tensor(torch.tensor([1.0, 2.0, 3.0, 4.0], device=DEVICE)).requires_grad_(True)
X = torch.fft.fft(x)
print(X)
y = torch.real(phyk_math_arg(X[int(1)]))
print(y)
print(compute_grad(y, x))
dft_spectrum = dft(x)
dft_coeff = torch.real(phyk_math_arg(dft_spectrum[int(1)]))
print(compute_grad(dft_coeff, x))
ct_fft_spectrum = ct_fft(x, 4)
ct_fft_coeff = torch.real(phyk_math_arg(ct_fft_spectrum[int(1)]))
print(compute_grad(ct_fft_coeff, x))
inv_signal = torch.fft.ifft(X)
inv_sample = torch.real(phyk_math_arg(inv_signal[int(1)]))
print(inv_sample)
print(compute_grad(inv_sample, x))
x2 = phyk_tensor(torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], device=DEVICE)).requires_grad_(True)
X2 = torch.fft.fft(x2)
energy_time = torch.sum(phyk_math_arg((x2 ** 2)))
energy_freq = (torch.sum(phyk_math_arg((torch.abs(phyk_math_arg(X2)) ** 2))) / len(x2))
print(energy_time)
print(energy_freq)
print(compute_grad(energy_time, x2))
print(compute_grad(energy_freq, x2))