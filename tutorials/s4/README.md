# S4 in Physika

S4 (Gu, Goel and Ré, *Efficiently Modeling Long Sequences with
Structured State Spaces*, ICLR 2022, [arXiv:2111.00396](https://arxiv.org/abs/2111.00396))
is a sequence model built from state space models (SSMs). This folder
implements a small, real-valued version of it in Physika and trains it
on sequential MNIST. The model, the FFT, the HiPPO matrix, the
discretization, the kernel, the loss and Adam are all Physika code.
`physika/runtime.py` adds the MNIST loader (`mnist`, using
torchvision), two plots (`plot_training`, `plot_digits`), and
`save_checkpoint` / `load_checkpoint` for the trained weights.

The paper computes the SSM kernel with a fast algorithm that relies on
the structure of A (Section 3). We compute it directly with matrix
products instead, which is fine for the small state sizes used here.
A complex array is stored as `ℝ[2, …]` (`z[0]` real part, `z[1]`
imaginary part).

| File | What it does | S4 paper |
|---|---|---|
| `hippo.phyk` | HiPPO-LegS matrix A and vector B | Section 2.2 |
| `discretizations.phyk` | bilinear (and Euler) discretization, Ā and B̄ | Section 2.3 |
| `recurrence.phyk` | the SSM run step by step | Section 2.3 |
| `conv.phyk` | kernel K = (C B̄, C Ā B̄, …) and the causal convolution | Section 2.4 |
| `fft.phyk` | radix-2 Cooley–Tukey FFT and inverse, on columns | — |
| `layers.phyk` | Dense, LayerNorm, one-hot labels, the SSM forward pass `apply` | — |
| `ssm.phyk` | one SSM layer: h channels, learned B, C, D, Δ | Section 2.1 |
| `s4.phyk` | S4 block, classifier, cross-entropy | Section 3.4 |
| `adam.phyk` | the Adam update | — |
| `utils.phyk` | identity, tiling, row/column sums, splitting and merging blocks | — |
| `s4_mnist.phyk` | sequential MNIST training; saves the weights to `s4_mnist.pt` | Section 4 |
| `s4_mnist_eval.phyk` | loads `s4_mnist.pt` and reports the test accuracy | — |

Each module ends with a self-test that runs when the file itself is
executed, e.g. `physika tutorials/s4/conv.phyk`. Importing a module
(`from conv import conv`) brings in the requested definitions and
the functions of the same module they call. Imports are resolved one
level deep: a module's own `from … import` lines are not followed when
another file imports it, so each file imports every function it ends up
calling, including the ones only called from class methods.

## Layouts

- Time runs down the rows for the SSM: `u ∈ ℝ[L, s]`, with `s = b·h`
  signals; column `bi·h + ch` is batch element `bi`, channel `ch`.
- Per-channel SSM arrays are stacked along the first axis:
  `Ā ∈ ℝ[h, n, n]`, `B̄ ∈ ℝ[h, n, 1]`, `C ∈ ℝ[h, 1, n]`, and the
  per-channel scalars as 1×1 blocks, `Δ ∈ ℝ[h, 1, 1]`.
- Inside the classifier, `X ∈ ℝ[b·L, h]`: one row per (batch element,
  time step), which is what Dense and LayerNorm act on.
- The classifier keeps the weights of all its blocks in arrays with a
  leading layer axis (`B[k]` is block k's B), so a `for` loop over k
  runs the blocks.

## Running

```
physika tutorials/s4/ssm.phyk        # conv view vs recurrent view
physika tutorials/s4/s4_mnist.phyk        # sequential MNIST (writes two PNGs and s4_mnist.pt)
physika tutorials/s4/s4_mnist_eval.phyk   # test accuracy of the saved model
```

`s4_mnist.phyk` needs torchvision (`pip install torchvision`), which
downloads MNIST to `./data`. It uses h = 64, n = 64, 4 layers, batch
16: ~0.6 s per step on an RTX 4050 laptop GPU (6 GB).

## Physika notes

- `R`, `N`, `Z`, `T` and `i` are reserved.
- A bar or a hat over a letter is allowed in names (`Ā`, `B̄`, `m̂`);
  it compiles to `A_bar`, `B_bar`, `m_hat`.
- No comment lines inside a class body.
- Top-level functions can't return tuples; return `[a, b]` (an
  `ℝ[2, …]` array) instead.
- `concat` joins along the first axis only; `ᵀ` applies to a name,
  not an expression (`tr(…)` in `utils.phyk` covers that);
  `reshape(x, m)` flattens to 1-D only.
- Element-wise operators and `@` broadcast over size-1 axes written out
  in the type: `ℝ[h, n, n] - ℝ[1, n, n]` works, `ℝ[h, n, n] - ℝ[n, n]`
  does not. `[x]` adds a leading axis of size 1.
- A broadcast `@` copies the broadcast operand: `ℝ[1, h, n, n] @
  ℝ[m, h, n, 1]` makes m copies of the n×n matrices. `conv.phyk`
  avoids this by broadcasting only row vectors.
- The loop variable of a for-expression (`for j: ℕ(k) → …`) is a tensor
  on DEVICE, created per iteration; a `for` statement's is a Python
  integer. Long for-expressions are slow on the GPU.
- `x: ℝ[a, b] ~ Normal(0.0, 1.0, a, b)` samples on the CPU. With a
  mean array made by `zeros`, which lives on DEVICE, the samples are on
  DEVICE too: `μ: ℝ[a, b] = zeros(a, b)`, then
  `x: ℝ[a, b] ~ Normal(μ, 1.0)`.
- The type of `zeros(…)`, `reshape(…)` or a runtime call used inside a
  larger expression is not inferred; bind it to an annotated variable
  first (`O: ℝ[r, c] = zeros(r, c)`).
- A method call can't be a statement inside a top-level `for` loop; put
  the loop in a method (see `S4Classifier.fit`).
- A `for idx:` loop can't be nested inside another loop in a method;
  give it its own method (see `S4Classifier.update_params`).
- Class fields declared in the body (`m: ℝ[P]`, `t: ℝ`) are set in a
  method; a scalar `ℝ` field is a buffer, so assign it a tensor
  (`this.t = 0.0 * L`), not a Python float.
- A method parameter typed `ℝ[…]` is converted with `torch.as_tensor`,
  which fails for the gradients of parameters of different shapes. So
  `update_params(lr, L)` takes the loss and computes
  `g: ℝ[P] = ∇(L, this.learnable_params)` itself.
