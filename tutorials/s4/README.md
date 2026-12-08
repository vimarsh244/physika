# S4 in Physika

A port of [The Annotated S4](https://srush.github.io/annotated-s4/) to
Physika. Everything (FFT, HiPPO, discretization, kernel, layers, loss,
Adam) is written in Physika, on the stock Physika compiler (no compiler
changes). `physika/runtime.py` adds MNIST loading and a few one-line
torch helpers for what the compiler does not handle yet (below).
Arithmetic is real-valued throughout; complex numbers are carried as
`(re, im)` pairs where needed.

| File | What it does | Annotated S4 counterpart |
|---|---|---|
| `tensor_ops.phyk` | identity, tiling, broadcasting, row/column sums | — |
| `fft.phyk` | radix-2 Cooley–Tukey FFT / inverse on columns, real arithmetic | `jnp.fft` |
| `hippo.phyk` | HiPPO-LegS matrix A, vector B | `make_HiPPO` |
| `discretizations.phyk` | bilinear (and Euler) discretization, batched over channels | `discretize` |
| `conv.phyk` | SSM kernel `K = (CB̄, CĀB̄, …)` by repeated squaring; FFT causal convolution | `K_conv`, `causal_convolution` |
| `recurrence.phyk` | the same SSM run step by step | `scan_SSM` |
| `ssm.phyk` | `SSMLayer`: one SSM per channel, learnable B, C, D, Δ | `SSMLayer` |
| `s4.phyk` | Dense, LayerNorm, S4Block, S4Classifier, cross-entropy, Adam | `SequenceBlock`, `StackedModel` |
| `s4_mnist.phyk` | sequential MNIST training script | MNIST classification |

Each module ends with a self-test that runs only when the file itself is
executed, e.g. `physika tutorials/s4/conv.phyk`. Importing a module
(`from conv import causal_conv`) brings in just the requested
definitions and the same-module functions they call.

Physika resolves imports one level deep: a module's own `from … import`
lines are not followed when another file imports it. So each file
imports, directly, every function it ends up calling (see the import
block at the top of `ssm.phyk`, `s4.phyk` and `s4_mnist.phyk`).
Functions called only from class methods must be imported too.

## Runtime helpers (`physika/runtime.py`)

| Helper | Torch call | Used for |
|---|---|---|
| `zeros_nd(d0, d1, …)`, `ones_nd(…)` | `torch.zeros` / `torch.ones` on DEVICE | shaped constants the type checker can follow |
| `reshape_nd(x, d0, d1, …)` | `torch.reshape` | reshapes to 2-D or 3-D shapes |
| `normal(μ, σ, d0, …)`, `uniform(lo, hi, d0, …)` | `torch.randn` / `torch.rand` on DEVICE | random initialisation (seeded by `physika.seed`) |
| `empty_list()`, `append_item(xs, x)`, `item_at(xs, k)` | Python list ops | the list of S4 blocks |
| `print_row(a, b, …)` | `print(torch.tensor([...]))` | training progress lines |
| `mnist_images`, `mnist_labels`, `save_params` | numpy / `torch.save` | data and checkpoints |

## Layout conventions

- Sequences run down the rows: `u ∈ ℝ[L, s]`.
- With a batch of `b` sequences and `h` channels, `s = b·h` and column
  `b·h + ch` is batch element `b`, channel `ch`. Read as `ℝ[L·b, h]`,
  the same data has one row per (time step, batch element).
- Per-channel SSM matrices are batched along the first axis:
  `Ā ∈ ℝ[h, n, n]`, `B̄ ∈ ℝ[h, n, 1]`, `C ∈ ℝ[h, 1, n]`.
- Complex arrays are `ℝ[2, …]`: `z[0]` real part, `z[1]` imaginary part.

## Running

```
physika tutorials/s4/ssm.phyk        # conv view == recurrent view check
physika tutorials/s4/s4_mnist.phyk   # train on sequential MNIST
```

`s4_mnist.phyk` uses h = 64, n = 64, 4 layers, batch 16 (~3.1 GB GPU
memory, ~0.3 s per step on an RTX 4050 laptop GPU).

## Physika gotchas hit while writing this

- `R`, `N`, `Z`, `T` and `i` are reserved words (ℝ, ℕ, ℤ, tangent,
  imaginary unit); don't use them as names.
- No comment lines inside a class body.
- Top-level functions can't return tuples; return `[a, b]` (an
  `ℝ[2, …]` array) instead.
- `concat` joins along the first axis only and `ᵀ` is 2-D only;
  `tensor_ops.phyk` builds the rest.
- Names starting with `list` or `string` lex as those types
  (`list_get` is `list` + `_get`), hence `item_at` / `append_item`.
- The result of an unknown call (e.g. a runtime helper) combined with a
  scalar in the same expression is typed as a scalar; bind the call to
  an annotated variable first (`Δ_row: ℝ[1, h] = reshape_nd(…)`).
- A `for idx:` loop can't be nested inside another loop in a method;
  put it in its own method (see `S4Classifier.adam`).
