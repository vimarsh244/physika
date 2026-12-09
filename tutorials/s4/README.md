# S4 in Physika

A port of [The Annotated S4](https://srush.github.io/annotated-s4/) to
Physika. The model, FFT, HiPPO matrix, discretization, kernel, loss and
Adam are all Physika code on the stock compiler. `physika/runtime.py`
adds only the MNIST loader (`mnist`, via torchvision) and two plots
(`plot_training`, `plot_digits`). Arithmetic is real-valued; a complex array is stored as
`ℝ[2, …]` (`z[0]` real part, `z[1]` imaginary part).

| File | What it does | Annotated S4 counterpart |
|---|---|---|
| `utils.phyk` | identity, tiling, row/column sums, splitting and merging blocks, counting correct predictions | — |
| `fft.phyk` | radix-2 Cooley–Tukey FFT and inverse on columns | `jnp.fft` |
| `hippo.phyk` | HiPPO-LegS matrix A and vector B | `make_HiPPO` |
| `discretizations.phyk` | bilinear (and Euler) discretization, all channels at once | `discretize` |
| `conv.phyk` | SSM kernel K = (C B̄, C Ā B̄, …) and the FFT causal convolution | `K_conv`, `causal_convolution` |
| `recurrence.phyk` | the same SSM run step by step | `scan_SSM` |
| `ssm.phyk` | one SSM layer: h channels, learned B, C, D, Δ | `SSMLayer` |
| `adam.phyk` | the Adam update | `optax.adam` |
| `layers.phyk` | Dense, LayerNorm, one-hot labels | `nn.Dense`, `nn.LayerNorm` |
| `s4.phyk` | S4 block, classifier, cross-entropy | `SequenceBlock`, `StackedModel` |
| `s4_mnist.phyk` | sequential MNIST training | MNIST classification |

(Ā, B̄ are written `A_bar`, `B_bar` in the code: the lexer does not
accept accented letters.)

Each module ends with a self-test that runs when the file itself is
executed, e.g. `physika tutorials/s4/conv.phyk`. Importing a module
(`from conv import causal_conv`) brings in the requested definitions and
the functions of the same module they call. Imports are resolved one
level deep: a module's own `from … import` lines are not followed when
another file imports it, so each file imports every function it ends up
calling, including the ones only called from class methods.

## Layouts

- Time runs down the rows for the SSM: `u ∈ ℝ[L, s]`, with `s = b·h`
  signals; column `bi·h + ch` is batch element `bi`, channel `ch`.
- Per-channel SSM arrays are stacked along the first axis:
  `Ā ∈ ℝ[h, n, n]`, `B̄ ∈ ℝ[h, n, 1]`, `C ∈ ℝ[h, 1, n]`, and the
  per-channel scalars as 1×1 blocks, `Δ ∈ ℝ[h, 1, 1]`.
- Inside the classifier, `X ∈ ℝ[b·L, h]`: one row per (batch element,
  time step), which is what Dense and LayerNorm act on.
- The classifier keeps the weights of all its blocks in arrays with a
  leading layer axis (`B[k]` is block k's B), so a `for` loop over k
  runs the blocks.

## Running

```
physika tutorials/s4/ssm.phyk        # conv view vs recurrent view
physika tutorials/s4/s4_mnist.phyk   # sequential MNIST (writes two PNGs)
```

`s4_mnist.phyk` needs torchvision (`pip install torchvision`), which
downloads MNIST to `./data`. It uses h = 64, n = 64, 4 layers, batch
16: ~0.6 s per step on an RTX 4050 laptop GPU (6 GB).

## Physika notes

- `R`, `N`, `Z`, `T` and `i` are reserved; `Ā`-style letters are
  not accepted in names.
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
  `g: ℝ[P] = grad(L, this.learnable_params)` itself.
