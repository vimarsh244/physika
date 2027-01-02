# Physika bug register

## Resolution, 31 December 2026

All seven examples below now pass unchanged. In order, they produce 1.5,
2.0, the sequence 3, 3, 5, 5 followed by 0, a single 2.0, exp(2i), 5.0 and
1.0. The explanations below describe the original failures.

Six of nine archived calls completed after the first round of fixes.
The other three now also run unchanged with double precision.

* Q6 call 4 selected 63 rows in each layer, matching an independent
  PyTorch grid count. The parser previously split subtraction from
  untyped assignments, silently changing the grid.
* Q6 call 32 built a 126-state basis. Literal lists passed to
  `torch.cat` now remain sequences of tensors.
* Q21 call 2 completed after scalar promotion in `torch.log`.
  The source declares three outputs but constructs and returns six.

All three previously converted a tensor selector to a single integer.
Reads and writes now preserve masks and integer vectors. The two
function-based programs used the fallback checker. These replays
establish execution recovery only. No answers were regraded.

## Follow-up audit, 19 December 2026

These six findings reproduced on fork revision `e084ab5`, which already
included fixes for PHY-01 through PHY-09. Each example runs independently.
Save one block as `case.phyk` and run the following from the checkout
with the project's dependencies installed.

```sh
uv run --no-sync python -m physika.execute case.phyk --print-ast --print-code
```

| ID | Finding | Owner | Priority | Evidence/status |
|---|---|---|---|---|
| PHY-10 | Arithmetic loses the type of a foreign result | Type inference | High | Fixed, six first failures |
| PHY-11 | Real projection retains the complex input type | Type inference | Medium | Fixed, two first failures and one overlap |
| PHY-12 | A bound loop index becomes the imaginary unit in print | Code generation | High | Fixed, one first failure |
| PHY-13 | Chained top-level indexing silently splits an expression | Parser | High | Fixed, incorrect assignment |
| PHY-14 | Scalar complex arguments pass through float conversion | Builtins | Medium | Fixed, two builtins reproduced |
| PHY-15 | Comparison acceptance depends on the type checker | Type checking | Medium | Fixed by numeric promotion in `bde0513`, regression tested |

The first three findings account for nine distinct failed calls in the
20-question Opus CritPT sample. Six completed with source workarounds.
The other three reached mask or vector indexing errors on the campaign
revision. The additional probes below do not change the conservative
attribution of 24 out of 124 failed calls. No answer was regraded.

## PHY-10 — arithmetic loses the type of a foreign result

```text
s = [1.0,2.0]
c = torch.cumsum(s,0) / 2.0
c[1]
```

The checker reports `Cannot index scalar 'c'`. Assigning the cumulative sum
to `v` first and then evaluating `c = v / 2.0` returns **1.5**. The scalar
divisor alone cannot establish the rank of a foreign result. Preserve
unknown rank until the checker can infer it or validate it at runtime.

This affected Q6 calls 4 and 32, Q16 calls 4 and 6, Q21 call 2 and Q31
call 8. In the last program, assigning `torch.conj(w)` to a temporary
declared as ℂ before multiplication removed 12 of 13 diagnostics. The
remaining diagnostic was PHY-11. Both workarounds together allowed it to run.

## PHY-11 — real projection retains the complex input type

```text
def f(z: ℂ): ℝ:
    return real(z)
f(torch.tensor(2.0+1j))
```

The checker reports `declared ℝ, got ℂ`. Using `torch.real(z)` returns
**2.0**. In `physika/utils/infer_expr.py`, `expr_call` returns the entire
argument type for elementwise operations. A real projection preserves
shape and changes the scalar type to ℝ. Q16 call 2 and Q31 call 9 failed
here first. Q31 call 8 is counted only under PHY-10.

## PHY-12 — a bound loop index becomes the imaginary unit in print

```text
def f(): ℝ:
    a = [3.0,5.0]
    for i : ℕ(2):
        for j : ℕ(2):
            print(a[i])
    return 0.0
f()
```

The native compiler emits `print(a[int(torch.tensor(1j))])` and fails
during integer conversion. Renaming the outer index and its use to `k`
prints **3, 3, 5, 5** before the final zero. A local binding must take
precedence over the imaginary unit inside print arguments. The same
rename allowed Q12 call 6 to complete.

## PHY-13 — chained top-level indexing silently changes an assignment

```text
A = [[1.0,2.0],[3.0,4.0]]
x = A[0][1]
x
```

The parser assigns the first row to `x` and creates a separate array
expression for `[1]`. Execution succeeds, emits **1** and then prints
**[1.0, 2.0]**. The control `x = A[0,1]` prints only **2.0**.
Even a language that disallows this chain should reject it before
execution. The PHY-04 production in `physika/parser.py` covers a call
followed by a subscript. This example begins with an indexed variable.
The twelve archived indexing syntax failures do not establish exposure
to this silent error.

## PHY-14 — scalar complex arguments pass through float conversion

```text
def f(): ℂ:
    return exp(2j)
f()
```

```text
def f(z: ℂ): ℝ:
    return abs(z)
f(3.0+4j)
```

Both fail with a TypeError because `physika/utils/ast_utils.py` emits
`torch.tensor(float(arg))` for these non-tensor arguments. Passing
`torch.tensor(2j)` to exp returns approximately **−0.416147 + 0.909297i**.
Passing `torch.tensor(3.0+4j)` to f returns **5.0**. Scalar adaptation
must preserve the imaginary component. The archived direct calls to
`torch.exp` and `torch.log` bypass this builtin adapter.

## PHY-15 — comparison acceptance depends on the type checker

```text
def f(): ℝ:
    a: ℝ = 0.0
    for j : ℕ(4):
        if j == 1:
            a = 1.0
    return torch.tensor(a).item()
f()
```

The return expression triggers fallback from the CIC elaborator to the
Hindley–Milner checker. It rejects `j == 1` with `ℕ is not comparable with ℝ`.
Changing **only** the return statement to `return a` allows the same
comparison and returns **1.0**. Keeping the original return expression
and changing the condition to `1.0*j == 1` also returns **1.0**.

In `physika/execute.py`, successfully elaborated functions skip the
fallback checker. In the fallback path, `stmt_for` in
`physika/utils/infer_stmts.py` binds j as ℕ. In
`physika/utils/infer_expr.py`, `expr_num` assigns ℝ even to the literal
1 and the comparison handler requires equal operand types. Both paths
should implement one rule for numeric comparisons. The current checker promotes natural and real operands for both integer
and fractional thresholds.

The native CLI reproduced comparison diagnostics in Q6 calls 26 and 28,
Q37 call 9 and Q44 call 7. Q6 call 26 uses fractional thresholds. In
earlier campaign replays, explicit conversions exposed tensor concatenation
errors in the first three calls. Q44 also has a dimension mismatch.
These four calls remain outside the first-failure total.

## Findings from the S4 port, 22 December 2026

Found while writing the S4 tutorial and while reviewing the fixes for it.
Each entry was reproduced on `37331d0`. The pull requests have the programs
and their output before and after.

| Finding | Effect before | Fixed in |
|---|---|---|
| Tensors created on the CPU next to tensors on the GPU | Device errors in sampling, `print`, `sir`, `selkov_glycolysis`, `single_particle_model`, `tfn_tutorial`, `vae_mnist` | `fix/device-placement` |
| `ℂ` method parameters cast to float | Imaginary part lost without an error | `fix/value-conversion` |
| Class fields: number assigned to a buffer, fixed-size fields, `∇` with respect to a field, gradients of different shapes | Runtime errors | `fix/value-conversion` |
| A method parameter or local with the name of a class field | The field was used without an error | `fix/method-local-names` |
| `zeros`, `reshape`, `len` and runtime calls inside expressions | False type errors | `fix/unknown-types` |
| `reshape` to several dimensions, `concat` along an axis | Not possible, arguments dropped | `fix/array-builtins` |
| A program's own `exp`, `sum`, `mean`, ... | The builtin was used without an error | `fix/user-builtins` |
| `x = 1.0 2.0` | Read as two statements without an error | `fix/parser` |
| Subscript of a parenthesized expression, slices after a subscript | Syntax errors | `fix/parser` |
| Errors raised by a grammar rule | The function or class disappeared, the rest ran | `fix/parser` |
| Transpose of an expression, tuple returns of functions, blank and comment lines in blocks, method calls and `for k:` in loops | Syntax errors | `fix/parser` |
| `R`, `Z`, `N` and `i` as names | Syntax errors | `fix/reserved-names` |
| Imports one level deep, constants not imported | `NameError` at run time | `fix/imports` |
| The same name in two modules | The wrong function was called without an error | `fix/imports` |
| Bars and hats in names; `x²` and `x_sq` | Not accepted; one variable without an error | `fix/accented-names` |
| `--print-code` always runs the program, unknown flags ignored, `uv run physika-patch` not found | | `fix/cli` |
| "Unresolved MVar" messages for programs that are fine | Noise in 59 of 79 programs | `fix/cic-diagnostics` |
| A new tensor for each loop index, broadcast `@` copies its operand | Slow, high memory use | `perf/loops-and-matmul` |

### Open

- A function parameter called like a builtin, such as `f(exp: ℝ → ℝ)`, still
  calls the builtin.
- In a class without `λ`, `this.x = this.x + 1.0` also changes the array that
  the caller passed in. Whether a field assignment is an in-place update is a
  language decision.
- None of the device fixes have been run on CUDA. They are tested with a
  simulated second device.
