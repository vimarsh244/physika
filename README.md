<p align="center">
  <img src="docs/_static/logo.png" alt="Physika Logo" width="200"/>
</p>

<p align="center">
  <a href="https://physika.readthedocs.io">
    <img src="https://img.shields.io/badge/docs-Read%20the%20Docs-blue" alt="Read the Docs">
  </a>
</p>


# Physika

Physika is designed to simplify the representation of equations governing diverse physical systems, and the computational methods used to approximate their solutions. Physika is a type-based differentiable language program, that checks for dimension and data type correctenss.



## Using patches

The current compiler includes the fixes for PHY-01 through PHY-15. Run `physika` normally
to use those fixes. Use `physika-patch` to compare the same program before
and after a fix. Each run uses a temporary copy and leaves your checkout
unchanged. The historical `upstream+all` profile ends at PHY-09.
Use the installed CLI for the [PHY-10 through PHY-15 examples](PHYSIKA_BUGS.md).

### Verify the bundled patches

From the root of a full Git clone of this fork on `dev`, verify that the
complete patch series applies and reverses cleanly. The first `uv run`
creates `.venv` and installs Physika with its dependencies.

```bash
uv run physika-patch verify upstream+all
```

Look for `"ok": true` in the JSON response. If Git reports a missing commit
in a shallow clone, run `git fetch --unshallow origin` and retry.

### Compare two runs

This example checks operator precedence. Substitute your own self-contained
`.phyk` file for the example in both commands. Only run trusted programs.
The runner copies just the input file and does not sandbox filesystem or
network access.

```bash
workdir=$(mktemp -d)
echo '2*3**2' > "$workdir/example.phyk"
uv run physika-patch run upstream "$workdir/example.phyk" --f64 >> "$workdir/runs.jsonl"
uv run physika-patch run upstream+all "$workdir/example.phyk" --f64 >> "$workdir/runs.jsonl"
cat "$workdir/runs.jsonl"
```

Check `stdout` in each JSON record. The unpatched version prints **36**.
The patched version prints **18** because exponentiation takes precedence
over multiplication. `--f64` sets the default floating-point
precision to 64 bits. Compare `program_sha256`, `commit` and `f64` to confirm
the inputs match. Check `stderr` or `error` if a run fails.

| Profile | Base revision | Fixes applied |
|---|---|---|
| `pin` | `408dba3` | None |
| `pin+lexer` | `408dba3` | PHY-08 and PHY-09 |
| `upstream` | `688d30c` | None |
| `upstream+lexer` | `688d30c` | PHY-08 and PHY-09 |
| `upstream+all` | `688d30c` | PHY-01 through PHY-09 |

The profiles use fixed commits. See the [replay guide](docs/patches.rst)
for patch hashes, verification steps and the `--repo` option.

## Workflow

```
example.phyk → Lexer (PLY) → Parser → AST → Type Checker → Runtime Execution
```

1. The **lexer** tokenizes a given `.phyk` file.
2. **parser** applies grammar rules to produce an Abstract Syntax Tree (AST) containing variables, functions, classes, for-loops, and expressions.
3. The **type checker** validates tensor shapes and type correctness across the AST.
4. The **runtime** interprets the AST datastructure and executes the program, using PyTorch as backend.



## Usage

```bash
physika examples/example_arrays.phyk
```

| Flag | Effect |
|---|---|
| `--print-ast` | Also print the parsed syntax tree |
| `--print-code` | Also print the generated PyTorch code |
| `--no-run` | Type check and generate code, but do not run the program |
| `--verbose` | Also list what the CIC checker left to the fallback type checker |

`--print-ast` and `--print-code` still run the program. Add `--no-run` to
only print. Unknown flags and unreadable files exit with status 2.

## Physika Program Description

Physika uses Unicode math symbols for type annotations. Below is an example of arrays and array operations:

```
x : \mathbb{R}[6] = [1, 2, 3, 5, 6, 7]
y : ℝ[3] = x[0:2] + x[0:2]
z : \R[3] = y + [1, 3, 4]

x
y
z
```

Output:
```
[1.0, 2.0, 3.0, 5.0, 6.0, 7.0] ∈ ℝ[6]
[2.0, 4.0, 6.0] ∈ ℝ[3]
[3.0, 7.0, 10.0] ∈ ℝ[3]
```


To inspect the generated AST structure without running the program:

```bash
physika examples/example_arrays.phyk --print-ast --no-run
```

The associated AST:
```
Functions:

Classes:

Program:
  (
    'decl',
    'x',
    (
      'tensor',
      [
        (6, 'invariant'),
      ],
    ),
    (
      'array',
      [
        ('num', 1.0),
        ('num', 2.0),
        ('num', 3.0),
        ('num', 5.0),
        ('num', 6.0),
        ('num', 7.0),
      ],
    ),
    1,
  )
  (
    'decl',
    'y',
    (
      'tensor',
      [
        (3, 'invariant'),
      ],
    ),
    (
      'add',
      (
        'slice',
        'x',
        ('num', 0.0),
        ('num', 2.0),
      ),
      (
        'slice',
        'x',
        ('num', 0.0),
        ('num', 2.0),
      ),
    ),
    2,
  )
  (
    'decl',
    'z',
    (
      'tensor',
      [
        (3, 'invariant'),
      ],
    ),
    (
      'add',
      ('var', 'y'),
      (
        'array',
        [
          ('num', 1.0),
          ('num', 3.0),
          ('num', 4.0),
        ],
      ),
    ),
    3,
  )
  (
    'expr',
    ('var', 'x'),
    0,
  )
  (
    'expr',
    ('var', 'y'),
    0,
  )
  (
    'expr',
    ('var', 'z'),
    0,
  )
```

Finally, to print the equivalent Pytorch code without running it:


```bash
physika examples/example_arrays.phyk --print-code --no-run
```

```
import torch
import torch.nn as nn
import torch.optim as optim

from physika.runtime import print

# === Program ===
x = torch.tensor([1.0, 2.0, 3.0, 5.0, 6.0, 7.0])
y = (x[int(0.0):int(2.0)+1] + x[int(0.0):int(2.0)+1])
z = (y + torch.tensor([1.0, 3.0, 4.0]))
print(x)
print(y)
print(z)
```


## Type Checker

The type checker verifies that all objects defined in a Physika file (.phyk), including classes, functions, and variables, perform operations with compatible dimensions and data types. For example, matrix multiplication must follow the convention (M×N)@(N×P), and operations between types must be valid (e.g., ℝ + ℝ is valid, whereas ℝ[2] + ℝ is not).

If inconsistencies are detected, Physika type checker reports error messages describing the dimension or type mismatch and indicates the line this occurs, after executing the program.    
