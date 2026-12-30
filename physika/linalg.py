"""Matrices, state vectors and operators.

The functions work on real and complex arrays. A state is a vector ``ℂ[d]``
and an operator a matrix ``ℂ[d, d]``. The generated code imports the functions
it uses, and a function that the program defines under one of these names
takes precedence. The notation ``A†``, ``A ⊗ B``, ``⟨φ|ψ⟩``, ``⟨ψ|H|ψ⟩`` and
``|ψ⟩⟨φ|`` always means the functions defined here.
"""

from __future__ import annotations

from typing import Any, Optional

import torch

from physika.mathlib import DEVICE, TypeRule, size_of
from physika.utils.types import (T_COMPLEX, T_REAL, Substitution, TScalar,
                                 TTensor, Type, new_dim)


def _promote(*arrays: Any) -> list[torch.Tensor]:
    """Convert arrays to one common number type, for example ℝ to ℂ."""
    tensors = [
        a if isinstance(a, torch.Tensor) else torch.as_tensor(a)
        for a in arrays
    ]
    dtype = tensors[0].dtype
    for t in tensors[1:]:
        dtype = torch.promote_types(dtype, t.dtype)
    if not (dtype.is_floating_point or dtype.is_complex):
        dtype = torch.get_default_dtype()
    return [t.to(dtype) for t in tensors]


def _square(name: str, A: Any) -> torch.Tensor:
    """``A``, if it is a square matrix."""
    A, = _promote(A)
    if A.dim() != 2 or A.shape[0] != A.shape[1]:
        raise ValueError(f"{name} needs a square matrix, "
                         f"got shape {list(A.shape)}")
    return A


def _hermitian(name: str, A: Any) -> torch.Tensor:
    """``A``, if it is equal to its adjoint up to rounding."""
    A = _square(name, A)
    scale = A.abs().max().item() if A.numel() else 0.0
    error = (A - A.mH).abs().max().item() if A.numel() else 0.0
    if error > 1e3 * torch.finfo(A.dtype).eps * max(scale, 1.0):
        raise ValueError(f"{name} needs a Hermitian matrix, but A and A† "
                         f"differ by {error:.3g}")
    return A


def dag(A: Any) -> torch.Tensor:
    """
    Return the adjoint ``A†``, the conjugate transpose.

    Examples
    --------
    >>> import torch
    >>> from physika.linalg import dag
    >>> dag(torch.tensor([[1.0, 2.0], [3.0, 4.0]])).tolist()
    [[1.0, 3.0], [2.0, 4.0]]
    """
    A, = _promote(A)
    if A.dim() < 2:
        raise ValueError("† needs a matrix; the bra of a state ψ is written "
                         "⟨ψ|, and the conjugate of a number conj(z)")
    return A.mH.resolve_conj()


def kron(A: Any, B: Any) -> torch.Tensor:
    """
    Return the tensor (Kronecker) product ``A ⊗ B``.

    Examples
    --------
    >>> import torch
    >>> from physika.linalg import kron
    >>> kron(torch.tensor([1.0, 0.0]), torch.tensor([0.0, 1.0])).tolist()
    [0.0, 1.0, 0.0, 0.0]
    """
    A, B = _promote(A, B)
    return torch.kron(A, B)


def inner(phi: Any, psi: Any) -> torch.Tensor:
    """
    Return the inner product ``⟨φ|ψ⟩``. It conjugates ``φ``.

    Examples
    --------
    >>> import torch
    >>> from physika.linalg import inner
    >>> inner(torch.tensor([1j, 0]), torch.tensor([1.0, 0.0])).item()
    -1j
    """
    phi, psi = _promote(phi, psi)
    return torch.vdot(phi, psi)


def outer(psi: Any, phi: Any) -> torch.Tensor:
    """
    Return the operator ``|ψ⟩⟨φ|``. It conjugates ``φ``.

    Examples
    --------
    >>> import torch
    >>> from physika.linalg import outer
    >>> outer(torch.tensor([1.0, 0.0]), torch.tensor([0.0, 1.0])).tolist()
    [[0.0, 1.0], [0.0, 0.0]]
    """
    psi, phi = _promote(psi, phi)
    return torch.outer(psi, phi.conj()).resolve_conj()


def braket(phi: Any, H: Any, psi: Any) -> torch.Tensor:
    """
    Return the matrix element ``⟨φ|H|ψ⟩``.

    Examples
    --------
    >>> import torch
    >>> from physika.linalg import braket
    >>> up = torch.tensor([1.0, 0.0])
    >>> braket(up, torch.tensor([[2.0, 1.0], [1.0, 3.0]]), up)
    tensor(2.)
    """
    phi, H, psi = _promote(phi, H, psi)
    return torch.vdot(phi, H @ psi)


def expect(psi: Any, H: Any) -> torch.Tensor:
    """Return the expectation value ``⟨ψ|H|ψ⟩``."""
    return braket(psi, H, psi)


def comm(A: Any, B: Any) -> torch.Tensor:
    """Return the commutator ``A @ B - B @ A``."""
    A, B = _promote(A, B)
    return A @ B - B @ A


def acomm(A: Any, B: Any) -> torch.Tensor:
    """Return the anticommutator ``A @ B + B @ A``."""
    A, B = _promote(A, B)
    return A @ B + B @ A


def trace(A: Any) -> torch.Tensor:
    """Return the sum of the diagonal elements of a square matrix."""
    return torch.trace(_square("trace", A))


def det(A: Any) -> torch.Tensor:
    """Return the determinant of a square matrix."""
    return torch.linalg.det(_square("det", A))


def inv(A: Any) -> torch.Tensor:
    """Return the inverse of a square matrix."""
    return torch.linalg.inv(_square("inv", A))


def expm(A: Any) -> torch.Tensor:
    """
    Return the matrix exponential.

    ``expm(-1j * t * H)`` is the time evolution operator of ``H``. It is
    computed in double precision, because the single precision version of
    PyTorch has errors above 1e-5, which add up over the steps of an
    evolution.
    """
    A = _square("expm", A)
    double = torch.complex128 if A.is_complex() else torch.float64
    return torch.linalg.matrix_exp(A.to(double)).to(A.dtype)


def eigvalsh(H: Any) -> torch.Tensor:
    """
    Return the eigenvalues of a Hermitian matrix, smallest first.

    Examples
    --------
    >>> import torch
    >>> from physika.linalg import eigvalsh
    >>> eigvalsh(torch.tensor([[0.0, 1.0], [1.0, 0.0]])).tolist()
    [-1.0, 1.0]
    >>> eigvalsh(torch.tensor([[0.0, 1.0], [0.0, 0.0]]))
    Traceback (most recent call last):
    ValueError: eigvalsh needs a Hermitian matrix, but A and A† differ by 1
    """
    return torch.linalg.eigvalsh(_hermitian("eigvalsh", H))


def eigh(H: Any) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Return the eigenvalues and eigenvectors of a Hermitian matrix.

    The eigenvector of ``E[k]`` is the column ``V[:, k]``.
    """
    E, V = torch.linalg.eigh(_hermitian("eigh", H))
    return E, V


def norm(x: Any) -> torch.Tensor:
    """Return the Euclidean norm, over all elements."""
    x, = _promote(x)
    return torch.linalg.vector_norm(x)


def eye(n: Any) -> torch.Tensor:
    """Return the ``n`` by ``n`` identity matrix."""
    return torch.eye(int(n), device=DEVICE)


def diag(v: Any) -> torch.Tensor:
    """Return the square matrix with the vector ``v`` on its diagonal."""
    v = torch.as_tensor(v)
    if v.dim() != 1:
        raise ValueError(f"diag needs a vector, got shape {list(v.shape)}")
    return torch.diag(v)


def ptrace(rho: Any, dims: Any, keep: Any) -> torch.Tensor:
    """
    Trace out all subsystems of a density matrix except one.

    Parameters
    ----------
    rho : array
        Density matrix of ``A ⊗ B ⊗ ...``.
    dims : array
        Dimension of each subsystem, in the order of the product.
    keep : int
        Index of the subsystem to keep, counted from 0.

    Returns
    -------
    torch.Tensor
        The reduced density matrix.

    Examples
    --------
    >>> import torch
    >>> from physika.linalg import outer, ptrace
    >>> bell = torch.tensor([1.0, 0.0, 0.0, 1.0]) / 2**0.5
    >>> ptrace(outer(bell, bell), [2, 2], 0).round(decimals=3).tolist()
    [[0.5, 0.0], [0.0, 0.5]]
    """
    rho = _square("ptrace", rho)
    sizes = [int(d) for d in dims]
    k = int(keep)
    if not 0 <= k < len(sizes):
        raise ValueError(f"ptrace: there is no subsystem {k}")
    before = after = 1
    for j, d in enumerate(sizes):
        before *= d if j < k else 1
        after *= d if j > k else 1
    if before * sizes[k] * after != rho.shape[0]:
        raise ValueError(f"ptrace: the dimensions {sizes} do not multiply to "
                         f"{rho.shape[0]}")
    blocks = rho.reshape(before, sizes[k], after, before, sizes[k], after)
    return torch.einsum("aibajb->ij", blocks)


def entropy(rho: Any) -> torch.Tensor:
    """
    Return the von Neumann entropy ``-Tr(ρ log ρ)``, in nats.

    Examples
    --------
    >>> from physika.linalg import entropy
    >>> entropy([[0.5, 0.0], [0.0, 0.5]])
    tensor(0.6931)
    """
    p = torch.linalg.eigvalsh(_hermitian("entropy", rho))
    # rounding can make the zero eigenvalues of a pure state negative
    return -torch.special.xlogy(p.clamp(min=0), p.clamp(min=0)).sum()


def _is_complex(*types: Any) -> bool:
    """Whether one of the types has complex elements."""
    return any(t == T_COMPLEX or (isinstance(t, TTensor) and t.dtype == "ℂ")
               for t in types)


def _number(types: list, args: list, s: Substitution) -> Optional[Type]:
    """A number, complex if an argument is. ``None`` if one is unknown."""
    if any(t is None for t in types):
        return None
    return T_COMPLEX if _is_complex(*types) else T_REAL


def _real(types: list, args: list, s: Substitution) -> Optional[Type]:
    return T_REAL


def _dims(t: Any, rank: int) -> Optional[list]:
    """Sizes of a tensor type of the given rank, otherwise ``None``."""
    if isinstance(t, TTensor) and len(t.dims) == rank:
        return [d for d, _ in t.dims]
    return None


def _array(dims: list, *like: Any) -> TTensor:
    """Tensor type, complex if one of the types ``like`` is."""
    return TTensor(tuple((d, "invariant") for d in dims),
                   "ℂ" if _is_complex(*like) else "ℝ")


def _same(types: list, args: list, s: Substitution) -> Optional[Type]:
    """The type of the first argument, complex if another one is."""
    dims = _dims(types[0], 2)
    if dims is None or any(t is None for t in types):
        return None
    return _array(dims, *types)


def _adjoint_type(types: list, args: list, s: Substitution) -> Optional[Type]:
    dims = _dims(types[0], 2)
    return _array(dims[::-1], types[0]) if dims else None


def _times(a: Any, b: Any) -> Any:
    """Product of two sizes. A variable stands for a symbolic product."""
    if isinstance(a, int) and isinstance(b, int):
        return a * b
    return b if a == 1 else a if b == 1 else new_dim()


def _kron_type(types: list, args: list, s: Substitution) -> Optional[Type]:
    a, b = types
    if not (isinstance(a, TTensor) and isinstance(b, TTensor)):
        return None
    if len(a.dims) != len(b.dims):
        return None
    return _array([_times(m, n) for (m, _), (n, _) in zip(a.dims, b.dims)], a,
                  b)


def _outer_type(types: list, args: list, s: Substitution) -> Optional[Type]:
    m, n = _dims(types[0], 1), _dims(types[1], 1)
    return _array(m + n, *types) if m and n else None


def _eigenvalue_type(types: list, args: list,
                     s: Substitution) -> Optional[Type]:
    dims = _dims(types[0], 2)
    return _array(dims[:1]) if dims else None


def _eigh_type(types: list, args: list, s: Substitution) -> Any:
    dims = _dims(types[0], 2)
    if dims is None:
        return None
    return ("tuple_type", [_array(dims[:1]), _array(dims, types[0])])


def _eye_type(types: list, args: list, s: Substitution) -> Optional[Type]:
    n = size_of(args[0])
    return _array([n, n])


def _diag_type(types: list, args: list, s: Substitution) -> Optional[Type]:
    dims = _dims(types[0], 1)
    return _array(dims * 2, types[0]) if dims else None


def _ptrace_type(types: list, args: list, s: Substitution) -> Optional[Type]:
    dims, keep = args[1], args[2]
    n = new_dim()
    if dims[0] == "array" and keep[0] == "num" and keep[1] < len(dims[1]):
        n = size_of(dims[1][int(keep[1])])
    return _array([n, n], types[0])


# Type rule of each function that the generated code imports from here
TYPE_RULES: dict[str, TypeRule] = {
    "dag": _adjoint_type,
    "kron": _kron_type,
    "inner": _number,
    "outer": _outer_type,
    "expect": _number,
    "comm": _same,
    "acomm": _same,
    "trace": _number,
    "det": _number,
    "inv": _same,
    "expm": _same,
    "eigvalsh": _eigenvalue_type,
    "eigh": _eigh_type,
    "norm": _real,
    "eye": _eye_type,
    "diag": _diag_type,
    "ptrace": _ptrace_type,
    "entropy": _real,
}

# Number of arguments, where it is not one
ARITY: dict[str, tuple[int, ...]] = {
    "kron": (2, ),
    "inner": (2, ),
    "outer": (2, ),
    "expect": (2, ),
    "comm": (2, ),
    "acomm": (2, ),
    "ptrace": (3, ),
}

# Function and type rule of each AST node that the notation is parsed to
NOTATION: dict[str, tuple[str, TypeRule]] = {
    "adjoint": ("dag", _adjoint_type),
    "tensor_product": ("kron", _kron_type),
    "bra_ket": ("inner", _number),
    "bra_op_ket": ("braket", _number),
    "ket_bra": ("outer", _outer_type),
}


def check_shapes(tag: str, types: list) -> Optional[str]:
    """
    Error message if the operands of the notation do not fit, or ``None``.

    Examples
    --------
    >>> from physika.linalg import check_shapes
    >>> from physika.utils.types import TTensor
    >>> a, b = (TTensor(((n, "invariant"),)) for n in (2, 3))
    >>> check_shapes("bra_ket", [a, b])
    '⟨φ|ψ⟩ needs states of the same size, got ℝ[2] and ℝ[3]'
    >>> check_shapes("bra_ket", [a, a]) is None
    True
    """

    def differ(a: Any, b: Any) -> bool:
        return isinstance(a, int) and isinstance(b, int) and a != b

    if tag == "adjoint":
        t = types[0]
        if isinstance(t, TScalar) or (isinstance(t, TTensor)
                                      and len(t.dims) != 2):
            return f"† needs a matrix, got {t!r}"
        return None
    if tag == "tensor_product":
        return None
    states = [types[0], types[-1]]
    for t in states:
        if isinstance(t, TScalar) or (isinstance(t, TTensor)
                                      and len(t.dims) != 1):
            return f"a state is a vector, got {t!r}"
    m, n = (_dims(t, 1) for t in states)
    if tag == "bra_ket" and m and n and differ(m[0], n[0]):
        return ("⟨φ|ψ⟩ needs states of the same size, got "
                f"{types[0]!r} and {types[1]!r}")
    if tag == "bra_op_ket":
        op = _dims(types[1], 2)
        if isinstance(types[1], (TScalar, TTensor)) and op is None:
            return f"⟨φ|H|ψ⟩ needs a matrix H, got {types[1]!r}"
        if op and ((m and differ(m[0], op[0])) or (n and differ(op[1], n[0]))):
            return ("⟨φ|H|ψ⟩ needs matching sizes, got "
                    f"{types[0]!r}, {types[1]!r} and {types[2]!r}")
    return None


def uses_notation(node: Any) -> bool:
    """
    Whether an AST contains one of the nodes in ``NOTATION``.

    Examples
    --------
    >>> from physika.linalg import uses_notation
    >>> uses_notation([("expr", ("adjoint", ("var", "A")), 1)])
    True
    >>> uses_notation([("expr", ("var", "A"), 1)])
    False
    """
    if isinstance(node, dict):
        return any(map(uses_notation, node.values()))
    if isinstance(node, tuple) and node and isinstance(node[0], str) and \
            node[0] in NOTATION:
        return True
    if isinstance(node, (tuple, list)):
        return any(map(uses_notation, node))
    return False
