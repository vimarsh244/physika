"""Mathematical functions that a program can call without an import.

The generated code imports the ones it uses. A function that the program
defines under one of these names takes precedence.
"""

from __future__ import annotations

import builtins
from typing import Any, Callable, Optional

import torch

from physika.utils.types import (T_NAT, T_REAL, Substitution, TDim, TTensor,
                                 Type)

# (argument types, argument nodes, substitution) -> result type
TypeRule = Callable[[list, list, Substitution], Optional[Type]]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _tensor(x: Any) -> torch.Tensor:
    """``x`` as a tensor. Numbers get the default precision."""
    return x if isinstance(x, torch.Tensor) else torch.as_tensor(x)


def _elementwise(name: str, function: Callable) -> Callable:
    """Make an elementwise function of numbers, tensors and symbols."""

    def apply(x: Any) -> Any:
        if hasattr(x, "free_symbols"):  # a SymPy expression
            import sympy
            return getattr(sympy, _SYMPY_NAMES.get(name, name))(x)
        return function(_tensor(x))

    apply.__name__ = apply.__qualname__ = name
    apply.__doc__ = f"Return ``{name}`` of each element of ``x``."
    return apply


_SYMPY_NAMES = {"ceil": "ceiling", "conj": "conjugate"}

tan = _elementwise("tan", torch.tan)
asin = _elementwise("asin", torch.asin)
acos = _elementwise("acos", torch.acos)
atan = _elementwise("atan", torch.atan)
sinh = _elementwise("sinh", torch.sinh)
cosh = _elementwise("cosh", torch.cosh)
floor = _elementwise("floor", torch.floor)
ceil = _elementwise("ceil", torch.ceil)
sign = _elementwise("sign", torch.sign)
conj = _elementwise("conj", lambda x: torch.conj(x).resolve_conj())
erf = _elementwise("erf", torch.erf)


def log10(x: Any) -> Any:
    """
    Return the logarithm to base 10 of each element.

    Examples
    --------
    >>> from physika.mathlib import log10
    >>> log10(1000.0)
    tensor(3.)
    """
    return torch.log10(_tensor(x))


def _extremum(name: str, x: Any, y: Any) -> Any:
    """Smallest or largest element of ``x``, or elementwise with ``y``."""
    if y is None:
        return getattr(torch, f"a{name}")(_tensor(x))
    if not isinstance(x, torch.Tensor) and not isinstance(y, torch.Tensor):
        return getattr(builtins, name)(x, y)
    # a number takes the type and device of the tensor it is compared with
    like = x if isinstance(x, torch.Tensor) else y
    a, b = (v if isinstance(v, torch.Tensor) else torch.as_tensor(
        v, device=like.device) for v in (x, y))
    dtype = torch.result_type(a, b)
    return getattr(torch, f"{name}imum")(a.to(dtype), b.to(dtype))


def min(x: Any, y: Any = None) -> Any:
    """
    Return the smallest element of ``x``, or the smaller of ``x`` and ``y``.

    Examples
    --------
    >>> from physika.mathlib import min
    >>> min(torch.tensor([3.0, 1.0]))
    tensor(1.)
    >>> min(torch.tensor([3.0, 1.0]), 2.0)
    tensor([2., 1.])
    """
    return _extremum("min", x, y)


def max(x: Any, y: Any = None) -> Any:
    """
    Return the largest element of ``x``, or the larger of ``x`` and ``y``.

    Examples
    --------
    >>> from physika.mathlib import max
    >>> max(torch.tensor([3.0, 1.0]))
    tensor(3.)
    >>> max(2, 5)
    5
    """
    return _extremum("max", x, y)


def argmin(x: Any) -> torch.Tensor:
    """Return the index of the smallest element of a vector."""
    return torch.argmin(_tensor(x))


def argmax(x: Any) -> torch.Tensor:
    """Return the index of the largest element of a vector."""
    return torch.argmax(_tensor(x))


def prod(x: Any) -> torch.Tensor:
    """
    Return the product of all elements.

    Examples
    --------
    >>> from physika.mathlib import prod
    >>> prod(torch.tensor([2.0, 3.0, 4.0]))
    tensor(24.)
    """
    return torch.prod(_tensor(x))


def cumsum(x: Any) -> torch.Tensor:
    """
    Return the running sum along the first axis.

    Examples
    --------
    >>> from physika.mathlib import cumsum
    >>> cumsum(torch.tensor([1.0, 2.0, 3.0]))
    tensor([1., 3., 6.])
    """
    return torch.cumsum(_tensor(x), 0)


def linspace(start: Any, stop: Any, n: Any) -> torch.Tensor:
    """
    Return ``n`` evenly spaced points from ``start`` to ``stop``, inclusive.

    Examples
    --------
    >>> from physika.mathlib import linspace
    >>> linspace(0.0, 1.0, 3).tolist()
    [0.0, 0.5, 1.0]
    """
    n = int(n)
    start, stop = (v if isinstance(v, torch.Tensor) else torch.tensor(
        float(v), device=DEVICE) for v in (start, stop))
    steps = torch.arange(n, device=start.device) / builtins.max(n - 1, 1)
    return start + (stop - start) * steps


def _same_type(types: list, args: list, s: Substitution) -> Optional[Type]:
    """An elementwise function keeps the type of its argument."""
    return types[0] if types else T_REAL


def _extremum_type(types: list, args: list, s: Substitution) -> Optional[Type]:
    """One argument gives a number, two are compared elementwise."""
    if len(types) == 1:
        return T_REAL
    from physika.utils.type_checker_utils import broadcast_op
    return broadcast_op(types[0], types[1])


def size_of(node: Any) -> Any:
    """
    Size given by an argument, or a new variable if it is not a constant.

    Examples
    --------
    >>> from physika.mathlib import size_of
    >>> size_of(("num", 4)), size_of(("var", "n"))
    (4, n)
    """
    if isinstance(node, tuple) and node[0] == "num":
        return int(node[1])
    if isinstance(node, tuple) and node[0] == "var":
        return TDim(node[1])
    from physika.utils.types import new_dim
    return new_dim()


def _grid_type(types: list, args: list, s: Substitution) -> Optional[Type]:
    """``linspace(a, b, n)`` has ``n`` points."""
    return TTensor(((size_of(args[2]), "invariant"), ))


def _number_type(types: list, args: list, s: Substitution) -> Type:
    """A reduction of all elements gives a number."""
    return T_REAL


def _index_type(types: list, args: list, s: Substitution) -> Type:
    """An index is a natural number."""
    return T_NAT


_ELEMENTWISE = ("tan", "asin", "acos", "atan", "sinh", "cosh", "floor", "ceil",
                "sign", "conj", "erf", "log10")

# Type rule of each function that the generated code imports from here
TYPE_RULES: dict[str, TypeRule] = {
    **dict.fromkeys(_ELEMENTWISE, _same_type),
    "cumsum": _same_type,
    "min": _extremum_type,
    "max": _extremum_type,
    "argmin": _index_type,
    "argmax": _index_type,
    "prod": _number_type,
    "linspace": _grid_type,
}

# Number of arguments, where it is not one
ARITY: dict[str, tuple[int, ...]] = {
    "min": (1, 2),
    "max": (1, 2),
    "linspace": (3, )
}
