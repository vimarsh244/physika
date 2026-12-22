"""
Conversion of Python values to tensors on ``DEVICE``.

Generated code and ``physika.runtime`` create their tensors with these
functions. They live in their own module so that nothing defined elsewhere,
such as ``physika.runtime.print``, changes the names they use.
"""

from itertools import zip_longest
from typing import Any, Iterable, Optional, Union

import torch

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def phyk_tensor(x: Any, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
    """
    Return ``x`` as a tensor on ``DEVICE``.

    Every tensor that generated code builds from Python values goes through
    this function (or one of the ``phyk_*`` helpers based on it), so that it
    can be combined with other Physika tensors on a GPU.

    Parameters
    ----------
    x : Any
        Tensor, Python number or (nested) sequence of numbers.
    dtype : torch.dtype, optional
        Requested dtype. By default the dtype ``torch.as_tensor`` infers,
        so tensors keep theirs and Python integers stay integers.

    Returns
    -------
    torch.Tensor
        ``x`` itself when it already is a tensor with that dtype on
        ``DEVICE``. Moving a tensor keeps it differentiable.

    Examples
    --------
    >>> from physika.tensors import phyk_tensor
    >>> phyk_tensor(2).dtype
    torch.int64
    >>> phyk_tensor([1.0, 2.0]).shape
    torch.Size([2])
    """
    return torch.as_tensor(x, dtype=dtype, device=DEVICE)


def phyk_math_arg(x: Any) -> torch.Tensor:
    """
    Return ``x`` as a tensor on ``DEVICE`` that math functions accept.

    Same as ``phyk_tensor`` except that real Python numbers become the
    default floating point dtype. Complex numbers stay complex.

    Parameters
    ----------
    x : Any
        Tensor (dtype unchanged), sequence, or anything that converts to
        ``float`` or ``complex``.

    Returns
    -------
    torch.Tensor
        Tensor on ``DEVICE``.

    Examples
    --------
    >>> from physika.tensors import phyk_math_arg
    >>> phyk_math_arg(2).dtype
    torch.float32
    >>> phyk_math_arg(2j).dtype
    torch.complex64
    """
    if isinstance(x, (torch.Tensor, list, tuple)):
        return phyk_tensor(x)
    value: Union[float, complex]
    try:
        value = float(x)
    except TypeError:
        value = complex(x)
    return phyk_tensor(value)


def phyk_stack(elements: Iterable[Any],
               dtype: Optional[torch.dtype] = None) -> torch.Tensor:
    """
    Stack numbers and tensors into one differentiable tensor on ``DEVICE``.

    Parameters
    ----------
    elements : Iterable[Any]
        Numbers or tensors of equal shape.
    dtype : torch.dtype, optional
        Dtype the elements are converted to before stacking.

    Returns
    -------
    torch.Tensor
        Tensor with a new leading axis.

    Examples
    --------
    >>> import torch
    >>> from physika.tensors import phyk_stack
    >>> phyk_stack([1.0, torch.tensor(2.0)]).tolist()
    [1.0, 2.0]
    """
    return torch.stack([phyk_tensor(e, dtype) for e in elements])


def phyk_range(start: int, stop: int) -> Iterable[tuple[int, torch.Tensor]]:
    """
    Iterate over a loop index as a Python integer and as a tensor.

    All tensors come from one allocation on ``DEVICE``. Creating them one by
    one would copy a number to the GPU in every iteration.

    Parameters
    ----------
    start : int
        First index.
    stop : int
        End of the range (exclusive).

    Returns
    -------
    Iterable[tuple[int, torch.Tensor]]
        Pairs of the index and the same value as a 0-d tensor with the
        default dtype.

    Examples
    --------
    >>> from physika.tensors import phyk_range
    >>> [(k, j.item()) for k, j in phyk_range(1, 3)]
    [(1, 1.0), (2, 2.0)]
    """
    indices = torch.arange(start, max(start, stop), device=DEVICE)
    return zip(range(start, stop),
               indices.to(torch.get_default_dtype()).unbind(0))


def phyk_matmul(a: Any, b: Any) -> Any:
    """
    Compute ``a @ b`` without copying a broadcast stack of matrices.

    ``torch.matmul`` expands both operands to the common batch shape and may
    copy them there. For one matrix applied to a few vectors per batch entry
    (``[h, 1, n, n] @ [h, b, n, 1]``) the copy is ``n`` times larger than the
    result. ``torch.einsum`` moves the broadcast axis into the columns of the
    other operand instead.

    Parameters
    ----------
    a, b : Any
        Operands of ``@``.

    Returns
    -------
    Any
        ``a @ b``, up to floating point rounding.

    Examples
    --------
    >>> import torch
    >>> from physika.tensors import phyk_matmul
    >>> A = torch.eye(64).reshape(1, 1, 64, 64)
    >>> phyk_matmul(A, torch.ones(2, 16, 64, 1)).shape
    torch.Size([2, 16, 64, 1])
    """
    try:
        # numel(a) * numel(b) / columns(a) bounds the size of either operand
        # after expansion, so small products skip the exact check
        if (a.dim() > 2 and b.dim() > 2
                and a.numel() * b.numel() >= _MIN_BROADCAST_COPY * a.size(-1)
                and _broadcast_copy_dominates(a, b)):
            return torch.einsum("...ij,...jk->...ik", a, b)
    except AttributeError:
        pass  # not a tensor
    return a @ b


# Copying fewer elements than this is cheaper than the setup of einsum
_MIN_BROADCAST_COPY = 2**16


def _broadcast_copy_dominates(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Check if expanding an operand needs more memory than einsum does."""
    *batch_a, n, m = a.shape
    *batch_b, m_b, k = b.shape
    if batch_a == batch_b:
        return False
    if m != m_b or a.dtype != b.dtype:
        return False  # torch.matmul reports the error
    batch = 1
    for i, j in zip_longest(batch_a[::-1], batch_b[::-1], fillvalue=1):
        if i != j and 1 not in (i, j):
            return False
        batch *= max(i, j)
    # einsum makes a permuted copy of the other operand and of the result
    size_a, size_b, size_out = batch * n * m, batch * m * k, batch * n * k
    return ((a.numel() < size_a and size_a >= _MIN_BROADCAST_COPY
             and size_a > b.numel() + size_out)
            or (b.numel() < size_b and size_b >= _MIN_BROADCAST_COPY
                and size_b > a.numel() + size_out))


def phyk_params(*params: Any) -> tuple[torch.Tensor, ...]:
    """
    Convert distribution parameters to tensors on ``DEVICE``.

    ``torch.distributions`` samples on the device of its parameters, and
    on the CPU when they are Python numbers.

    Parameters
    ----------
    *params : Any
        Numbers or tensors. Numbers take the dtype of the floating point
        tensors they are combined with, or the default dtype.

    Returns
    -------
    tuple[torch.Tensor, ...]
        One tensor per parameter. Gradients flow to tensor parameters.

    Examples
    --------
    >>> from physika.tensors import phyk_params
    >>> mu, sigma = phyk_params(0.0, 1)
    >>> mu.dtype, sigma.dtype
    (torch.float32, torch.float32)
    """
    dtypes = [
        p.dtype for p in params
        if isinstance(p, torch.Tensor) and p.is_floating_point()
    ]
    dtype = dtypes[0] if dtypes else torch.get_default_dtype()
    for other in dtypes[1:]:
        dtype = torch.promote_types(dtype, other)
    return tuple(
        phyk_tensor(p, None if isinstance(p, torch.Tensor) else dtype)
        for p in params)


def _physika_index(value: Any) -> Any:
    """
    Keep tensor selectors intact and convert scalar positions to integers.

    Parameters
    ----------
    value : object
        A scalar position, tensor selector or new axis.

    Returns
    -------
    int or torch.Tensor or None
        A PyTorch index preserving the rank of singleton and empty vectors.
    """
    if value is None:
        return None
    if isinstance(value, torch.Tensor) and (value.ndim
                                            or value.dtype == torch.bool):
        return value
    return int(value)
