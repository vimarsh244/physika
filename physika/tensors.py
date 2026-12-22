"""
Conversion of Python values to tensors on ``DEVICE``.

Generated code and ``physika.runtime`` create their tensors with these
functions. They live in their own module so that nothing defined elsewhere,
such as ``physika.runtime.print``, changes the names they use.
"""

from typing import Any, Iterable, Optional, Union

import torch
import torch.nn as nn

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


def _has_tensor(x: Any) -> bool:
    """Return True if ``x`` is a tensor or a list containing one."""
    if isinstance(x, (list, tuple)):
        return any(_has_tensor(e) for e in x)
    return isinstance(x, torch.Tensor)


def phyk_array(x: Any) -> torch.Tensor:
    """
    Convert a value declared ``ℝ[…]`` or ``ℂ[…]``.

    Real values become the default floating point dtype. Complex values
    become the complex dtype of the same precision, so their imaginary part
    is never dropped (the AST does not record whether an array was declared
    ``ℝ[…]`` or ``ℂ[…]``).

    Parameters
    ----------
    x : Any
        Tensor, number or (nested) list of numbers and tensors.

    Returns
    -------
    torch.Tensor
        Tensor on ``DEVICE``, differentiable with respect to the tensors
        in ``x``.

    Raises
    ------
    TypeError
        If ``x`` is a list of tensors with different shapes, such as the
        gradients of several parameters.

    Examples
    --------
    >>> from physika.tensors import phyk_array
    >>> phyk_array([1, 2]).dtype
    torch.float32
    >>> phyk_array([1.0, 2j]).dtype
    torch.complex64
    """
    if isinstance(x, (list, tuple)) and _has_tensor(x):
        elements = [phyk_array(e) for e in x]
        shapes = [tuple(e.shape) for e in elements]
        if len(set(shapes)) > 1:
            raise TypeError(
                "a list of tensors with different shapes "
                f"({', '.join(map(str, shapes))}) is not an ℝ[…] array; "
                "declare it as `list`")
        return torch.stack(elements)
    value = phyk_tensor(x)
    return value.to(
        torch.tensor(1j).dtype if value.is_complex() else torch.
        get_default_dtype())


def phyk_real(x: Any) -> torch.Tensor:
    """
    Convert a value declared ``ℝ`` to the default dtype on ``DEVICE``.

    Parameters
    ----------
    x : Any
        Number or tensor.

    Returns
    -------
    torch.Tensor
        Real, differentiable tensor.

    Raises
    ------
    TypeError
        If ``x`` is complex: converting it would drop the imaginary part.

    Examples
    --------
    >>> from physika.tensors import phyk_real
    >>> phyk_real(2)
    tensor(2.)
    """
    value = phyk_array(x)
    if value.is_complex():
        raise TypeError("a complex value was given where ℝ is declared; "
                        "declare ℂ, or take real(…) or abs(…)")
    return value


def phyk_complex(x: Any) -> torch.Tensor:
    """
    Convert a value declared ``ℂ`` to a complex tensor on ``DEVICE``.

    Parameters
    ----------
    x : Any
        Number or tensor, real or complex.

    Returns
    -------
    torch.Tensor
        Differentiable tensor with the complex dtype that matches the
        default floating point dtype.

    Examples
    --------
    >>> from physika.tensors import phyk_complex
    >>> phyk_complex(3.0 + 4j)
    tensor(3.+4.j)
    >>> phyk_complex(2).dtype
    torch.complex64
    """
    return phyk_array(x).to(torch.tensor(1j).dtype)


def phyk_list(x: Iterable[Any]) -> Union[nn.ModuleList, torch.Tensor, list]:
    """
    Convert a constructor argument declared ``list``.

    Parameters
    ----------
    x : Iterable[Any]
        Numbers, tensors, class instances or other values.

    Returns
    -------
    nn.ModuleList or torch.Tensor or list
        A ``ModuleList`` if ``x`` contains instances, a tensor if it only
        contains scalars, else a list. Tensors with axes are not stacked,
        because the entries of a list may have different shapes.

    Examples
    --------
    >>> import torch
    >>> from physika.tensors import phyk_list
    >>> phyk_list([1.0, 2.0])
    tensor([1., 2.])
    >>> [e.dim() for e in phyk_list([torch.ones(2, 3), torch.ones(3)])]
    [2, 1]
    """
    elements = list(x)
    if any(isinstance(e, nn.Module) for e in elements):
        return nn.ModuleList(elements)
    if all(
            isinstance(e, (int, float, complex)) or (
                isinstance(e, torch.Tensor) and e.dim() == 0)
            for e in elements):
        return phyk_array(elements)
    return elements


def phyk_grad_target(x: torch.Tensor) -> torch.Tensor:
    """
    Return ``x`` such that ``∇(…, x)`` can differentiate with respect to it.

    Parameters
    ----------
    x : torch.Tensor
        Floating point or complex tensor.

    Returns
    -------
    torch.Tensor
        ``x`` itself when it already takes part in differentiation, else a
        new leaf. The caller's tensor is not modified.

    Examples
    --------
    >>> import torch
    >>> from physika.tensors import phyk_grad_target
    >>> x = torch.tensor(2.0)
    >>> phyk_grad_target(x).requires_grad, x.requires_grad
    (True, False)
    """
    return x if x.requires_grad else x.detach().requires_grad_(True)


def phyk_set_field(obj: Any, name: str, value: Any) -> None:
    """
    Assign ``obj.name = value`` from outside the class of ``obj``.

    ``nn.Module`` only accepts tensors for buffers and refuses to replace a
    parameter. Numbers are therefore converted to tensors, and parameters
    are updated in place.

    Parameters
    ----------
    obj : Any
        Instance of a Physika class.
    name : str
        Field name.
    value : Any
        New value.

    Examples
    --------
    >>> import torch
    >>> from physika.tensors import phyk_set_field
    >>> m = torch.nn.Module()
    >>> m.register_buffer("t", torch.tensor(0.0))
    >>> phyk_set_field(m, "t", 2.0)
    >>> m.t
    tensor(2.)
    """
    parameter = getattr(obj, "_parameters", {}).get(name)
    buffer = getattr(obj, "_buffers", {}).get(name)
    if parameter is not None:
        with torch.no_grad():
            parameter.copy_(phyk_tensor(value))
        return
    if buffer is not None:
        if buffer.is_complex():
            value = phyk_complex(value)
        elif buffer.dim() == 0:
            value = phyk_real(value)
        else:
            value = phyk_array(value)
        if buffer.requires_grad:
            value = phyk_grad_target(value)
    elif (isinstance(getattr(obj, name, None), torch.Tensor)
          and isinstance(value, (int, float, complex))):
        # fields of a class without a constructor are plain tensors
        value = phyk_array(value)
    setattr(obj, name, value)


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
