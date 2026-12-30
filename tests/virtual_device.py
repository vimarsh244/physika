"""
Detect CPU/GPU mixing in generated code on a machine without a GPU.

``run_on_virtual_gpu`` replaces ``DEVICE`` with a marker device (``cpu:1``)
and tags every tensor with the device it would live on. Computation still
happens on the CPU. Operations that CUDA would reject because their operands
are on different devices are recorded.
"""

import ast
import functools
import re
import traceback
from typing import Any, List, Optional, Set

import torch
import torch.nn as nn
from torch.overrides import TorchFunctionMode

import physika.runtime
import physika.tensors
from physika.codegen import from_ast_to_torch
from physika.core.elab.elab import Elab
from physika.core.inductive import mk_builtin_env

VIRTUAL_GPU = torch.device("cpu", 1)
GPU, CPU = "gpu", "cpu"
SOURCE_NAME = "<physika>"

# A CPU tensor without dimensions may be mixed with GPU tensors in
# elementwise operations, but not in these.
STRICT_OPS = {
    "cat", "stack", "hstack", "vstack", "column_stack", "matmul", "mm", "bmm",
    "mv", "dot", "einsum", "linear", "outer", "cross", "kron", "tensordot",
    "index_select", "gather", "scatter", "normal", "__matmul__", "__rmatmul__"
}
# Copies between devices, metadata and indexing with CPU indices are fine.
MIXED_OPS = {
    "to", "copy_", "data", "grad", "broadcast_tensors", "__getitem__",
    "_has_compatible_shallow_copy_type"
}
# These write a value into a tensor. Their indices may be on the CPU.
INDEXED_WRITES = {"__setitem__", "index_put", "index_put_"}
# Tensors made inside these transforms do not reach the torch function mode
TRANSFORMS = ("jacrev", "jacfwd", "hessian", "grad", "vmap")


def location(tensor: torch.Tensor) -> Optional[str]:
    """``"gpu"``, ``"cpu"`` or ``None`` when the harness did not see it."""
    return getattr(tensor, "_virtual_location", None)


def _tag(tensor: torch.Tensor, where: Optional[str]) -> None:
    setattr(tensor, "_virtual_location", where)


def _tensors(value: Any) -> List[torch.Tensor]:
    if isinstance(value, torch.Tensor):
        return [value]
    if isinstance(value, dict):
        value = list(value.values())
    if isinstance(value, (list, tuple)):
        return [t for item in value for t in _tensors(item)]
    return []


def _device_location(device: Any) -> Optional[str]:
    if isinstance(device, torch.Tensor):
        return location(device)
    if isinstance(device, (str, torch.device)):
        return GPU if torch.device(device) == VIRTUAL_GPU else CPU
    return None


def _tagging_transform(transform: Any) -> Any:
    """Wrap e.g. ``torch.func.jacrev`` to locate the tensors it returns."""

    @functools.wraps(transform)
    def wrapped(func, *options, **named_options):
        transformed = transform(func, *options, **named_options)

        def call(*args, **kwargs):
            out = transformed(*args, **kwargs)
            inputs = {location(t) for t in _tensors(args) + _tensors(kwargs)}
            for result in _tensors(out):
                if location(result) is None and len(inputs) == 1:
                    _tag(result, *inputs)
            return out

        return call

    return wrapped


def _is_advanced_index(index: Any) -> bool:
    """Whether ``tensor[index] = value`` calls ``index_put_``, not ``copy_``"""
    if isinstance(index, tuple):
        return any(map(_is_advanced_index, index))
    if isinstance(index, torch.Tensor):
        return index.dim() > 0 or index.dtype == torch.bool
    return isinstance(index, (list, bool))


def _is_rejected(name: str, args: tuple, inputs: List[torch.Tensor]) -> bool:
    """Whether CUDA rejects an operation on CPU and GPU tensors."""
    if name in MIXED_OPS:
        return False
    if name in INDEXED_WRITES:
        target, index, value = args[:3]
        if name == "__setitem__" and not _is_advanced_index(index):
            return False
        return (isinstance(value, torch.Tensor) and value.dim() > 0
                and location(value) != location(target))
    if name in STRICT_OPS or any(
            location(t) == CPU and t.dim() > 0 for t in inputs):
        return True
    # x += y and x.add_(y) cannot store a GPU result in a CPU tensor
    in_place = (re.fullmatch(r"[a-z].*[^_]_|__i(?!nvert).+__", name)
                is not None)
    return in_place and location(args[0]) == CPU


class VirtualDevice(TorchFunctionMode):
    """Track tensor locations and record operations CUDA would reject."""

    def __init__(self, source: str = "") -> None:
        super().__init__()
        self.lines = source.splitlines()
        self.mismatches: List[str] = []

    def __enter__(self):
        # nn.Parameter copies no attributes and is not a torch function
        self.new_parameter = nn.Parameter.__new__

        def tagged(cls, data=None, requires_grad=True):
            parameter = self.new_parameter(cls, data, requires_grad)
            if data is not None:
                _tag(parameter, location(data))
            return parameter

        setattr(nn.Parameter, "__new__", staticmethod(tagged))
        self.transforms = {
            name: getattr(torch.func, name)
            for name in TRANSFORMS
        }
        for name, transform in self.transforms.items():
            setattr(torch.func, name, _tagging_transform(transform))
        return super().__enter__()

    def __exit__(self, *exc_info):
        setattr(nn.Parameter, "__new__", staticmethod(self.new_parameter))
        for name, transform in self.transforms.items():
            setattr(torch.func, name, transform)
        return super().__exit__(*exc_info)

    def record(self, name: str, tensors: List[torch.Tensor]) -> None:
        """Remember the failing operation and the line that ran it."""
        where = "?"
        for frame in traceback.extract_stack():
            if frame.filename == SOURCE_NAME and frame.lineno:
                where = self.lines[frame.lineno - 1].strip()
            elif frame.filename in (physika.runtime.__file__,
                                    physika.tensors.__file__):
                where = f"{frame.filename}:{frame.lineno}: {frame.line}"
        shapes = [(location(t), tuple(t.shape)) for t in tensors]
        message = f"{name}{shapes} in {where}"
        if message not in self.mismatches:
            self.mismatches.append(message)

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        name = getattr(func, "__name__", str(func))
        if name in ("__get__", "__set__"):
            attribute = getattr(getattr(func, "__self__", None), "__name__",
                                "")
            if name == "__set__":
                out = func(*args, **kwargs)
                if isinstance(args[1], torch.Tensor):
                    _tag(args[0], location(args[1]))
                return out
            name = attribute
            if name == "device":
                where = location(args[0])
                return VIRTUAL_GPU if where == GPU else torch.device("cpu")

        inputs = _tensors(args) + _tensors(kwargs)
        places = {location(t) for t in inputs}
        if {CPU, GPU} <= places and _is_rejected(name, args, inputs):
            self.record(name, inputs)
        if name in ("numpy", "__array__") and location(args[0]) == GPU:
            self.record(name, inputs)

        out = func(*args, **kwargs)

        if name == "broadcast_tensors":
            for result, source in zip(out, inputs):
                _tag(result, location(source))
            return out
        target = None
        if name == "cpu":
            target = CPU
        elif kwargs.get("device") is not None:
            target = _device_location(kwargs["device"])
        elif name == "to":
            target = next(filter(None, map(_device_location, args[1:])), None)
        if target is None:
            if GPU in places:
                target = GPU
            elif inputs:
                target = CPU if CPU in places else None
            else:
                target = CPU
        for result in _tensors(out):
            if (any(result is t for t in inputs)
                    and location(result) not in (None, target)
                    and not isinstance(result, nn.Parameter)):
                # A real transfer returns a new tensor; keep the old tag.
                with torch._C.DisableTorchFunction():
                    out = result = result.view_as(result)
            _tag(result, target)
        return out


# Functions that create a tensor on the CPU unless told otherwise
FACTORIES = {
    "tensor", "as_tensor", "zeros", "ones", "full", "eye", "empty", "arange",
    "linspace", "rand", "randn", "randint", "normal"
}


def unplaced_tensors(code: str) -> List[str]:
    """
    Find the calls in generated code that create a tensor on the CPU.

    A misplaced number does not always fail when it runs, because CUDA
    accepts CPU tensors without dimensions in arithmetic. Dtype lookups
    (``torch.tensor(1j).dtype``) and the indices of ``index_put`` are fine.
    """
    allowed: Set[ast.AST] = set()
    found = []
    for node in ast.walk(ast.parse(code)):
        # ast.walk visits parents first
        if isinstance(node, ast.Attribute) and node.attr == "dtype":
            allowed.add(node.value)
        if not (isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)):
            continue
        if node.func.attr == "index_put":
            allowed.update(ast.walk(node.args[0]))
        owner = ast.unparse(node.func.value)
        if owner == "torch" and node.func.attr in FACTORIES:
            placed = any(k.arg == "device" for k in node.keywords)
        elif owner == "torch.distributions":
            placed = ast.unparse(node).startswith(
                f"{owner}.{node.func.attr}(*phyk_params(")
        else:
            continue
        if not placed and node not in allowed:
            found.append(ast.unparse(node))
    return found


def run_on_virtual_gpu(unified_ast: dict,
                       monkeypatch,
                       cic: bool = True) -> tuple:
    """
    Generate and run a program as if ``DEVICE`` was a GPU.

    Parameters
    ----------
    unified_ast : dict
        Output of ``build_unified_ast``.
    monkeypatch : pytest.MonkeyPatch
        Used to replace ``DEVICE``.
    cic : bool
        Use the terms verified by the CIC elaborator, as the CLI does.

    Returns
    -------
    tuple
        The namespace of the program, and the list of recorded mismatches
        and ``unplaced_tensors``.
    """
    options = {}
    if cic:
        elab = Elab(mk_builtin_env())
        result = elab.elaborate(unified_ast)
        options = {
            key: result.get(key)
            for key in ("resolved_bodies", "resolved_methods",
                        "resolved_program", "resolved_program_fvar_names")
        }
        options["cic_env"] = elab.state.env
    code = from_ast_to_torch(unified_ast, print_code=False, **options)
    namespace, mismatches = exec_on_virtual_gpu(code, monkeypatch)
    return namespace, mismatches + unplaced_tensors(code)


def exec_on_virtual_gpu(code: str, monkeypatch) -> tuple:
    """Run generated code; see ``run_on_virtual_gpu``."""
    for module in (physika.runtime, physika.tensors):
        monkeypatch.setattr(module, "DEVICE", VIRTUAL_GPU)
    # The CLI also runs programs in the namespace of the runtime
    namespace: dict = dict(vars(physika.runtime))
    with VirtualDevice(code) as mode:
        exec(compile(code, SOURCE_NAME, "exec"), namespace)
    return namespace, mode.mismatches
