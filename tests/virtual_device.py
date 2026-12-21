"""
Detect CPU/GPU mixing in generated code on a machine without a GPU.

``run_on_virtual_gpu`` replaces ``physika.runtime.DEVICE`` with a marker
device (``cpu:1``) and tags every tensor with the device it would live on.
Computation still happens on the CPU. Operations that CUDA would reject
because their operands are on different devices are recorded.
"""

import traceback
from typing import Any, List, Optional

import torch
import torch.nn as nn
from torch.overrides import TorchFunctionMode

import physika.runtime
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
    "__setitem__", "index_put", "_has_compatible_shallow_copy_type"
}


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
        return super().__enter__()

    def __exit__(self, *exc_info):
        setattr(nn.Parameter, "__new__", staticmethod(self.new_parameter))
        return super().__exit__(*exc_info)

    def record(self, name: str, tensors: List[torch.Tensor]) -> None:
        """Remember the failing operation and the line that ran it."""
        where = "?"
        for frame in traceback.extract_stack():
            if frame.filename == SOURCE_NAME and frame.lineno:
                where = self.lines[frame.lineno - 1].strip()
            elif frame.filename == physika.runtime.__file__:
                where = f"runtime.py:{frame.lineno}: {frame.line}"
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
        if {CPU, GPU} <= places and name not in MIXED_OPS:
            if name in STRICT_OPS or any(
                    location(t) == CPU and t.dim() > 0 for t in inputs):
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
        Used to replace ``physika.runtime.DEVICE``.
    cic : bool
        Use the terms verified by the CIC elaborator, as the CLI does.

    Returns
    -------
    tuple
        The namespace of the program and the list of recorded mismatches.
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
    return exec_on_virtual_gpu(code, monkeypatch)


def exec_on_virtual_gpu(code: str, monkeypatch) -> tuple:
    """Run generated code; see ``run_on_virtual_gpu``."""
    monkeypatch.setattr(physika.runtime, "DEVICE", VIRTUAL_GPU)
    # The CLI also runs programs in the namespace of the runtime
    namespace: dict = dict(vars(physika.runtime))
    with VirtualDevice(code) as mode:
        exec(compile(code, SOURCE_NAME, "exec"), namespace)
    return namespace, mode.mismatches
