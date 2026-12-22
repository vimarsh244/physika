"""Keep functions of a program apart from the builtins of the same name.

The type checker, the CIC elaborator, the equation solver and the code
generator recognise builtins by name. A program can define a function with one
of these names, and its calls must reach that function. ``rename_functions``
gives such functions another name in the AST, so no later stage has to tell
the two apart.
"""

from __future__ import annotations

from typing import Any, Collection, Mapping

from physika.utils.macro_utils import all_names, fresh_name
from physika.utils.type_checker_utils import CODEGEN_FUNCTIONS, bound_names

# Every name that a later stage gives a meaning of its own. ``reshape`` and
# ``concat`` are not here: a definition already replaces them everywhere.
BUILTIN_NAMES = CODEGEN_FUNCTIONS | {
    # type checker, units and solver
    "tan", "tanh", "imag", "atan2", "len", "deriv", "d_dx", "D",
    # training and plotting
    "train", "evaluate", "simulate", "animate",
    # constants of the CIC environment
    "cons", "Nat", "Int", "Bool", "Fin", "Vec", "Prod", "DimVec", "Quantity",
    "Real", "dim_mul", "dim_div", "dim_pow", "instOfNatNat", "instOfNatReal",
    # Python names in the generated code
    "int", "float", "range", "isinstance", "print", "set", "str",
    "zip", "any", "super", "torch", "nn", "optim", "re", "sp", "DEVICE",
    "compute_grad"
}  # yapf: disable

PREFIX = "user__"

_CALLS = ("call", "call_index", "body_call", "loop_call", "for_call")


class Notation(str):
    """
    Name of the builtin that a symbol stands for.

    ``|x|``, ``∑(x)``, ``∇(f, x)`` and the length in ``for i → x[i]`` are
    parsed to calls of ``abs``, ``sum``, ``grad`` and ``len``. They keep that
    meaning if the program defines a function of that name, so that
    ``def abs(x: ℝ): ℝ: return |x|`` does not call itself. Everywhere else
    this is the plain name.

    Examples
    --------
    >>> from physika.utils.user_functions import Notation
    >>> ("call", Notation("abs"), [("var", "x")])
    ('call', 'abs', [('var', 'x')])
    """


def _callable_names(params: list, stmts: list,
                    classes: Collection[str]) -> set[str]:
    """
    Variables that can be called: functions and class instances.

    Examples
    --------
    >>> from physika.utils.user_functions import _callable_names
    >>> params = [("f", ("func_type", "ℝ", "ℝ")), ("x", "ℝ")]
    >>> stmts = [("body_assign", "net", ("call", "Net", []))]
    >>> sorted(_callable_names(params, stmts, {"Net"}))
    ['f', 'net']
    """
    kinds = ("func_type", "struct_type")
    names = {
        n
        for n, spec in params if isinstance(spec, tuple) and spec[0] in kinds
    }
    for name, value in bound_names(stmts):
        if (isinstance(value, tuple) and value[0] == "call"
                and value[1] in classes):
            names.add(name)
    return names


def _rename(node: Any, names: Mapping[str, str], variables: Collection[str],
            callables: Collection[str]) -> Any:
    """
    Rename the functions in ``names`` where ``node`` calls or passes them.

    ``variables`` hide a function that is used as a value, and ``callables``
    also hide it in calls.
    """
    if isinstance(node, dict):
        return {
            k: _rename(v, names, variables, callables)
            for k, v in node.items()
        }
    if isinstance(node, list):
        return [_rename(n, names, variables, callables) for n in node]
    if not (isinstance(node, tuple) and node):
        return node
    tag = node[0]
    if tag == "var" and node[1] in names and node[1] not in variables:
        return ("var", names[node[1]])
    if tag in ("for_expr", "for_expr_range"):
        inner = {*variables, node[1]}
        return (*(_rename(n, names, variables, callables) for n in node[:-1]),
                _rename(node[-1], names, inner, callables))
    rest = tuple(_rename(n, names, variables, callables) for n in node[1:])
    if (tag in _CALLS and node[1] in names and node[1] not in callables
            and not isinstance(node[1], Notation)):
        rest = (names[node[1]], *rest[1:])
    return (tag, *rest)


def _rename_body(definition: dict, names: Mapping[str, str],
                 variables: Collection[str], callables: Collection[str],
                 classes: Collection[str]) -> dict:
    """Rename the functions that the code of a function or method uses."""
    params = definition["params"]
    code = {
        k: v
        for k, v in definition.items()
        if k in ("statements", "body", "init_stmts", "loop_body")
    }
    stmts = [s for v in code.values() if isinstance(v, list) for s in v]
    local = {n for n, _ in params} | {n for n, _ in bound_names(stmts)}
    if "loop_var" in definition:
        local.add(definition["loop_var"])
    called = _callable_names(params, stmts, classes)
    return {
        **definition,
        **_rename(code, names, {*variables, *local}, {*callables, *called})
    }


def rename_functions(unified: dict[str, Any],
                     names: Mapping[str, str]) -> dict[str, Any]:
    """
    Rename functions of a program, with every use of them.

    A variable, parameter or field with the name of the function keeps its
    name. It hides the function where the name is a value. A call still
    reaches the function, unless the variable is a function or a class
    instance: ``sum = 0.0`` followed by ``sum(x)`` can only mean the function.

    Parameters
    ----------
    unified : dict
        Unified AST with the keys ``"functions"``, ``"classes"`` and
        ``"program"``.
    names : Mapping[str, str]
        New name of each function to rename.

    Returns
    -------
    dict
        New unified AST. A renamed function has its name in the program under
        ``"source_name"``.

    Examples
    --------
    >>> from physika.utils.user_functions import rename_functions
    >>> f = {"params": [("x", "ℝ")], "return_type": "ℝ", "statements": [],
    ...      "body": ("add", ("var", "x"), ("num", 1.0))}
    >>> unified = {"functions": {"exp": f}, "classes": {},
    ...            "program": [("expr", ("call", "exp", [("num", 2.0)]), 1)]}
    >>> renamed = rename_functions(unified, {"exp": "user__exp"})
    >>> list(renamed["functions"])
    ['user__exp']
    >>> renamed["program"]
    [('expr', ('call', 'user__exp', [('num', 2.0)]), 1)]
    """
    if not names:
        return unified
    classes = unified["classes"]
    variables: set[str] = set()
    callables: set[str] = set()
    program = []
    for stmt in unified["program"]:
        if stmt[0] in ("func_def", "class_def"):
            program.append((stmt[0], names.get(stmt[1], stmt[1])))
            continue
        # A statement assigns its name after its value is computed.
        program.append(_rename(stmt, names, variables, callables))
        variables |= {n for n, _ in bound_names([stmt])}
        callables |= _callable_names([], [stmt], classes)

    functions = {}
    for name, func_def in unified["functions"].items():
        renamed = _rename_body(func_def, names, variables, callables, classes)
        if name in names:
            renamed["source_name"] = name
        functions[names.get(name, name)] = renamed

    new_classes = {}
    for name, class_def in classes.items():
        members = class_def["class_params"] + class_def["fields"]
        fields = {n for n, _ in members}
        called = _callable_names(members, [], classes)
        new_classes[name] = {
            **class_def, "methods": [
                _rename_body(m, names, variables | fields, callables | called,
                             classes) for m in class_def["methods"]
            ]
        }
    return {
        **unified, "functions": functions,
        "classes": new_classes,
        "program": program
    }


def separate_builtins(unified: dict[str, Any]) -> dict[str, Any]:
    """
    Rename the functions of a program that have the name of a builtin.

    Examples
    --------
    >>> from physika.utils.user_functions import separate_builtins
    >>> f = {"params": [], "statements": [], "body": ("num", 1.0)}
    >>> unified = {"functions": {"mean": f, "g": f}, "classes": {},
    ...            "program": []}
    >>> list(separate_builtins(unified)["functions"])
    ['user__mean', 'g']
    """
    clashes = [n for n in unified["functions"] if n in BUILTIN_NAMES]
    if not clashes:
        return unified
    taken = all_names(unified, set())
    return rename_functions(
        unified, {n: unused_name(PREFIX + n, taken)
                  for n in clashes})


def unused_name(name: str, taken: set[str]) -> str:
    """
    ``name``, with a number added if it is in ``taken``.

    Examples
    --------
    >>> from physika.utils.user_functions import unused_name
    >>> unused_name("user__exp", set()), unused_name("f", {"f"})
    ('user__exp', 'f_1')
    """
    if name in taken:
        return fresh_name(name, taken)
    taken.add(name)
    return name


def with_source_names(messages: list[str], unified: dict[str,
                                                         Any]) -> list[str]:
    """
    Write renamed functions in ``messages`` as the program does.

    Examples
    --------
    >>> from physika.utils.user_functions import with_source_names
    >>> unified = {"functions": {"user__exp": {"source_name": "exp"}}}
    >>> with_source_names(["In function 'user__exp': ..."], unified)
    ["In function 'exp': ..."]
    """
    for name, func_def in unified["functions"].items():
        if "source_name" in func_def:
            messages = [
                m.replace(name, func_def["source_name"]) for m in messages
            ]
    return messages
