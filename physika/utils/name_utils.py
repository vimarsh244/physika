"""Find and rename the names a parsed Physika definition refers to.

Names are plain strings at fixed positions of the AST tuples, so the tables
below record which positions hold one. They decide what an imported
definition depends on, and which strings change when it is renamed.
"""

from __future__ import annotations

from typing import Any, Callable, Collection, Iterable

from physika.utils.ast_utils import (ASTNode, collect_grad_targets,
                                     typespec_dim_names)

# Top-level statements that declare a name and do nothing else, with the
# positions of the names.
DECLARATIONS: dict[str, tuple[int, ...]] = {
    "decl": (1, ),
    "unit_decl": (1, ),
    "assign": (1, ),
    "sample": (1, ),
    "typed_sample": (1, ),
    "dual_sample": (1, 3),
    "stmt_tuple_unpack": (1, ),
    "symbol_decl": (1, ),
    "symbol_decl_multi": (1, ),
    "function_decl": (1, ),
    "function_decl_multi": (1, ),
    "equation_decl": (1, ),
    "solve_decl": (1, ),
}

# Every node that binds a name in the scope it appears in.
_BINDERS: dict[str, tuple[int, ...]] = {
    **DECLARATIONS,
    "body_assign": (1, ),
    "body_decl": (1, ),
    "body_zeros_decl": (1, ),
    "body_tuple_unpack": (1, ),
    "body_for": (1, ),
    "body_for_range": (1, ),
    "body_for_accum": (1, ),
    "body_for_map": (1, ),
    "init_assign": (1, ),
    "loop_assign": (1, ),
    "loop_decl": (1, ),
    "loop_pluseq": (1, ),
    "loop_tuple_unpack": (1, ),
    "loop_for_range": (1, ),
    "for_assign": (1, ),
    "for_decl": (1, ),
    "for_pluseq": (1, ),
    "for_loop": (1, ),
    "for_loop_range": (1, ),
    "sample_expr": (1, ),
    "typed_sample_expr": (1, ),
}

# Statements that change an element of the array they name.
_ELEMENT_ASSIGNMENTS = ("index_assign", "index_assign_nd",
                        "for_index_assign_nd", "loop_index_assign_nd",
                        "loop_index_pluseq", "body_index_assign",
                        "body_index_assign_nd")

# Every position that holds a name, or a list of names.
_NAME_SLOTS: dict[str, tuple[int, ...]] = {
    **_BINDERS,
    "var": (1, ),
    "call": (1, ),
    "call_index": (1, ),
    "body_call": (1, ),
    "loop_call": (1, ),
    "for_call": (1, ),
    "index": (1, ),
    "indexN": (1, ),
    "index_assign": (1, 3),
    "index_assign_nd": (1, ),
    "body_index_assign": (1, ),
    "body_index_assign_nd": (1, ),
    "loop_index_pluseq": (1, ),
    "loop_index_assign_nd": (1, ),
    "for_index_assign_nd": (1, ),
    "struct_type": (1, ),
    "tangent": (1, ),
    # loop variable, and the arrays whose length sets the range
    "body_for": (1, 3),
    "for_loop": (1, 3),
}

_CALLS = ("call", "body_call", "loop_call")

# At the top level, a symbolic size can only refer to another declaration.
_SIZED_DECLARATIONS = ("decl", "unit_decl", "typed_sample", "dual_sample")

# ``resolve(name, is_size)`` gives the new name. ``is_size`` marks a symbolic
# size in a type annotation: it is a free dimension variable unless the
# definition also uses that name as a value.
Resolver = Callable[[str, bool], str]


def _flatten_names(slot: Any) -> list[str]:
    """Names in a slot: a name, or a list of names or (name, type) pairs."""
    if isinstance(slot, str):
        return [slot]
    if isinstance(slot, list):
        return [n[0] if isinstance(n, tuple) else n for n in slot]
    return []


def declared_names(stmt: ASTNode) -> list[str]:
    """
    Names a top-level statement declares, empty if it is not a declaration.

    Examples
    --------
    >>> from physika.utils.name_utils import declared_names
    >>> declared_names(("decl", "g", "ℝ", ("num", 9.81), 1))
    ['g']
    >>> declared_names(("expr", ("var", "g"), 2))
    []
    """
    if not (isinstance(stmt, tuple) and stmt):
        return []
    return [
        n for i in DECLARATIONS.get(stmt[0], ())
        for n in _flatten_names(stmt[i])
    ]


def bound_names(node: Any) -> set[str]:
    """
    Names assigned anywhere in ``node``, including loop variables.

    Examples
    --------
    >>> from physika.utils.name_utils import bound_names
    >>> loop = ("body_for_range", "k", ("num", 0), ("var", "n"),
    ...         [("loop_assign", "s", ("var", "k"))])
    >>> sorted(bound_names([loop]))
    ['k', 's']
    """
    names: set[str] = set()
    if isinstance(node, (list, tuple)):
        if isinstance(node, tuple) and node and isinstance(node[0], str):
            for i in _BINDERS.get(node[0], ()):
                names.update(_flatten_names(node[i]))
        for child in node:
            names |= bound_names(child)
    return names


def changed_names(node: Any) -> set[str]:
    """
    Names whose value ``node`` changes: assigned, or changed in place.

    Calls are not followed: a function can change an array it is given.

    Examples
    --------
    >>> from physika.utils.name_utils import changed_names
    >>> changed_names(("index_assign", "v", ("num", 0), ("num", 5.0), 2))
    {'v'}
    >>> changed_names(("expr", ("var", "v"), 3))
    set()
    """
    names = bound_names(node)
    if isinstance(node, (list, tuple)):
        if isinstance(node, tuple) and node:
            if node[0] in _ELEMENT_ASSIGNMENTS:
                names.add(node[1])
            elif node[0] in ("for_field_assign", "body_field_assign"):
                target = node[1]  # model.layer in model.layer.w = ...
                while isinstance(target, tuple) and target[0] != "var":
                    target = target[1]
                if isinstance(target, tuple):
                    names.add(target[1])
        for child in node:
            names |= changed_names(child)
    return names


class _Renamer:
    """Rebuild AST nodes with every name not in ``bound`` resolved."""

    def __init__(
        self,
        resolve: Resolver,
        bound: Collection[str] = (),
        methods: Collection[str] = (),
        sized: Collection[str] = ()
    ) -> None:
        self.resolve = resolve
        self.bound = frozenset(bound)
        self.methods = methods
        self.sized = sized

    def binding(self, names: Collection[str]) -> _Renamer:
        """The same renamer inside a scope that also binds ``names``."""
        return _Renamer(self.resolve, self.bound.union(names), self.methods,
                        self.sized)

    def name(self, name: str, is_size: bool = False) -> str:
        return name if name in self.bound else self.resolve(name, is_size)

    def names(self, slot: Any) -> Any:
        if isinstance(slot, str):
            return self.name(slot)
        if isinstance(slot, list):
            return [
                (self.name(n[0]),
                 self.visit(n[1])) if isinstance(n, tuple) else self.name(n)
                for n in slot
            ]
        return self.visit(slot)

    def size(self, dim: Any, is_size: bool) -> Any:
        # n, or an operation such as ("add_dim", "n", 1)
        if isinstance(dim, str):
            return self.name(dim, is_size)
        if isinstance(dim, tuple):
            return (dim[0], ) + tuple(self.size(d, is_size) for d in dim[1:])
        return dim

    def visit(self, node: Any, is_size: bool = True) -> Any:
        if isinstance(node, list):
            return [self.visit(n) for n in node]
        if not (isinstance(node, tuple) and node):
            return node
        tag = node[0]
        if tag == "tensor":
            return (tag, [(self.size(d[0], is_size),
                           d[1]) if isinstance(d, tuple) and len(d) == 2 else d
                          for d in node[1]])
        if tag == "unit_typed":
            return (tag, self.visit(node[1], is_size), node[2])
        if tag in ("for_expr", "for_expr_range"):
            return (tag, node[1], *map(self.visit, node[2:-1]),
                    self.binding([node[1]]).visit(node[-1]))
        if tag == "solve_block":
            inner = self.binding([local[1] for local in node[1]])
            return (tag, *map(inner.visit, node[1:3]), node[3])
        if tag in _CALLS and node[1] in self.methods:
            return (tag, node[1], self.visit(node[2]))
        slots = _NAME_SLOTS.get(tag, ()) if isinstance(tag, str) else ()
        sized = tag in self.sized
        return tuple(
            self.names(child) if i in slots else self.visit(child, not sized)
            for i, child in enumerate(node))


def rename_statement(stmt: ASTNode, resolve: Resolver) -> ASTNode:
    """
    Rename the names in a top-level statement.

    Examples
    --------
    >>> from physika.utils.name_utils import rename_statement
    >>> stmt = ("decl", "w", "ℝ", ("mul", ("var", "m"), ("var", "g")), 3)
    >>> rename_statement(stmt, lambda name, is_size: f"b__{name}")
    ('decl', 'b__w', 'ℝ', ('mul', ('var', 'b__m'), ('var', 'b__g')), 3)
    """
    return _Renamer(resolve, sized=_SIZED_DECLARATIONS).visit(stmt)


def rename_function(
    func_def: dict[str, Any],
    resolve: Resolver,
    bound: Iterable[str] = (),
    methods: Collection[str] = ()
) -> dict[str, Any]:
    """
    Rename what a function, or a method, takes from the enclosing scope.

    Parameters, the sizes in their types and assigned names are local to the
    function and keep their names.

    Parameters
    ----------
    func_def : dict
        Function or method definition built by the parser.
    resolve : Callable[[str, bool], str]
        Gives the new name, from the name and whether it is a symbolic size.
    bound : Iterable[str]
        More names that are not looked up in the enclosing scope.
    methods : Collection[str]
        Methods that the body can call by their bare name.

    Examples
    --------
    >>> from physika.utils.name_utils import rename_function
    >>> f = {"params": [("x", "ℝ")], "return_type": "ℝ", "statements": [],
    ...      "body": ("mul", ("var", "g"), ("var", "x"))}
    >>> rename_function(f, lambda name, is_size: f"b__{name}")["body"]
    ('mul', ('var', 'b__g'), ('var', 'x'))
    """
    params = func_def["params"]
    code = ("init_stmts", "loop_body", "statements", "body")
    local = set(bound) | {name for name, _ in params}
    for _, type_spec in params:
        local.update(typespec_dim_names(type_spec))
    for key in code:
        local |= bound_names(func_def.get(key))
    if "loop_var" in func_def:
        local.add(func_def["loop_var"])

    renamer = _Renamer(resolve, local, methods)
    renamed = dict(func_def)
    renamed["params"] = [(name, renamer.visit(t)) for name, t in params]
    for key in ("return_type", *code):
        if key in func_def:
            renamed[key] = renamer.visit(func_def[key])
    if "loop_indexed_arrays" in func_def:
        renamed["loop_indexed_arrays"] = renamer.names(
            func_def["loop_indexed_arrays"])
    return renamed


def rename_class(class_def: dict[str, Any],
                 resolve: Resolver) -> dict[str, Any]:
    """
    Rename what a class takes from the enclosing scope.

    Methods see the constructor parameters, the fields and their sizes, and
    can call each other, without ``this``.

    Examples
    --------
    >>> from physika.utils.name_utils import rename_class
    >>> area = {"name": "area", "params": [], "return_type": "ℝ",
    ...         "statements": [],
    ...         "body": ("mul", ("var", "π"), ("call", "sq", [("var", "r")]))}
    >>> disk = {"class_params": [("r", "ℝ")], "fields": [],
    ...         "methods": [area]}
    >>> disk = rename_class(disk, lambda name, is_size: f"b__{name}")
    >>> disk["methods"][0]["body"]
    ('mul', ('var', 'b__π'), ('call', 'b__sq', [('var', 'r')]))
    """
    members = class_def["class_params"] + class_def["fields"]
    methods = class_def["methods"]
    member_names = {"this"} | {name for name, _ in members}
    for _, type_spec in members:
        member_names.update(typespec_dim_names(type_spec))
    # A method can differentiate with respect to a parameter of λ.
    forward = {
        name
        for m in methods if m["name"] == "λ" for name, _ in m["params"]
    }
    method_names = {m["name"] for m in methods}

    types = _Renamer(resolve, member_names)
    renamed = dict(class_def)
    for key in ("class_params", "fields"):
        renamed[key] = [(name, types.visit(t)) for name, t in class_def[key]]
    renamed["methods"] = []
    for method in methods:
        targets: set[str] = set()
        collect_grad_targets([method["statements"], method["body"]], targets)
        renamed["methods"].append(
            rename_function(method, resolve,
                            member_names | (targets & forward), method_names))
    return renamed


def rename_definition(entry: dict[str, Any],
                      resolve: Resolver) -> dict[str, Any]:
    """Rename a function or class entry of the parser's symbol table."""
    rename = rename_class if entry["type"] == "class" else rename_function
    return {**entry, "value": rename(entry["value"], resolve)}


def _used_names(rename: Callable[[Any, Resolver], Any], node: Any) -> set[str]:
    used: set[str] = set()

    def record(name: str, is_size: bool) -> str:
        if not is_size:
            used.add(name)
        return name

    rename(node, record)
    return used


def names_used_by_statement(stmt: ASTNode) -> set[str]:
    """
    Names a top-level declaration computes its value from.

    Examples
    --------
    >>> from physika.utils.name_utils import names_used_by_statement
    >>> stmt = ("decl", "y", "ℝ", ("call", "f", [("var", "x")]), 1)
    >>> sorted(names_used_by_statement(stmt))
    ['f', 'x']
    """
    assert isinstance(stmt, tuple)
    declared = DECLARATIONS[stmt[0]]
    return _used_names(
        rename_statement,
        tuple(None if i in declared else c for i, c in enumerate(stmt)))


def names_used_by_definition(entry: dict[str, Any]) -> set[str]:
    """
    Names a function or class takes from the enclosing scope.

    ``entry`` is its symbol table entry. Free symbolic sizes are not included.

    Examples
    --------
    >>> from physika.utils.name_utils import names_used_by_definition
    >>> f = {"params": [("x", ("tensor", [("n", "invariant")]))],
    ...      "return_type": "ℝ", "statements": [],
    ...      "body": ("mul", ("var", "g"), ("call", "sum", [("var", "x")]))}
    >>> sorted(names_used_by_definition({"type": "function", "value": f}))
    ['g', 'sum']
    """
    return _used_names(rename_definition, entry)
