"""Reject two spellings of one generated name.

``x̄`` and ``x_bar`` both become ``x_bar`` in the generated code, and Python
itself reads ``𝘓`` and ``L`` as one identifier (NFKC normalisation). If both
are used where Python has one variable, one silently takes the place of the
other. In separate scopes they do not meet, and both can be used. ``x²`` and
``x_sq`` are not two spellings: they always mean the same variable.
"""

from typing import Any, Iterable, Iterator, Optional

from physika.utils.lexer_utils import Name, python_name

# Nodes whose first item is a name they read, not one they bind.
_READS = ("var", "call", "call_index", "index", "indexN", "body_call",
          "loop_call", "for_call", "index_assign", "index_assign_nd",
          "for_index_assign_nd", "loop_index_assign_nd", "loop_index_pluseq",
          "body_index_assign", "body_index_assign_nd", "struct_type",
          "tangent")
# Nodes with an object and the name of one of its fields or methods.
_ATTRIBUTES = ("field_access", "method_call", "body_field_assign",
               "for_field_assign")
# Position of an item to skip: units, which are not variables, and the arrays
# a loop runs over, which its body reads.
_SKIPPED = {
    "unit_typed": 2,
    "unit_decl": 3,
    "solve_block": 3,
    "body_for": 3,
    "for_loop": 3,
}


def _names(node: Any, sizes_bind: bool = False) -> Iterator[tuple[Name, bool]]:
    """
    The variables in an AST node, and whether the node binds each.

    A parameter type binds its symbolic sizes (``n`` in ``x: ℝ[n]``), as the
    generated function reads them from the argument.
    """
    if isinstance(node, Name):
        yield node, True
    elif isinstance(node, list):
        for child in node:
            yield from _names(child, sizes_bind)
    elif isinstance(node, tuple) and node:
        tag = node[0]
        if tag == "tensor":
            for name, _ in _names(node[1]):
                yield name, sizes_bind
            return
        for i, child in enumerate(node):
            if tag in _ATTRIBUTES and i == 2 or i == _SKIPPED.get(tag):
                continue
            if tag in _READS and i == 1 and isinstance(child, Name):
                yield child, False
            else:
                yield from _names(child, sizes_bind)


def _attributes(node: Any) -> Iterator[tuple[Name, bool]]:
    """Names after a dot, and whether the object is ``this``."""
    if isinstance(node, dict):
        node = list(node.values())
    if isinstance(node, (list, tuple)):
        if (isinstance(node, tuple) and node and node[0] in _ATTRIBUTES
                and isinstance(node[2], Name)):
            yield node[2], node[1] == ("var", "this")
        for child in node:
            yield from _attributes(child)


class _Scope:
    """The names that share one Python namespace."""

    def __init__(self) -> None:
        # Python name -> {(spelling, module): (first use, whether bound)}
        self.uses: dict[str, dict[tuple[str, str], tuple[Name, bool]]] = {}

    def add(self, name: Name, binds: bool) -> None:
        """
        Record a use of a name.

        A program and a module it imports only share what they define: a
        definition may be spelled differently where it is imported.
        """
        uses = self.uses.setdefault(python_name(name), {})
        for other, other_binds in uses.values():
            if other.spelling != name.spelling and (other.module == name.module
                                                    or
                                                    (binds and other_binds)):
                _reject(other, name)
        key = (name.spelling, name.module)
        first, bound = uses.get(key, (name, False))
        uses[key] = (first, bound or binds)

    def items(self) -> Iterator[tuple[Name, bool]]:
        """One use of each name, and whether this scope binds it."""
        for uses in self.uses.values():
            bound = any(binds for _, binds in uses.values())
            for name, _ in uses.values():
                yield name, bound


def _reject(*names: Name) -> None:
    first, second = sorted(names, key=lambda n: (n.module, n.line))

    def show(name: Name) -> str:
        where = f"line {name.line}"
        if name.module:
            where = f"module '{name.module}', {where}"
        return f"'{name.spelling}' ({where})"

    raise SyntaxError(
        f"{show(first)} and {show(second)} are both compiled to "
        f"'{python_name(first)}'; use one spelling or rename one of them")


def _check_function(func: dict[str, Any],
                    enclosing: _Scope,
                    members: Iterable[Name] = ()) -> None:
    """Check one function or method; ``members`` are those of its class."""
    scope = _Scope()
    for name, param_type in func["params"]:
        for use in _names([name, param_type], sizes_bind=True):
            scope.add(*use)
    for key in ("return_type", "init_stmts", "loop_var", "loop_body",
                "statements", "body"):
        for use in _names(func.get(key)):
            scope.add(*use)

    # In a method, every name equal to the generated name of a member is
    # compiled to that member, with or without ``this``.
    by_name = {str(member): member for member in members}
    for name, bound in scope.items():
        member = by_name.get(name)
        if member is not None:
            if member.spelling != name.spelling:
                _reject(member, name)
        elif not bound:
            enclosing.add(name, False)


def _check_class(class_def: dict[str, Any], program: _Scope) -> _Scope:
    """Check a class and its methods; return the scope of its members."""
    members = _Scope()
    for key in ("class_params", "fields"):
        for name, binds in _names(class_def[key], sizes_bind=True):
            if binds:
                members.add(name, True)
            else:
                program.add(name, False)  # the class of a field
    for method in class_def["methods"]:
        if isinstance(method["name"], Name):  # not for ``λ``
            members.add(method["name"], True)
    for name, of_this in _attributes(class_def["methods"]):
        if of_this:
            members.add(name, False)
    for method in class_def["methods"]:
        _check_function(method, program,
                        [name for name, bound in members.items() if bound])
    return members


def check_names(unified_ast: dict[str, Any]) -> None:
    """
    Reject two spellings of one generated name in the same scope.

    A function is a scope: its parameters and the names it assigns are its
    own, everything else it uses is a name of the program. The members of
    each class are another one. The definitions that imports bring in belong
    to the program.

    Parameters
    ----------
    unified_ast : dict
        ``{"functions": ..., "classes": ..., "program": ...}``.

    Raises
    ------
    SyntaxError
        If one of the names would silently take the place of the other.

    Examples
    --------
    >>> from physika.utils.lexer_utils import Name
    >>> from physika.utils.name_check import check_names
    >>> program = [("decl", Name.written("x̄", 1), "ℝ", ("num", 1.0), 1),
    ...            ("decl", Name.written("x_bar", 2), "ℝ", ("num", 2.0), 2)]
    >>> check_names({"functions": {}, "classes": {}, "program": program})
    Traceback (most recent call last):
        ...
    SyntaxError: 'x̄' (line 1) and 'x_bar' (line 2) are both compiled to \
'x_bar'; use one spelling or rename one of them
    """
    program = _Scope()
    classes = unified_ast["classes"]
    for name in [*unified_ast["functions"], *classes]:
        if isinstance(name, Name):
            program.add(name, True)
    for stmt in unified_ast["program"]:
        for use in _names(stmt):
            program.add(*use)
    for func in unified_ast["functions"].values():
        _check_function(func, program)

    members: dict[str, dict[str, Name]] = {}
    for class_def in classes.values():
        for name, bound in _check_class(class_def, program).items():
            if bound:
                members.setdefault(python_name(name), {})[name.spelling] = name
    # The class of an object is not known here, so any class will do.
    for name, _ in _attributes(list(unified_ast.values())):
        found: Optional[dict[str, Name]] = members.get(python_name(name))
        if found and name.spelling not in found:
            _reject(next(iter(found.values())), name)
