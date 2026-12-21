from __future__ import annotations

from typing import Any

from physika.utils.ast_utils import (ASTNode, _is_loop_var, declared_in,
                                     subscript_parts, unknown_range)
from physika.utils.macro_utils import (BINDERS, LOOP_BODY, declared_names,
                                       subnodes)

# Index of the statements in the scope of a loop variable
LOOP_SCOPE = {
    **{
        tag: (pos, )
        for tag, pos in LOOP_BODY.items()
    },
    "body_for_accum": (2, ),
    "body_for_map": (2, ),
}

# Statements declaring names that a macro template cannot contain, and the
# index of the name or list of names
SCOPED_DECLS = {
    "symbol_decl": 1,
    "function_decl": 1,
    "solve_decl": 1,
    "solve_local": 1,
    "import": 2,
    "func_def": 1,
    "class_def": 1,
}


def find_indexed_arrays(ast: ASTNode, loop_var: str) -> list[str]:
    """Collect names of arrays indexed by a given loop variable.

    Recursively walks an AST subtree looking for ``("index", name, idx)``
    nodes where *idx* resolves to *loop_var*.  This function is called during
    parse to infer the iteration count of ``for`` loops: the generated code
    iterates ``range(len(arr))`` where *arr* is the first array found.

    The index expression is matched against two representations the
    parser may produce for the same loop variable:

    * ``("var", loop_var)`` — standard variable reference.
    * bare ``loop_var`` string — legacy / simplified form.

    Parameters
    ----------
    ast : ASTNode
        The AST subtree to search (typically a loop body statement or
        a list of statements).
    loop_var : str
        The loop variable name to look for in index positions
        (e.g. ``"i"``, ``"k"``).

    Returns
    -------
    list[str]
        Array name strings indexed by *loop_var*, in encounter order
        (may contain duplicates).

    Examples
    --------
    >>> from physika.utils.parser_utils import find_indexed_arrays
    >>> stmt = ("loop_assign", "total",
    ...         ("add", ("var", "total"),
    ...                 ("index", "arr", ("var", "i"))))
    >>> find_indexed_arrays(stmt, "i")
    ['arr']
    >>> stmt2 = ("add", ("index", "X", ("var", "k")),
    ...                 ("index", "y", ("var", "k")))
    >>> find_indexed_arrays(stmt2, "k")
    ['X', 'y']
    """
    arrays: list[str] = []

    def visit(node: ASTNode) -> None:
        if node is None:
            return
        if isinstance(node, tuple):
            if len(node) >= 3 and node[0] == "index":
                array_name = node[1]
                index_expr = node[2]
                is_loop = (index_expr == ("var", loop_var)
                           or index_expr == loop_var)
                if is_loop:
                    if isinstance(array_name, str):
                        arrays.append(array_name)
                    elif isinstance(array_name,
                                    tuple) and array_name[0] == "var":
                        if isinstance(array_name[1], str):
                            arrays.append(array_name[1])
            for item in node:
                visit(item)
        elif isinstance(node, list):
            for list_item in node:
                visit(list_item)

    visit(ast)
    return arrays


def implicit_loop_end(body: ASTNode, loop_var: str) -> ASTNode:
    """
    Number of iterations of a loop written without a range, as an AST
    expression.

    It is the length of the axis ``loop_var`` indexes in the body: of the
    first array indexed as ``arr[loop_var]``, or else of any axis of a
    variable or field (``A[0, i]``, ``this.w[i]``).

    Parameters
    ----------
    body : ASTNode
        Loop body statements, or the body of a ``for i → expr`` expression.
    loop_var : str
        Loop variable name.

    Returns
    -------
    ASTNode
        ``("call", "len", [expr])`` node.

    Raises
    ------
    SyntaxError
        If nothing known before the loop is indexed by ``loop_var``.

    Examples
    --------
    >>> from physika.utils.parser_utils import implicit_loop_end
    >>> implicit_loop_end(("index", "x", ("var", "k")), "k")
    ('call', 'len', [('var', 'x')])
    >>> w = ("field_access", ("var", "this"), "w")
    >>> implicit_loop_end(("chain_index", w, ("var", "k")), "k")
    ('call', 'len', [('field_access', ('var', 'this'), 'w')])
    >>> implicit_loop_end(("indexN", "A", [("index_item", ("num", 1)),
    ...                                    ("index_item", ("var", "k"))]), "k")
    ('call', 'len', [('chain_index', ('var', 'A'), ('num', 0))])
    >>> implicit_loop_end(("var", "x"), "k")
    Traceback (most recent call last):
        ...
    SyntaxError: cannot infer the range of loop variable 'k': no array is indexed by it, give a range as in `for k : ℕ(n)`
    """  # noqa: E501
    arrays = find_indexed_arrays(body, loop_var)
    if arrays:
        return ("call", "len", [("var", arrays[0])])

    local = {loop_var} | declared_in(body)
    reason = "no array is indexed by it"
    for node in subnodes(body):
        parts = subscript_parts(node)
        if parts is None:
            continue
        base, indices = parts
        root = base
        while isinstance(root, tuple) and root[0] == "field_access":
            root = root[1]
        known = (isinstance(root, tuple) and root[0] == "var"
                 and root[1] not in local)
        for index in indices:
            if index is not None and _is_loop_var(index, loop_var):
                if known:
                    return ("call", "len", [base])
                # Computed in the loop, or a call that would run twice
                reason = "it only indexes calls or values computed in the loop"
            base = ("chain_index", base, ("num", 0))
    raise unknown_range(loop_var, reason)


def resolve_imaginary(program: list[ASTNode],
                      symbol_table: dict[str, dict[str, Any]]) -> list:
    """
    Turn every ``i`` that no name binds into the imaginary unit.

    ``i`` is an ordinary name that the parser reads as ``("var", "i")``. It
    stays one in a function or class with a parameter ``i``, in the body of a
    loop over ``i``, and after a statement that assigns or declares ``i``.
    Everywhere else it becomes ``("imaginary",)``, so that the type checker
    and the code generator do not have to know the scope.

    Parameters
    ----------
    program : list[ASTNode]
        Top level statements.
    symbol_table : dict
        Parser symbol table. The functions and classes defined by ``program``
        are updated in place.

    Returns
    -------
    list[ASTNode]
        Top level statements with every ``i`` resolved.

    Examples
    --------
    >>> from physika.utils.parser_utils import resolve_imaginary
    >>> i = ("var", "i")
    >>> resolve_imaginary([("assign", "i", i, 1), ("expr", i, 2)], {})
    [('assign', 'i', ('imaginary',), 1), ('expr', ('var', 'i'), 2)]
    >>> loop = ("for_loop_range", "i", ("num", 0), ("num", 2),
    ...         [("for_call", "print", [i])], 1)
    >>> resolve_imaginary([loop, ("expr", i, 3)], {}) == [
    ...     loop, ("expr", ("imaginary", ), 3)]
    True
    """

    # Both return the resolved node, and whether `i` is bound after it.
    def walk(node: Any, bound: bool) -> tuple[Any, bool]:
        if isinstance(node, list):
            out = []
            for child in node:
                child, bound = walk(child, bound)
                out.append(child)
            return out, bound
        if isinstance(node, dict):
            return walk_definition(node, bound), bound
        if not isinstance(node, tuple) or not node:
            return node, bound
        if node == ("var", "i"):
            return (node if bound else ("imaginary", )), bound

        tag = node[0]
        if tag in SCOPED_DECLS:
            names = node[SCOPED_DECLS[tag]]
            binds = "i" in (names if isinstance(names, list) else [names])
        else:
            binds = "i" in declared_names(node)
        if tag in ("func_def", "class_def"):
            entry = symbol_table[node[1]]
            entry["value"] = walk_definition(entry["value"], bound or binds)
            return node, bound or binds

        after = bound
        out = [tag]
        scope = BINDERS.get(tag, LOOP_SCOPE.get(tag))
        for pos, child in enumerate(node[1:], start=1):
            if scope is not None and pos in scope and binds:
                out.append(walk(child, True)[0])
                continue
            inside = bound or (tag == "solve_decl" and binds)
            child, child_binds = walk(child, inside)
            after = after or child_binds
            if tag == "solve_block":
                # its constants are in scope in its equations
                bound = after
            out.append(child)
        return tuple(out), after or (binds and scope is None)

    def walk_definition(definition: dict, bound: bool) -> dict:
        params = (definition.get("params", []) +
                  definition.get("class_params", []))
        bound = bound or "i" in [name for name, _ in params]
        resolved = dict(definition)
        # `body` is the returned expression
        for key in ("methods", "statements", "body"):
            if key in definition:
                resolved[key], bound = walk(definition[key], bound)
        return resolved

    return walk(program, False)[0]


class GrammarActionError(Exception):
    """Carries a ``SyntaxError`` raised by a grammar action through PLY."""


def surface_action_errors(parser: Any) -> None:
    """
    Make ``parser.parse`` raise the ``SyntaxError`` of a grammar action.

    PLY takes a ``SyntaxError`` raised by an action as a request to start
    error recovery. The tokens read so far are dropped without a message, and
    the rest of the program runs without them.

    Parameters
    ----------
    parser : ply.yacc.LRParser
        Parser to modify in place.

    Examples
    --------
    >>> from physika.lexer import lexer
    >>> from physika.parser import parser
    >>> src = "def f(x: ℝ): ℝ:\\n    y = for k → x\\n    return x\\n"
    >>> lexer.lexer.lineno = 1
    >>> parser.parse(src, lexer=lexer)
    Traceback (most recent call last):
        ...
    SyntaxError: Line 2: cannot infer the range of loop variable 'k': no array is indexed by it, give a range as in `for k : ℕ(n)`
    """  # noqa: E501

    def guard(action):

        def run(p):
            try:
                action(p)
            except SyntaxError as e:
                line = p.lineno(1)
                prefix = f"Line {line}: " if line else ""
                raise GrammarActionError(f"{prefix}{e}") from e

        return run

    for production in parser.productions:
        if production.callable is not None:
            production.callable = guard(production.callable)

    ply_parse = parser.parse

    def parse(*args, **kwargs):
        try:
            return ply_parse(*args, **kwargs)
        except GrammarActionError as e:
            raise SyntaxError(e.args[0]) from None

    parser.parse = parse
