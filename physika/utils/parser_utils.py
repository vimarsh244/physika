from __future__ import annotations

from typing import Any

from physika.utils.ast_utils import (ASTNode, _is_loop_var, declared_in,
                                     subscript_parts, unknown_range)
from physika.utils.lexer_utils import POWERS
from physika.utils.macro_utils import (BINDERS, LOOP_BODY, declared_names,
                                       subnodes)
from physika.utils.user_functions import Notation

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
        return ("call", Notation("len"), [("var", arrays[0])])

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
                    return ("call", Notation("len"), [base])
                # Computed in the loop, or a call that would run twice
                reason = "it only indexes calls or values computed in the loop"
            base = ("chain_index", base, ("num", 0))
    raise unknown_range(loop_var, reason)


def binds_i(node: Any) -> bool:
    """
    Whether a variable ``i`` exists after ``node``.

    The variable of a loop or for expression, a parameter and a constant of a
    ``solve`` block only exist inside of it.

    Parameters
    ----------
    node : ASTNode
        Statement or list of statements.

    Examples
    --------
    >>> from physika.utils.parser_utils import binds_i
    >>> assign = ("loop_assign", "i", ("num", 1.0))
    >>> binds_i(("loop_if", ("var", "c"), [assign]))
    True
    >>> loop = ("body_for_range", "i", ("num", 0), ("num", 2), [])
    >>> binds_i(loop), binds_i(loop[:4] + ([assign], ))
    (False, True)
    """
    if isinstance(node, list):
        return any(binds_i(n) for n in node)
    if not isinstance(node, tuple) or not node:
        return False
    tag = node[0]
    if tag in SCOPED_DECLS:
        names = node[SCOPED_DECLS[tag]]
        return "i" in (names if isinstance(names, list) else [names])
    if tag not in BINDERS and tag not in LOOP_SCOPE:
        if "i" in declared_names(node):
            return True
    return any(binds_i(n) for n in node[1:])


def names_elsewhere(node: Any, name: str) -> bool:
    """
    Whether ``name`` occurs in ``node`` other than as a value that is read.

    Examples
    --------
    >>> from physika.utils.parser_utils import names_elsewhere
    >>> names_elsewhere(("expr", ("var", "i_sq"), 1), "i_sq")
    False
    >>> names_elsewhere(("assign", "i_sq", ("num", 1.0), 1), "i_sq")
    True
    """
    if node == ("var", name):
        return False
    if isinstance(node, dict):
        node = list(node.items())
    if isinstance(node, (list, tuple)):
        return any(names_elsewhere(n, name) for n in node)
    return isinstance(node, str) and node == name


def resolve_imaginary(program: list[ASTNode],
                      symbol_table: dict[str, dict[str, Any]]) -> list:
    """
    Turn every ``i`` that no name binds into the imaginary unit.

    ``i`` is an ordinary name that the parser reads as ``("var", "i")``. It
    stays one in a function or class with a parameter ``i``, in the body of a
    loop over ``i``, and after a statement that assigns or declares ``i``. If
    a loop body assigns ``i``, that is the whole body: the next iteration
    reads it. Everywhere else it becomes ``("imaginary",)``, so that the type
    checker and the code generator do not have to know the scope.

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

    Raises
    ------
    SyntaxError
        If a function reads ``i`` and the program assigns ``i`` after the
        definition. A call would read the variable or the unit, depending on
        where it stands.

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

    # Functions and classes that read the imaginary unit
    readers: list[str] = []
    # `i²` is lexed as one name. It is a power of `i` unless the program
    # defines a variable of that name.
    powers = {
        f"i{suffix}": exponent
        for suffix, exponent in POWERS.values()
        if not names_elsewhere([program, symbol_table], f"i{suffix}")
    }

    def walk(node: Any, bound: bool) -> Any:
        if isinstance(node, list):
            out = []
            for child in node:
                out.append(walk(child, bound))
                bound = bound or binds_i(child)
            return out
        if isinstance(node, dict):
            return walk_definition(node, bound)
        if not isinstance(node, tuple) or not node:
            return node
        if node == ("var", "i"):
            return node if bound else ("imaginary", )
        if node[0] == "var" and node[1] in powers:
            return ("pow", walk(("var", "i"),
                                bound), ("num", float(powers[node[1]])))

        tag = node[0]
        if tag in ("func_def", "class_def"):
            entry = symbol_table[node[1]]
            entry["value"] = walk_definition(entry["value"], bound
                                             or node[1] == "i")
            if ("imaginary", ) in subnodes(entry["value"]):
                readers.append(node[1])
            return node
        if tag == "solve_decl":
            bound = bound or binds_i(node)
        elif tag == "solve_block":
            # The equations read the constants
            return (tag, walk(node[1],
                              bound), *(walk(n, bound or binds_i(node[1]))
                                        for n in node[2:]))

        scope = BINDERS.get(tag, LOOP_SCOPE.get(tag, ()))
        in_scope = bound or "i" in declared_names(node) or any(
            binds_i(node[pos]) for pos in scope)
        return (tag, *(walk(child, in_scope if pos in scope else bound)
                       for pos, child in enumerate(node[1:], start=1)))

    def walk_definition(definition: dict, bound: bool) -> dict:
        params = (definition.get("params", []) +
                  definition.get("class_params", []))
        bound = bound or "i" in [name for name, _ in params]
        resolved = dict(definition)
        # `body` is the returned expression
        for key in ("methods", "statements", "body"):
            if key in definition:
                resolved[key] = walk(definition[key], bound)
                bound = bound or binds_i(definition[key])
        return resolved

    out = []
    bound = False
    for stmt in program:
        out.append(walk(stmt, bound))
        if binds_i(stmt):
            if readers and not bound:
                raise SyntaxError(
                    f"'{readers[0]}' uses 'i' as the imaginary unit, and the "
                    "program defines a variable 'i' after it; rename the "
                    "variable, or define it first")
            bound = True
    return out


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
