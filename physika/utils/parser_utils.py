from __future__ import annotations

from typing import Any, Optional

from physika.utils.ast_utils import ASTNode, _is_loop_var
from physika.utils.macro_utils import declared_names, subnodes


def find_indexed_arrays(ast: ASTNode, loop_var: str) -> list[str]:
    """Collect names of arrays indexed by a given loop variable.

    Recursively walks an AST subtree looking for ``("index", name, idx)``
    nodes where *idx* resolves to *loop_var*.  This function is called during
    parse to infer the iteration count of ``for`` loops: the generated code
    iterates ``range(len(arr))`` where *arr* is the first array found.

    The index expression is matched against three representations the
    parser may produce for the same loop variable:

    * ``("var", loop_var)`` — standard variable reference.
    * bare ``loop_var`` string — legacy / simplified form.
    * ``("imaginary",)`` — when *loop_var* is ``"i"`` (the lexer emits
      the ``IMAGINARY`` token for the identifier ``i``).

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
    >>> stmt2 = ("add", ("index", "X", ("imaginary",)),
    ...                 ("index", "y", ("imaginary",)))
    >>> find_indexed_arrays(stmt2, "i")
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
                           or index_expr == loop_var or
                           (loop_var == "i" and index_expr == ("imaginary", )))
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


def subscript_parts(node: ASTNode) -> Optional[tuple[ASTNode, list[ASTNode]]]:
    """
    Split a subscripted expression into its base and its index of each axis.

    ``A[i, k]``, ``A[i][k]`` and ``this.A[i][k]`` all index axis 0 with ``i``
    and axis 1 with ``k``.

    Parameters
    ----------
    node : ASTNode
        Expression, or indexed assignment statement, to split.

    Returns
    -------
    tuple[ASTNode, list[ASTNode]] or None
        Base expression and indices, with ``None`` in place of a slice, or
        ``None`` if ``node`` has no subscript.

    Examples
    --------
    >>> from physika.utils.parser_utils import subscript_parts
    >>> subscript_parts(("chain_index", ("index", "A", ("var", "i")),
    ...                  ("var", "k")))
    (('var', 'A'), [('var', 'i'), ('var', 'k')])
    >>> subscript_parts(("var", "A")) is None
    True
    """
    if not isinstance(node, tuple) or not node:
        return None
    tag = node[0]
    if tag in ("index", "chain_index"):
        items = [node[2]]
    elif tag in ("indexN",
                 "chain_indexN") or (isinstance(tag, str) and tag.endswith(
                     ("_index_assign_nd", "_index_pluseq"))):
        items = [i[1] if i[0] == "index_item" else None for i in node[2]]
    else:
        return None
    base = ("var", node[1]) if isinstance(node[1], str) else node[1]
    inner = subscript_parts(base)
    if inner is None:
        return base, items
    if None in inner[1]:
        # A[0:2][i]: the axes after a slice are no longer those of A
        return base, items
    return inner[0], inner[1] + items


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

    local = {loop_var}
    for node in subnodes(body):
        local.update(declared_names(node))
    for node in subnodes(body):
        parts = subscript_parts(node)
        if parts is None:
            continue
        base, indices = parts
        root = base
        while isinstance(root, tuple) and root[0] == "field_access":
            root = root[1]
        if not (isinstance(root, tuple) and root[0] == "var"
                and root[1] not in local):
            # Computed in the loop, or a call that would run twice
            continue
        for index in indices:
            if index is not None and _is_loop_var(index, loop_var):
                return ("call", "len", [base])
            base = ("chain_index", base, ("num", 0))
    raise SyntaxError(
        f"cannot infer the range of loop variable '{loop_var}': no array is "
        f"indexed by it, give a range as in `for {loop_var} : ℕ(n)`")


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
