import unicodedata
from typing import Any

POWERS = {
    "²": ("_sq", 2),
}

_MANGLE = {
    "\u2202": "partial_",
    "\U0001D715": "partial_",
    "\u2044": "_over_",
    **{
        char: suffix
        for char, (suffix, _) in POWERS.items()
    },
    "\u0302": "_hat",
    "\u0304": "_bar",
}


def mangle_identifier(name: str) -> str:
    """
    Replace characters that Python identifiers cannot contain with ASCII
    equivalents.

    Parameters
    ----------
    name : str
        The identifier text as matched by the lexer
        (e.g. ``"∂𝘓⁄∂x"``).

    Returns
    -------
    str
        The identifier with every character found in ``_MANGLE`` replaced
        by its mapped string (e.g. ``"partial_𝘓_over_partial_x"``).

    Examples
    --------
    >>> mangle_identifier("∂x")
    'partial_x'
    >>> mangle_identifier("x²")
    'x_sq'
    >>> mangle_identifier("∂𝘓⁄∂x")
    'partial_𝘓_over_partial_x'
    >>> mangle_identifier("B̄"), mangle_identifier("m̂")
    ('B_bar', 'm_hat')
    >>> mangle_identifier("alpha")
    'alpha'
    """
    name = unicodedata.normalize("NFD", name)  # Ā (U+0100) -> A, U+0304
    return "".join(_MANGLE.get(ch, ch) for ch in name)


def resolve_powers(node: Any, declared: set[str]) -> Any:
    """
    Resolve mangled superscript identifiers into power expressions.

    We use `mangle_identifier` function to mangle the expression, for example
    `x²` gets converted into `x_sq` in generated pytorch code, but
    `mangle_identifier` mangles both declarations and expression.
    `resolve_powers` converts mangled name back to expression so that
    physika can evaluate `x²`.

    so if `x` exists and `x_sq` then it converts `x_sq` into actual
    `x²` expression.

    Parameters
    ----------
    node : Any
        The AST node.
    declared : set[str]
        declared variable names.

    Returns
    -------
    Any
        AST with mangled power identifiers replaced by power
        expressions when their base identifier is declared.

    Examples
    --------
    >>> from physika.utils.lexer_utils import resolve_powers
    >>> resolve_powers(("var", "r_sq"), {"r"})
    ('pow', ('var', 'r'), ('num', 2.0))
    >>> resolve_powers(("var", "r_sq"), {"r", "r_sq"})
    ('var', 'r_sq')
    >>> resolve_powers(("var", "r"), {"r"})
    ('var', 'r')
    """

    if isinstance(node, list):
        return [resolve_powers(n, declared) for n in node]
    if not isinstance(node, tuple) or not node:
        return node

    if node[0] == "var":
        name = node[1]
        for suffix, exponent in POWERS.values():
            base = name.removesuffix(suffix)
            if base != name and name not in declared and base in declared:
                # match the node your parser builds for `r**2`
                return ("pow", ("var", base), ("num", float(exponent)))
        return node

    # `field_access` is used in classes.
    if node[0] == "field_access":
        obj, name = node[1], node[2]
        if obj == ("var", "this"):
            for suffix, exponent in POWERS.values():
                base = name.removesuffix(suffix)
                if base != name and name not in declared and base in declared:
                    return (
                        "pow",
                        ("field_access", obj, base),
                        ("num", float(exponent)),
                    )

    return tuple(resolve_powers(n, declared) for n in node)


def resolve_superscript_names(unified_ast: dict) -> dict:
    """
    Resolve mangled superscript identifiers throughout a program.

    Applies `resolve_powers` in AST, it also keeps track of declared
    variable names so that it doesn't mistakenly interpret actual
    variable as power.

    For example,
    ```
    r = 2.0
    r_sq = 10.0
    result = r_sq
    ```
    Here `r_sq` is actual variable so it remains unchanged.

    Parameters
    ----------
    unified_ast : dict
        The unified AST containing the program, functions, and classes.

    Returns
    -------
    dict
        The unified AST with resolvable superscript identifiers converted
        into power expressions.

    Examples
    --------
    >>> from physika.utils.lexer_utils import resolve_superscript_names
    >>> resolve_superscript_names({
    ...     "program": [
    ...         ("decl", "r", ("num", 2.0)),
    ...         ("assign", "square", ("var", "r_sq"))
    ...     ],
    ...     "functions": {},
    ...     "classes": {}
    ... })
    {'program': [('decl', 'r', ('num', 2.0)), ('assign', 'square', ('pow', ('var', 'r'), ('num', 2.0)))], 'functions': {}, 'classes': {}}
    """  # noqa
    declared: set[str] = set()

    # handle top level AST
    for i, stmt in enumerate(unified_ast["program"]):
        unified_ast["program"][i] = resolve_powers(stmt, declared)

        if stmt[0] in ("decl", "assign"):
            declared.add(stmt[1])
        elif stmt[0] in (
                "stmt_tuple_unpack",
                "body_tuple_unpack",
                "loop_tuple_unpack",
        ):
            declared.update(
                item[0] if isinstance(item, (tuple, list)) else item
                for item in stmt[1])

    # handle function level AST
    for func in unified_ast["functions"].values():
        declared = {name for name, _ in func["params"]}

        for i, stmt in enumerate(func["statements"]):
            func["statements"][i] = resolve_powers(stmt, declared)

            if stmt[0] in ("body_decl", "body_assign"):
                declared.add(stmt[1])
            elif stmt[0] in ("body_tuple_unpack", "loop_tuple_unpack"):
                declared.update(
                    item[0] if isinstance(item, (tuple, list)) else item
                    for item in stmt[1])

        func["body"] = resolve_powers(func["body"], declared)

    # handle class level AST
    for cls in unified_ast["classes"].values():
        for method in cls["methods"]:
            declared = {name for name, _ in cls["class_params"]}
            declared.update(name for name, _ in method["params"])

            for i, stmt in enumerate(method["statements"]):
                method["statements"][i] = resolve_powers(stmt, declared)

                if stmt[0] in ("body_assign", "body_decl"):
                    declared.add(stmt[1])
                elif stmt[0] in ("body_tuple_unpack", "loop_tuple_unpack"):
                    declared.update(
                        item[0] if isinstance(item, (tuple, list)) else item
                        for item in stmt[1])

            method["body"] = resolve_powers(method["body"], declared)
    return unified_ast


def precomposed_letters(marks: str) -> str:
    """
    List the single characters equal to a Latin or Greek letter plus marks.

    Editors that normalise text store ``ê`` as one character, while the
    lexer rules describe it as ``e`` followed by a combining mark.

    Parameters
    ----------
    marks : str
        The combining marks a name may contain.

    Returns
    -------
    str
        Every character that decomposes to a letter accepted in names
        followed only by ``marks``.

    Examples
    --------
    >>> precomposed_letters("\u0302")[:4]
    'ÂÊÎÔ'
    >>> "é" in precomposed_letters("\u0302\u0304")
    False
    """
    found = []
    for code in range(0xC0, 0x2000):
        text = unicodedata.normalize("NFD", chr(code))
        base, rest = text[0], text[1:]
        is_letter = (base.isascii() and base.isalpha()
                     or "\u0391" <= base <= "\u03C9")
        if rest and is_letter and all(ch in marks for ch in rest):
            found.append(chr(code))
    return "".join(found)


class NameTable:
    """
    Spellings of the names in one program, keyed by generated Python name.

    Several spellings can lead to the same Python name: ``x²`` and
    ``x_sq`` by ``mangle_identifier``, ``𝘓`` and ``L`` because Python
    applies NFKC normalisation to identifiers. Using two of them in one
    program would silently merge two variables, so ``add`` rejects it.

    Examples
    --------
    >>> names = NameTable()
    >>> names.add("x²", "line 1")
    >>> names.add("x²", "line 2")
    >>> names.add("x_sq", "line 3")
    Traceback (most recent call last):
        ...
    SyntaxError: 'x²' (line 1) and 'x_sq' (line 3) are both compiled to \
'x_sq'; use one spelling or rename one of them
    """

    def __init__(self) -> None:
        self._seen: dict = {}  # Python name -> (spelling, where)

    def add(self, spelling: str, where: str) -> None:
        """
        Record a use of a name.

        Parameters
        ----------
        spelling : str
            The name as written in the program.
        where : str
            Position to show in the error message, e.g. ``"line 3"``.

        Raises
        ------
        SyntaxError
            If another spelling of the same Python name was recorded.
        """
        # precomposed and combining forms are the same spelling
        written = unicodedata.normalize("NFD", spelling)
        key = python_name(mangle_identifier(written))
        first, first_where = self._seen.setdefault(key, (written, where))
        if first != written:
            raise SyntaxError(
                f"'{first}' ({first_where}) and '{written}' ({where}) are "
                f"both compiled to '{key}'; use one spelling or rename one "
                "of them")

    def add_imported(self, name: str, module: str,
                     module_names: "NameTable") -> None:
        """
        Record a definition copied from another module into this program.

        Parameters
        ----------
        name : str
            The mangled name of the definition.
        module : str
            Module name for the error message.
        module_names : NameTable
            The names of that module.
        """
        entry = module_names._seen.get(python_name(name))
        if entry is not None:
            spelling, where = entry
            self.add(spelling, f"module '{module}', {where}")


def python_name(name: str) -> str:
    """
    Return the name under which Python stores an identifier.

    Examples
    --------
    >>> python_name("𝘓")
    'L'
    """
    return unicodedata.normalize("NFKC", name)
