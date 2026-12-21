import unicodedata

_MANGLE = {
    "\u2202": "partial_",
    "\U0001D715": "partial_",
    "\u00B2": "_sq",
    "\u2044": "_over_",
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
