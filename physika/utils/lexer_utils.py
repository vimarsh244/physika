import unicodedata

_MANGLE = {
    "\u2202": "partial_",
    "\U0001D715": "partial_",
    "\u00B2": "_sq",
    "\u2044": "_over_",
    "\u0302": "_hat",
    "\u0304": "_bar",
}

# ASCII spelling of the scalar types, which has this meaning only in the
# position of a type
ASCII_TYPES = {"R": "ℝ", "Z": "ℤ", "N": "ℕ"}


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


class Name(str):
    """
    An identifier of the generated code that remembers how it was written.

    It is the plain mangled string everywhere in the AST; only
    ``check_names`` looks at the attributes.

    Attributes
    ----------
    spelling : str
        The name in the program, with combining marks (``Ā`` is ``A`` and
        U+0304, however the file stores it).
    line : int
        Line of this use.
    module : str
        The imported module it is from, empty for the program itself.

    Examples
    --------
    >>> name = Name.written("x²", 3)
    >>> name, name.spelling, name.line
    ('x_sq', 'x²', 3)
    """

    spelling: str
    line: int
    module: str

    @classmethod
    def written(cls, spelling: str, line: int, module: str = "") -> "Name":
        """Build the name for an identifier found by the lexer."""
        name = cls(mangle_identifier(spelling))
        name.spelling = unicodedata.normalize("NFD", spelling)
        name.line = line
        name.module = module
        return name


def python_name(name: str) -> str:
    """
    Return the name under which Python stores an identifier.

    Examples
    --------
    >>> python_name("𝘓")
    'L'
    """
    return unicodedata.normalize("NFKC", name)
