_MANGLE = {
    "\u2202": "partial_",
    "\u00B2": "_sq",
    "\u2044": "_over_",
    "\u0304": "_bar",  # combining macron (bar over the previous letter)
    "\u0100": "A_bar",
    "\u0101": "a_bar",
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
    >>> mangle_identifier("Ā"), mangle_identifier("B̄")
    ('A_bar', 'B_bar')
    >>> mangle_identifier("alpha")
    'alpha'
    """
    return "".join(_MANGLE.get(ch, ch) for ch in name)
