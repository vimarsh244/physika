"""Say where a program does not parse, and how Physika writes it."""

from __future__ import annotations

import re
from typing import Any, Optional

# First word of a line, or the word at the error, that Physika does not have
_WORD_HINTS = {
    "while": "Physika has no while loop; repeat a fixed number of times "
             "with `for k : ℕ(n):`",
    "lambda": "Physika has no lambda; define a function with `def`",
    "import": "import names from a module with `from module import name`",
    "None": "Physika has no None; every function returns a value",
}  # yapf: disable

_CHARACTER_HINTS = {
    "^": "write a power as `x**2` or `x²`",
    "&": "nest one `if` in another to test two conditions",
    ";": "write each statement on its own line",
    "{": "Physika has no dict or set; use an array `[a, b]`",
    "·": "write a product as `a * b` or `a ⋅ b` (U+22C5)",
    "×": "write a product as `a * b`",
    "−": "this is U+2212; write minus as `-`",
}

_CLOSING = {")": "(", "]": "["}


def _open_brackets(source: str) -> list[tuple[str, int]]:
    """
    Brackets that are still open at the end of ``source``, with positions.

    Examples
    --------
    >>> from physika.utils.syntax_errors import _open_brackets
    >>> _open_brackets("f(x[0], ')'  # )")
    [('(', 1)]
    """
    stack: list[tuple[str, int]] = []
    for m in re.finditer(r"'[^']*'|\"[^\"]*\"|#[^\n]*|[()\[\]]", source):
        bracket = m.group()
        if bracket in "([":
            stack.append((bracket, m.start()))
        elif stack and stack[-1][0] == _CLOSING.get(bracket):
            stack.pop()
    return stack


def _hint(source: str, pos: int, found: str) -> Optional[str]:
    """
    Suggest how to write the code at ``pos``, for the common mistakes.

    Examples
    --------
    >>> from physika.utils.syntax_errors import _hint
    >>> src = "def f(x: ℝ):"
    >>> _hint(src, len(src), "")
    'declare the return type: `def f(x: ℝ): ℝ:`'
    >>> _hint("y = 2", 2, "=") is None
    True
    """
    if found in _CHARACTER_HINTS:
        return _CHARACTER_HINTS[found]
    start = source.rfind("\n", 0, pos) + 1
    before = source[start:pos]
    first = re.match(r"\s*(\w*)", before + found)
    words = (first.group(1) if first else "", found)
    # An earlier line that was left open explains the error best
    open_brackets = _open_brackets(source[:pos])
    if open_brackets and open_brackets[-1][1] < start:
        bracket, at = open_brackets[-1]
        line = source.count("\n", 0, at) + 1
        return f"the '{bracket}' on line {line} is not closed"
    for word in words:
        if word in _WORD_HINTS:
            return _WORD_HINTS[word]
    if words[0] == "def":
        if found in (",", ")") and re.search(r"[(,]\s*\w+\s*$", before):
            return "declare the type of each parameter: `def f(x: ℝ): ℝ:`"
        if not found and re.search(r"\)\s*:\s*$", before):
            return "declare the return type: `def f(x: ℝ): ℝ:`"
    if found == "=" and open_brackets and re.search(r"\w\s*$", before):
        return "arguments are positional: write `f(a, b)`, not `f(a, b=b)`"
    if (found == "for" and open_brackets and open_brackets[-1][0] == "["
            and not before.rstrip().endswith("[")):
        return "build an array with `for k : ℕ(n) → expression`"
    return None


def syntax_error(message: str, source: str, pos: int,
                 found: str) -> SyntaxError:
    """
    A ``SyntaxError`` with the position, the line of code and a hint.

    Parameters
    ----------
    message : str
        What is wrong.
    source : str
        The program text.
    pos : int
        Offset of the error in ``source``.
    found : str
        The text at ``pos``, empty at the end of a line.

    Returns
    -------
    SyntaxError
        With ``lineno``, ``offset`` and ``text`` set. ``offset`` counts from
        1. The caller sets ``filename``, if there is one.

    Examples
    --------
    >>> from physika.utils.syntax_errors import syntax_error
    >>> source = "x = 2\\ny = x^2\\n"
    >>> e = syntax_error("Illegal character '^'", source, 11, "^")
    >>> e.lineno, e.offset, e.text
    (2, 6, 'y = x^2')
    >>> e.msg
    "Illegal character '^'; write a power as `x**2` or `x²`"
    """
    start = source.rfind("\n", 0, pos) + 1
    end = source.find("\n", pos)
    text = source[start:end if end >= 0 else len(source)]
    hint = _hint(source, pos, found)
    if hint:
        message = f"{message}; {hint}"
    line = source.count("\n", 0, pos) + 1
    return SyntaxError(message, (None, line, pos - start + 1, text))


def unexpected_token(token: Any, source: str) -> SyntaxError:
    """
    The error for a token that the grammar does not allow.

    Parameters
    ----------
    token : LexToken or None
        The token, or ``None`` at the end of the program.
    source : str
        The program text.

    Returns
    -------
    SyntaxError
        See ``syntax_error``.

    Examples
    --------
    >>> from physika.utils.syntax_errors import unexpected_token
    >>> error = unexpected_token(None, "x = (1 +\\n")
    >>> error.msg.split("; ")[1]
    "the '(' on line 1 is not closed"
    """
    if token is None:
        return syntax_error("Syntax error at the end of the program", source,
                            len(source), "")
    pos = token.lexpos
    if token.type == "NEWLINE":
        return syntax_error("Syntax error at the end of the line", source, pos,
                            "")
    if token.type in ("INDENT", "DEDENT"):
        # these tokens have the position of the line break before them
        rest = re.compile(r"\s*").match(source, pos)
        pos = rest.end() if rest else pos
        what = ("unexpected indentation"
                if token.type == "INDENT" else "the block above is incomplete")
        return syntax_error(f"Syntax error: {what}", source, pos, "")
    m = re.compile(r"\w+|.").match(source, pos)
    found = m.group() if m else str(token.value)
    return syntax_error(f"Syntax error at '{found}'", source, pos, found)


def format_syntax_error(error: SyntaxError) -> str:
    """
    Format an error as ``file:line:column``, the line of code and a caret.

    Examples
    --------
    >>> from physika.utils.syntax_errors import (format_syntax_error,
    ...                                          syntax_error)
    >>> e = syntax_error("Syntax error at '2'", "  x = 1 2\\n", 8, "2")
    >>> e.filename = "a.phyk"
    >>> print(format_syntax_error(e))
    a.phyk:1:9: SyntaxError: Syntax error at '2'
        x = 1 2
              ^
    >>> format_syntax_error(SyntaxError("no position"))
    'SyntaxError: no position'
    """
    place = f"{error.filename}:" if error.filename else ""
    if error.lineno is not None and error.offset is not None:
        place += f"{error.lineno}:{error.offset}:"
    message = f"{place} SyntaxError: {error.msg}".lstrip()
    if error.text is None or error.offset is None:
        return message
    code = error.text.lstrip()
    column = error.offset - 1 - (len(error.text) - len(code))
    return f"{message}\n    {code.rstrip()}\n    {' ' * column}^"
