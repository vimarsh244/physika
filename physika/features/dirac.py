from typing import Any, Callable

from physika.elf import ELF
from physika.linalg import NOTATION, check_shapes
from physika.utils.types import Substitution


class DiracNotation(ELF):
    """
    Operators and states, as they are written on paper.

    ====================  ======================  ==================
    Notation              Meaning                 As a function
    ====================  ======================  ==================
    ``A†``                adjoint                 ``dag(A)``
    ``A ⊗ B``             tensor product          ``kron(A, B)``
    ``⟨φ|ψ⟩``             inner product           ``inner(φ, ψ)``
    ``⟨ψ|H|ψ⟩``           matrix element          ``expect(ψ, H)``
    ``|ψ⟩⟨φ|``            outer product           ``outer(ψ, φ)``
    ====================  ======================  ==================

    The bra is conjugated. ``⊗`` has the precedence of ``*`` and ``@``, and
    ``†`` binds more tightly than any of them.

    Examples
    --------
    >>> from physika.lexer import lexer
    >>> from physika.parser import parser
    >>> parser.parse("⟨ψ|H|ψ⟩\\n", lexer=lexer)[0][1]
    ('bra_op_ket', ('var', 'ψ'), ('var', 'H'), ('var', 'ψ'))
    >>> parser.parse("A ⊗ B†\\n", lexer=lexer)[0][1]
    ('tensor_product', ('var', 'A'), ('adjoint', ('var', 'B')))
    """
    name = "dirac_notation"

    def lexer_rules(self) -> dict:
        """
        Tokens of the notation.

        Examples
        --------
        >>> from physika.features import DiracNotation
        >>> DiracNotation().lexer_rules()["tokens"]
        ['DAGGER', 'OTIMES', 'LANGLE', 'RANGLE']
        """

        def t_DAGGER(t):
            r"†"
            return t

        def t_OTIMES(t):
            r"⊗"
            return t

        def t_LANGLE(t):
            r"⟨"
            return t

        def t_RANGLE(t):
            r"⟩"
            return t

        return {
            "reserved": {},
            "tokens": ["DAGGER", "OTIMES", "LANGLE", "RANGLE"],
            "token_funcs": [t_DAGGER, t_OTIMES, t_LANGLE, t_RANGLE]
        }

    def parser_rules(self) -> list:
        """
        Grammar functions of the notation.

        Examples
        --------
        >>> from physika.features import DiracNotation
        >>> len(DiracNotation().parser_rules())
        5
        """

        def p_adjoint(p):
            """factor : factor DAGGER
               func_factor : func_factor DAGGER"""
            p[0] = ("adjoint", p[1])

        def p_tensor_product(p):
            """term : term OTIMES power
               func_term : func_term OTIMES func_power"""
            p[0] = ("tensor_product", p[1], p[3])

        def p_bra_ket(p):
            """factor : LANGLE expr PIPE expr RANGLE
               func_factor : LANGLE func_expr PIPE func_expr RANGLE"""
            p[0] = ("bra_ket", p[2], p[4])

        def p_bra_op_ket(p):
            """factor : LANGLE expr PIPE expr PIPE expr RANGLE
               func_factor : LANGLE func_expr PIPE func_expr PIPE func_expr RANGLE"""  # noqa: E501
            p[0] = ("bra_op_ket", p[2], p[4], p[6])

        def p_ket_bra(p):
            """factor : PIPE expr RANGLE LANGLE expr PIPE
               func_factor : PIPE func_expr RANGLE LANGLE func_expr PIPE"""
            p[0] = ("ket_bra", p[2], p[5])

        return [
            p_adjoint, p_tensor_product, p_bra_ket, p_bra_op_ket, p_ket_bra
        ]

    def type_rules(self) -> dict:
        """
        Type inference handlers.

        Examples
        --------
        >>> from physika.features import DiracNotation
        >>> from physika.utils.infer_expr import infer_expr
        >>> from physika.utils.types import Substitution, TTensor
        >>> ψ = TTensor(((2, "invariant"),), "ℂ")
        >>> rule = DiracNotation().type_rules()["ket_bra"]
        >>> node = ("ket_bra", ("var", "ψ"), ("var", "ψ"))
        >>> rule(node, {"ψ": ψ}, Substitution(), {}, {}, print, infer_expr)[0]
        ℂ[2,2]
        """

        def check(node: tuple, env: dict, s: Substitution, func_env: dict,
                  class_env: dict, add_error: Callable,
                  infer_expr: Callable) -> Any:
            types = []
            for operand in node[1:]:
                t, s = infer_expr(operand, env, s, func_env, class_env,
                                  add_error)
                types.append(t)
            types = [s.apply(t) if t is not None else None for t in types]
            message = check_shapes(node[0], types)
            if message:
                add_error(message)
                return None, s
            return NOTATION[node[0]][1](types, list(node[1:]), s), s

        return {tag: check for tag in NOTATION}

    def forward_rules(self) -> dict:
        """
        Code generation handlers.

        Examples
        --------
        >>> from physika.features import DiracNotation
        >>> rule = DiracNotation().forward_rules()["adjoint"]
        >>> rule(("adjoint", ("var", "A")), to_expr=lambda n: n[1])
        '_linalg.dag(A)'
        """

        def emit(node: tuple, to_expr: Callable, **ctx: Any) -> str:
            operands = ", ".join(to_expr(n) for n in node[1:])
            return f"_linalg.{NOTATION[node[0]][0]}({operands})"

        return {tag: emit for tag in NOTATION}
