from typing import Any

from physika.elf import ELF
from physika.utils.types import T_REAL


def _if_node(tag: str, condition: tuple, then: list, orelse: Any) -> tuple:
    """
    An ``if`` node of one kind of block, with or without an ``else`` body.

    Examples
    --------
    >>> from physika.features.conditions import _if_node
    >>> _if_node("for_if", ("cond_lt",), ["a"], None)
    ('for_if', ('cond_lt',), ['a'])
    >>> _if_node("for_if", ("cond_lt",), ["a"], ["b"])
    ('for_if_else', ('cond_lt',), ['a'], ['b'])
    """
    if orelse is None:
        return (tag, condition, then)
    return (f"{tag}_else", condition, then, orelse)


class ConditionFeature(ELF):
    """
    ``elif``, and conditions joined with ``and``, ``or`` and ``not``.

    ``elif`` adds no AST node. The rest of the chain is the ``else`` body of
    the ``if`` before it. If the branches return, the chain is a sequence of
    ``if … return`` statements.

    ``not`` binds more tightly than ``and``, and ``and`` more tightly than
    ``or``.

    Examples
    --------
    >>> from physika.lexer import lexer
    >>> from physika.parser import parser
    >>> source = '''x : ℝ = 2.0
    ... if x < 0.0:
    ...     y = 1.0
    ... elif not x > 5.0 and x > 1.0:
    ...     y = 2.0
    ... '''
    >>> node = parser.parse(source, lexer=lexer)[1]
    >>> node[0], node[3][0][0], node[3][0][1][0]
    ('if_else', 'for_if', 'cond_and')
    """
    name = "conditions"

    def lexer_rules(self) -> dict:
        """
        The keywords.

        Examples
        --------
        >>> from physika.features import ConditionFeature
        >>> ConditionFeature().lexer_rules()["tokens"]
        ['ELIF', 'AND', 'OR', 'NOT']
        """
        words = ["elif", "and", "or", "not"]
        return {
            "reserved": {
                w: w.upper()
                for w in words
            },
            "tokens": [w.upper() for w in words],
            "token_funcs": []
        }

    def parser_rules(self) -> list:
        """
        Grammar functions of the chains and of the joined conditions.

        Examples
        --------
        >>> from physika.features import ConditionFeature
        >>> len(ConditionFeature().parser_rules())
        12
        """

        def p_condition_or(p):
            """condition : condition OR and_condition"""
            p[0] = ("cond_or", p[1], p[3])

        def p_condition_and_condition(p):
            """condition : and_condition"""
            p[0] = p[1]

        def p_and_condition(p):
            """and_condition : and_condition AND not_condition"""
            p[0] = ("cond_and", p[1], p[3])

        def p_and_condition_not_condition(p):
            """and_condition : not_condition"""
            p[0] = p[1]

        def p_not_condition(p):
            """not_condition : NOT not_condition"""
            p[0] = ("cond_not", p[2])

        def p_not_condition_comparison(p):
            """not_condition : comparison
                             | LPAREN condition RPAREN"""
            p[0] = p[1] if len(p) == 2 else p[2]

        # The rest of a chain: the `else` body of the `if` before it
        def p_elif(p):
            """func_elif : ELIF condition COLON NEWLINE INDENT func_body_stmts DEDENT func_else
               loop_elif : ELIF condition COLON NEWLINE INDENT func_loop_body DEDENT loop_else
               for_elif : ELIF condition COLON NEWLINE INDENT for_body DEDENT for_else"""  # noqa: E501
            tag = {
                "func_elif": "body_if",
                "loop_elif": "loop_if",
                "for_elif": "for_if"
            }[p.slice[0].type]
            p[0] = [_if_node(tag, p[2], p[6], p[8])]

        def p_elif_else(p):
            """func_else :
                         | func_elif
                         | ELSE COLON NEWLINE INDENT func_body_stmts DEDENT
               loop_else :
                         | loop_elif
                         | ELSE COLON NEWLINE INDENT func_loop_body DEDENT
               for_else :
                        | for_elif
                        | ELSE COLON NEWLINE INDENT for_body DEDENT"""
            if len(p) > 1:
                p[0] = p[1] if len(p) == 2 else p[5]

        def p_if_elif(p):
            """func_body_stmt : IF condition COLON NEWLINE INDENT func_body_stmts DEDENT func_elif
               func_loop_stmt : IF condition COLON NEWLINE INDENT func_loop_body DEDENT loop_elif
               for_statement : IF condition COLON NEWLINE INDENT for_body DEDENT for_elif
               statement : IF condition COLON NEWLINE INDENT for_body DEDENT for_elif"""  # noqa: E501
            tag = {
                "func_body_stmt": "body_if_else",
                "func_loop_stmt": "loop_if_else",
                "for_statement": "for_if_else",
                "statement": "if_else"
            }[p.slice[0].type]
            p[0] = (tag, p[2], p[6], p[8])

        def p_elif_return(p):
            """return_elif : ELIF condition COLON NEWLINE INDENT RETURN func_expr NEWLINE DEDENT
                           | ELIF condition COLON NEWLINE INDENT RETURN func_expr NEWLINE DEDENT return_elif"""  # noqa: E501
            p[0] = [("body_if_return", p[2], p[7])]
            if len(p) == 11:
                p[0] += p[10]

        def p_elif_return_else(p):
            """return_elif : ELIF condition COLON NEWLINE INDENT RETURN func_expr NEWLINE DEDENT ELSE COLON NEWLINE INDENT RETURN func_expr NEWLINE DEDENT"""  # noqa: E501
            p[0] = [("body_if_else_return", p[2], p[7], p[15])]

        def p_if_return_elif(p):
            """func_body_stmts : IF condition COLON NEWLINE INDENT RETURN func_expr NEWLINE DEDENT return_elif
                               | func_body_stmts IF condition COLON NEWLINE INDENT RETURN func_expr NEWLINE DEDENT return_elif"""  # noqa: E501
            before = p[1] if len(p) == 12 else []
            p[0] = before + [("body_if_return", p[len(p) - 9], p[len(p) - 4])
                             ] + p[len(p) - 1]

        return [
            p_condition_or, p_condition_and_condition, p_and_condition,
            p_and_condition_not_condition, p_not_condition,
            p_not_condition_comparison, p_elif, p_elif_else, p_if_elif,
            p_elif_return, p_elif_return_else, p_if_return_elif
        ]

    def type_rules(self) -> dict:
        """
        Type inference: the comparisons that are joined are checked.

        Examples
        --------
        >>> from physika.features import ConditionFeature
        >>> sorted(ConditionFeature().type_rules())
        ['cond_and', 'cond_not', 'cond_or']
        """

        def check(node, env, s, func_env, class_env, add_error, infer_expr):
            for part in node[1:]:
                _, s = infer_expr(part, env, s, func_env, class_env, add_error)
            return T_REAL, s

        return {"cond_and": check, "cond_or": check, "cond_not": check}
