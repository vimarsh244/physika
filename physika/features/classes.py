# flake8: noqa: E501
import re
from typing import Any, Collection, Optional, Callable
from physika.elf import ELF
from physika.utils.lexer_utils import ASCII_TYPES
from physika.utils.macro_utils import (BINDERS, DECLS, OPAQUE, all_names,
                                       declared_names, fresh_name, rename,
                                       subnodes)


def is_learnable(type_spec: str) -> bool:
    """
    Helper functions that returns True for "ℝ" and "ℝ[n]" types that should
    become ``nn.Parameter``.

    Parameters
    ----------
    type_spec: str
        Physika types converted to strings.

    Returns
    -------
    bool
        Returns True for ℝ and tensor ("ℝ[n]") types, which
        are learnable

    Examples
    --------
    >>> from physika.features.classes import is_learnable
    >>> is_learnable("ℝ")
    True
    >>> is_learnable(("tensor", [2]))
    True
    >>> is_learnable("int")
    False
    """
    if type_spec in ("ℝ", "R", "ℂ"):
        return True
    if isinstance(type_spec, tuple) and type_spec[0] == "tensor":
        return True
    return False


def is_complex_type(type_spec: Any) -> bool:
    """
    Return whether a declared type is complex (``ℂ`` or ``ℂ[...]``).

    Parameters
    ----------
    type_spec: Any
        Declared Physika type.

    Returns
    -------
    bool
        True for scalar and array complex types.

    Examples
    --------
    >>> from physika.features.classes import is_complex_type
    >>> is_complex_type("ℂ")
    True
    >>> is_complex_type(("tensor", [(2, "invariant")], "ℂ"))
    True
    >>> is_complex_type(("tensor", [(2, "invariant")]))
    False
    """
    if type_spec == "ℂ":
        return True
    return (isinstance(type_spec, tuple) and len(type_spec) > 2
            and type_spec[0] == "tensor" and type_spec[2] == "ℂ")


def fixed_shape(type_spec: Any) -> Optional[list[int]]:
    """
    Return the shape of a type whose size is known at compile time.

    Parameters
    ----------
    type_spec: Any
        Declared Physika type.

    Returns
    -------
    Optional[list[int]]
        ``[]`` for ``ℝ`` and ``ℂ``, the sizes for arrays like ``ℝ[2, 3]``,
        and None for symbolic sizes and other types.

    Examples
    --------
    >>> from physika.features.classes import fixed_shape
    >>> fixed_shape(("tensor", [(2, "invariant"), (3, "invariant")]))
    [2, 3]
    >>> fixed_shape("ℝ")
    []
    >>> fixed_shape(("tensor", [("n", "invariant")])) is None
    True
    """
    if type_spec in ("ℝ", "R", "ℂ"):
        return []
    if not (isinstance(type_spec, tuple) and type_spec[0] == "tensor"):
        return None
    dims = [d[0] if isinstance(d, tuple) else d for d in type_spec[1]]
    return dims if all(isinstance(d, int) for d in dims) else None


def convert_to_tensor(code: str, type_spec: Any) -> str:
    """
    Convert a generated expression to a tensor of its declared dtype.

    Parameters
    ----------
    code: str
        Generated Python expression.
    type_spec: Any
        Declared Physika type.

    Returns
    -------
    str
        PyTorch expression converting ``code`` on ``DEVICE``.

    Examples
    --------
    >>> from physika.features.classes import convert_to_tensor
    >>> convert_to_tensor("x", "ℂ")
    'torch.as_tensor(x, device=DEVICE).to(torch.tensor(1j).dtype)'
    >>> convert_to_tensor("x", ("tensor", [(2, "invariant")], "ℂ"))
    '_complex_array(x)'
    >>> convert_to_tensor("x", "ℝ")
    'torch.as_tensor(x, device=DEVICE).to(torch.get_default_dtype())'
    """
    if is_complex_type(type_spec):
        if isinstance(type_spec, tuple):
            return f"_complex_array({code})"
        return (f"torch.as_tensor({code}, device=DEVICE)"
                ".to(torch.tensor(1j).dtype)")
    return (f"torch.as_tensor({code}, device=DEVICE)"
            ".to(torch.get_default_dtype())")


def collect_field_grad_targets(node: Any, targets: set[str]) -> None:
    """
    Collect fields differentiated with ``∇(…, this.field)``.

    Parameters
    ----------
    node: Any
        AST node, list of nodes or leaf.
    targets: set[str]
        Set the field names are added to.

    Examples
    --------
    >>> from physika.features.classes import collect_field_grad_targets
    >>> targets = set()
    >>> field = ("field_access", ("var", "this"), "x")
    >>> collect_field_grad_targets(("call", "grad", [("var", "L"), field]),
    ...                            targets)
    >>> targets
    {'x'}
    """
    if not isinstance(node, (tuple, list)):
        return
    if (isinstance(node, tuple) and len(node) >= 3
            and node[0] in ("call", "call_index") and node[1] == "grad"
            and len(node[2]) >= 2):
        wrt = node[2][1]
        if (isinstance(wrt, tuple) and wrt[0] == "field_access"
                and wrt[1] == ("var", "this")):
            targets.add(wrt[2])
    for child in node:
        collect_field_grad_targets(child, targets)


def replace_class_params(code: str, all_params: list) -> str:
    """
    Add `self.` prefix to class params to match Python code.

    Parameters
    ----------
    code: str
        Converted Python code using `emit_body_stmts` that contains params
        as bare param names and needs `self.` prefix to run in Python.
    all_params: list

    Returns
    -------
    code: str
        Same Pythonic code with prefix added for class params.

    Examples
    --------
    >>> from physika.features.classes import replace_class_params
    >>> replace_class_params("0.5 * mass", [("mass", "ℝ")])
    '0.5 * self.mass'
    >>> replace_class_params("self.mass * 2", [("mass", "ℝ")])
    'self.mass * 2'
    """
    for cp_name, _ in all_params:
        code = re.sub(rf'(?<!\.)\b{cp_name}\b', f'self.{cp_name}', code)
    return code


def unwrap_return(ret: Optional[tuple]) -> Optional[tuple]:
    """
    Helper function to build a return expression that will be used
    by the parser.

    Parameters
    ----------
    ret: tuple[str]
        Return expressions from class methods

    Returns
    -------
    Optional[tuple]
        Depending on the case, None return expression, single or tuple
        return expressions

    Examples
    --------
    >>> from physika.features.classes import unwrap_return
    >>> # equivalent of: 0.5 * this.mass
    >>> expr = ("mul",
    ... ("num", 0.5), ("field_access", ("var", "this"), "mass"))
    >>> unwrap_return(("return_single", expr)) == expr
    True
    >>> unwrap_return(("return_tuple", ("var", "a"), ("var", "b")))
    ('tuple_return', ('var', 'a'), ('var', 'b'))
    >>> unwrap_return(None) is None
    True
    """

    if ret is None:
        return None
    if ret[0] == "return_single":
        return ret[1]
    if ret[0] == "return_tuple":
        # to support n return values
        return ("tuple_return", *ret[1:])
    return None


def method_locals(method: dict) -> set[str]:
    """
    Return the names that are variables of a method, not fields of its class.

    These are the parameters, the names declared with a type and the variables
    of ``for`` statements, in the whole method. A plain assignment ``x = ...``
    declares nothing: it changes the field ``x`` if there is no local ``x``.

    Parameters
    ----------
    method: dict
        Method definition with its ``params``, ``statements`` and ``body``.

    Returns
    -------
    set[str]
        Names of the local variables.

    Examples
    --------
    >>> from physika.features.classes import method_locals
    >>> statements = [("body_decl", "y", "ℝ", ("var", "x")),
    ...               ("body_assign", "mass", ("var", "y"))]
    >>> sorted(method_locals({"params": [("x", "ℝ")],
    ...                       "statements": statements}))
    ['x', 'y']
    """
    names = {p[0] for p in method.get("params", [])}
    nodes = [method.get("statements", []), method.get("body")]
    for node in subnodes(nodes, OPAQUE):
        tag = node[0]
        if tag in ("body_tuple_unpack", "loop_tuple_unpack"):
            names.update(t[0] for t in node[1] if isinstance(t, tuple))
        elif (tag in DECLS and tag != "sample" and not tag.endswith("assign")):
            names.update(declared_names(node))
    return names


def rename_field_binders(node: Any, fields: Collection[str],
                         taken: set[str]) -> Any:
    """
    Rename the variables of for-expressions that are named like a field.

    ``for x : ℕ(3) → v[x]`` has its own ``x``, but only inside the
    expression. A new name keeps it apart from a field ``x`` used next to it.

    Parameters
    ----------
    node: Any
        AST node, list of nodes or leaf.
    fields: Collection[str]
        Field names of the class.
    taken: set[str]
        Names in use, the new names are added to it.

    Returns
    -------
    Any
        The renamed node.

    Examples
    --------
    >>> from physika.features.classes import rename_field_binders
    >>> loop = ("for_expr", "x", ("num", 3), ("mul", ("var", "x"),
    ...                                       ("field_access",
    ...                                        ("var", "this"), "x")))
    >>> rename_field_binders(loop, ["x"], {"x"})
    ('for_expr', 'x_1', ('num', 3), ('mul', ('var', 'x_1'), \
('field_access', ('var', 'this'), 'x')))
    """
    if isinstance(node, list):
        return [rename_field_binders(n, fields, taken) for n in node]
    if not isinstance(node, tuple) or not node or node[0] in OPAQUE:
        return node
    node = tuple(rename_field_binders(n, fields, taken) for n in node)
    scope = BINDERS.get(node[0]) if isinstance(node[0], str) else None
    if not scope or node[1] not in fields:
        return node
    name = fresh_name(node[1], taken)
    return tuple(
        name if i == 1 else rename(n, node[1], name) if i in scope else n
        for i, n in enumerate(node))


def build_class(constructor_params: Optional[list], body_items: list) -> dict:
    """
    Build a dict of the class from parsed body items.

    Parameters
    ----------
    constructor_params: Optional[list]
        ``None`` when fields are declared in the class body (e.g.
        ``class Particle: mass : ℝ``).
        A list of ``(name, type)`` pairs when params appear in the header
        (e.g. ``class HamiltonianNet(W1: ℝ[M,N], b1: ℝ[M], ...):``).
    body_items: list
        Body expressions and statemetns that could be declarations, assignments,
        methods, fields, for-loops, if-else, etc.

    Returns
    -------
    dict
        Dictionary with constructor params, fields and methods needed
        for building a Python class.

    Examples
    --------
    ::

        class Particle:
            mass : ℝ
            def ke() : ℝ: ...

    >>> from physika.features.classes import build_class
    >>> ke = {"name": "ke", "params": [], "return_type": "ℝ", "statements": [], "body": None}
    >>> body_items = [("field_decl", "mass", "ℝ"), ("method_def", ke)]
    >>> result = build_class(None, body_items)
    >>> result["class_params"]
    [('mass', 'ℝ')]
    >>> result["fields"]
    []
    >>> result
    {'class_params': [('mass', 'ℝ')], 'fields': [], 'methods': [{'name': 'ke', 'params': [], 'return_type': 'ℝ', 'statements': [], 'body': None}]}
    """
    fields = [(item[1], item[2]) for item in body_items
              if item[0] == "field_decl"]
    methods = [item[1] for item in body_items if item[0] == "method_def"]
    if constructor_params is None:
        # no parameters defined, fields becomes constructor params
        return {"class_params": fields, "fields": [], "methods": methods}
    return {
        "class_params": list(constructor_params),
        "fields": fields,
        "methods": methods
    }


def emit_method(
    method: dict,
    all_params: list,
    constructor_params: list,
    to_expr: Callable,
    scalar_only: bool,
    resolved: Optional[tuple] = None,
    resolved_names: Collection[str] = (),
    grad_targets: Collection[str] = (),
    dim_lets: Optional[list] = None,
    field_grad_targets: Collection[str] = ()
) -> list[str]:
    """
    Emit code for a class method as an ``nn.Module`` class.

    Parameters
    ----------
    method: dict
        Dictionary that contains method's class definition information in order "name",
        "params" with declared types, "return_type", body statements and expressions.  # noqa :E501
    all_params: list
        List of method's parameters with declared types.
    to_expr: Callable
        ``ast_to_torch_expr`` for getting the associated torch code.
    scalar_only: bool
        Boolean that indicate how to define if-else blocks when emiting
        body stmts.
    resolved: tuple[Expr, dict[FVarId, str], list, list[str], Environment]
        When given the return expression (including method's body) is generated
        by lowering to torch code instead deriving it from ``statements`` or
        ``body``
    resolved_names: Collection[str]
        Function and method names that contains ``dim_var=None`` parameter.
    grad_targets: Collection[str]
        Variable names used as differentiation targets in ``grad()``
        calls.  Collected by ``collect_grad_targets`` during the
        analysis pass.
    dim_lets: Optional[list]
        ``n = ...`` lines binding the class size fields the body uses.
    field_grad_targets: Collection[str]
        Fields that some method of the class differentiates with respect to.

    Returns
    -------
    method_lines: list[str]
        Pytorch code lines for a given Physika class method.

    Examples
    --------
    >>> from physika.features.classes import emit_method
    >>> from physika.utils.ast_utils import ast_to_torch_expr
    >>> body = ("mul", ("num", 0.5), ("field_access", ("var", "this"), "mass"))
    >>> ke = {"name": "ke", "params": [], "return_type": "ℝ", "statements": [], "body": body}
    >>> emit_method(ke, [], [("mass", "ℝ")], ast_to_torch_expr, True)
    ['', '    def ke(self):', '        this = self', '        return (0.5 * self.mass)']
    """
    from physika.utils.ast_utils import emit_body_stmts, dim_var_preamble
    from physika.core.torch_lowering import (dim_var_name, dim_extraction_stmt,
                                             apply_dim_rename,
                                             lower_function_body)

    method_name = method["name"]
    if method_name == "λ":
        py_name = "forward"
    else:
        py_name = method_name

    params = method.get("params", [])
    field_names = [fname for fname, _ in all_params]
    statements, body = rename_field_binders(
        [method.get("statements", []),
         method.get("body")], field_names,
        all_names([method, field_names], set()))
    hidden = method_locals(method)
    # fields that the method can use without ``this.``
    bare_fields = [p for p in all_params if p[0] not in hidden]

    param_names = [p[0] for p in params]
    if resolved is not None:
        # Parameter order as a Pi-type
        _, _, _, param_order, dim_rename, _ = resolved
        order_no_this = [p for p in param_order if p != "this"]
        n_dim_vars = len(order_no_this) - len(params)
        dim_vars = order_no_this[:n_dim_vars]
        explicit_from_order = order_no_this[n_dim_vars:]
        all_args = (["self"] + explicit_from_order +
                    [f"{d}=None" for d in dim_vars])
    else:
        all_args = ["self"] + param_names
    method_lines = [
        "",
        f"    def {py_name}({', '.join(all_args)}):",
        "        this = self",  # runtime alias to access ``self``
    ]
    method_lines += [f"        {line}" for line in dim_lets or []]

    if resolved is not None and dim_vars:
        bound_dim_vars = set()
        for pname, ptype in params:
            if (isinstance(ptype, tuple) and ptype
                    and ptype[0] == "unit_typed"):
                ptype = ptype[1]
            if not (isinstance(ptype, tuple) and ptype
                    and ptype[0] == "tensor"):
                continue
            for axis, dim_entry in enumerate(ptype[1]):
                dim_value = dim_entry[0] if (isinstance(
                    dim_entry, tuple) and len(dim_entry) == 2) else dim_entry
                raw_var_name = dim_var_name(dim_value)
                var_name = (dim_rename.get(raw_var_name, raw_var_name)
                            if raw_var_name is not None else None)
                if (var_name is None or var_name in bound_dim_vars
                        or var_name not in dim_vars):
                    continue
                stmt = dim_extraction_stmt(apply_dim_rename(
                    dim_value, dim_rename),
                                           axis,
                                           pname,
                                           indent="            ")
                if stmt is not None:
                    method_lines.append(f"        if {var_name} is None:")
                    method_lines.append(stmt)
                    bound_dim_vars.add(var_name)

    if resolved is None:
        # Dim vars the body uses read from tensor params
        # and fields
        sources = list(params) + [(f"self.{fname}", ftype)
                                  for fname, ftype in constructor_params]
        method_lines += dim_var_preamble(statements, body, sources,
                                         set(param_names), "        ")

    for pname, ptype in params:
        if is_learnable(ptype):
            if pname != "learnable_grads":
                if is_complex_type(ptype):
                    value = convert_to_tensor(pname, ptype)
                else:
                    value = (f"torch.as_tensor({pname}, device=DEVICE)"
                             ".to(torch.get_default_dtype())")
                if pname in grad_targets:
                    value += ".requires_grad_(True)"
                method_lines.append(f"        {pname} = {value}")

    # lower torch code from CIC elaborated term
    if resolved is not None:
        body_expr, fvar_names, local_decls, _, _, cic_env = resolved
        method_lines.append(
            lower_function_body(body_expr,
                                fvar_names,
                                cic_env,
                                local_decls=local_decls,
                                indent="        ",
                                resolved_names=resolved_names))
        return method_lines

    if statements:
        stmt_method_lines: list[str] = []
        emit_body_stmts(statements, 2, stmt_method_lines, list(param_names),
                        set(), to_expr, scalar_only)
        field_types = dict(all_params)
        learnable_param_name_set = {
            pname
            for pname, ptype in constructor_params if is_learnable(ptype)
        }
        constructor_names = {pname for pname, _ in constructor_params}
        buffer_names = {
            fname
            for fname, ftype in field_types.items() if
            fname not in constructor_names and fixed_shape(ftype) is not None
        }
        for line in stmt_method_lines:
            line_sub = re.sub(r'\bthis\b', 'self', line)

            line_sub = replace_class_params(line_sub, bare_fields)

            # Handle indexed assignment on learnable_params
            # e.g -
            # def update_params(lr: R, learnable_grads: list):
            #   for idx:
            #       this.learnable_params[idx] = this.learnable_params[idx] - lr * learnable_grads[idx]
            indexed_assign = re.match(
                r'^(\s+)self\.learnable_params((?:\[[^\]]+\])+)\s*=\s*(.+)$',
                line_sub)

            if indexed_assign:
                indent = indexed_assign.group(1)
                indices = indexed_assign.group(2)
                expr = indexed_assign.group(3)

                target = f"self.learnable_params{indices}"

                method_lines.append(f"{indent}with torch.no_grad():")
                method_lines.append(f"{indent}    {target}.copy_({expr})")

            else:
                # check if this is a field assignment on a learnable param
                # e.g -
                # def update_params(lr: R, learnable_grads: list):
                #   this.W = this.W - lr * learnable_grads[0]
                #   ....
                field_assign = re.match(r'^(\s+)(self\.[\w]+)\s*=\s*(.+)$',
                                        line_sub)
                if field_assign:
                    indent = field_assign.group(1)
                    field = field_assign.group(2)
                    expr = field_assign.group(3)
                    field_name = field.split('.')[1]
                    if field_name in learnable_param_name_set:
                        method_lines.append(f"{indent}with torch.no_grad():")
                        method_lines.append(
                            f"{indent}    {field}.copy_({expr})")
                    elif field_name in buffer_names:
                        value = convert_to_tensor(expr,
                                                  field_types[field_name])
                        method_lines.append(f"{indent}{field} = {value}")
                        if field_name in field_grad_targets:
                            method_lines.append(
                                f"{indent}{field} = {field} if {field}.requires_grad "
                                f"else {field}.detach().requires_grad_(True)")
                    else:
                        method_lines.append(line_sub)
                else:
                    method_lines.append(line_sub)

    if body is not None:
        this_re = r'\bthis\b'
        if isinstance(body, tuple) and body[0] == "tuple_return":
            parts = []
            for e in body[1:]:
                e_sub = re.sub(this_re, 'self', to_expr(e))
                parts.append(replace_class_params(e_sub, bare_fields))
            method_lines.append(f"        return ({', '.join(parts)})")
        else:
            body_sub = re.sub(this_re, 'self', to_expr(body))
            ret = replace_class_params(body_sub, bare_fields)
            method_lines.append(f"        return {ret}")

    return method_lines


def generate_class(name: str,
                   class_def: dict,
                   resolved_methods: Optional[dict] = None,
                   resolved_names: Collection[str] = (),
                   method_dim_lets: Optional[dict] = None) -> str:
    """
    Emit a ``nn.Module`` subclass from a Physika class definition.


    Parameters
    ----------
    name: str
        Name of a defined Physika class.
    class_def: dict
        Dictionary that contains all the information for the defined Physika class.
        In order, "class_params" and types, methods, statements and body.
    resolved_methods: Optional[dict]
        CIC verified class meethods which will be lowered to torch code.
    resolved_names: Collection[str]
        Function and method names with ``dim_var=None`` parameter.
    method_dim_lets: Optional[dict]
        Per method, ``n = ...`` lines binding the class size fields it uses.

    Returns
    -------
    str
        PyTorch source code for the nn.Module subclass.
 
    Examples
    --------
    Physika class::

        class Particle:
            mass : ℝ
            def ke() : ℝ:
                return 0.5 * this.mass

    >>> from physika.features.classes import generate_class, build_class
    >>> ke = {"name": "ke", "params": [], "return_type": "ℝ", "statements": [], "body": ("mul", ("num", 0.5), ("field_access", ("var", "this"), "mass"))}
    >>> class_def = build_class(None, [("field_decl", "mass", "ℝ"), ("method_def", ke)])  # noqa :E501
    >>> print(generate_class("Particle", class_def))
    class Particle(nn.Module):
        def __init__(self, mass):
            super().__init__()
            self.mass = torch.as_tensor(mass).to(torch.get_default_dtype())
            self.learnable_params = [self.mass]
    <BLANKLINE>
        def ke(self):
            this = self
            return (0.5 * self.mass)
    <BLANKLINE>
        @property
        def params(self):
            return list(self.parameters())
    <BLANKLINE>
        def update(self, lr, grads):
            with torch.no_grad():
                for p, g in zip(self.parameters(), grads):
                    if g is not None:
                        p -= lr * g
    """
    from physika.utils.ast_utils import ast_to_torch_expr, collect_grad_targets
    constructor_params = class_def["class_params"]
    fields = class_def.get("fields", [])
    methods = class_def["methods"]

    all_params = list(constructor_params) + list(fields)
    dim_lets = method_dim_lets or {}

    forward = next((m for m in methods if m["name"] == "λ"), None)

    # Fields or constructor parameters differentiated by ∇(…, this.field), or
    # by ∇(…, field) in a method with no local variable of that name
    field_grad_targets: set[str] = set()
    for method in methods:
        method_nodes = [method.get("statements", []), method.get("body")]
        collect_field_grad_targets(method_nodes, field_grad_targets)
        bare_targets: set[str] = set()
        collect_grad_targets(method_nodes, bare_targets)
        bare_targets.difference_update(method_locals(method))
        field_grad_targets.update(
            bare_targets.intersection(p[0] for p in all_params))

    # class header
    class_lines = [f"class {name}(nn.Module):"]

    # initiailizer
    init_names = [p[0] for p in constructor_params]
    class_lines.append(f"    def __init__(self, {', '.join(init_names)}):")
    class_lines.append("        super().__init__()")

    has_forward = forward is not None

    # Constructor params
    for pname, ptype in constructor_params:

        # Checks pname is an instance of a Physika class
        if isinstance(ptype, tuple) and ptype[0] == "struct_type":
            class_lines.append(f"        self.add_module('{pname}', {pname})")
        elif is_learnable(ptype):
            complex_value = is_complex_type(ptype)
            if complex_value:
                value = convert_to_tensor(pname, ptype)
            else:
                value = f"torch.as_tensor({pname})"
            if has_forward:
                # adds nn.Parameter
                class_lines.append(
                    f"        self.{pname} = nn.Parameter({value})")
            else:
                # add tensor so grad flows through
                if not complex_value:
                    value = f"{value}.to(torch.get_default_dtype())"
                if pname in field_grad_targets:
                    value = f"{value}.detach().requires_grad_(True)"
                class_lines.append(f"        self.{pname} = {value}")
        elif ptype == "ℕ":
            class_lines.append(f"        self.{pname} = int({pname})")
        elif ptype == "list":
            class_lines.append(f"        self.{pname} = _list_param({pname})")
        else:
            class_lines.append(
                f"        self.{pname} = torch.as_tensor({pname}).to(torch.get_default_dtype()) "
                f"if isinstance({pname}, (int, float, torch.Tensor)) else {pname}"  # noqa :E501
            )

    if has_forward:
        learnable_names = [
            pname for pname, ptype in constructor_params
            if is_learnable(ptype) or (
                isinstance(ptype, tuple) and ptype[0] == "tensor")
        ]
        class_lines.append(
            "        self.learnable_params = list(self.parameters())")
        class_def["learnable_params"] = learnable_names

    # Fields should not be learnable (register_buffer)
    for fname, ftype in fields:
        if fname == "learnable_params":
            continue
        shape = fixed_shape(ftype)
        if shape is None:
            # symbolic dims (ℝ[n]) and other types
            class_lines.append(f"        self.{fname} = None")
            continue
        grad_arg = (", requires_grad=True"
                    if fname in field_grad_targets else "")
        # scalar real field, initialize to 0.0
        if isinstance(ftype, str) and ftype in ("ℝ", "R"):
            class_lines.append(
                f"        self.register_buffer('{fname}', torch.tensor(0.0{grad_arg}))"
            )
            continue
        dtype_arg = (", dtype=torch.tensor(1j).dtype"
                     if is_complex_type(ftype) else "")
        dims = ", ".join(str(d) for d in shape) if shape else "[]"
        class_lines.append(
            f"        self.register_buffer('{fname}', torch.zeros({dims}, "
            f"device=DEVICE{dtype_arg}{grad_arg}))")

    # Methods
    for method in methods:
        method_params = list(method.get("params", []))
        local_names = {p[0] for p in method_params}

        # Collect grad differentiation variables
        # used in this method
        grad_targets: set[str] = set()
        for s in method.get("statements", []):
            collect_grad_targets(s, grad_targets)
        collect_grad_targets(method.get("body"), grad_targets)

        wrt_diff_vars = []
        if forward:
            fwd_params = forward.get("params", [])
        else:
            fwd_params = []

        for p_name, p_type in fwd_params:
            if (p_name in grad_targets and p_name not in local_names
                    and p_name not in dict(all_params)):
                # params that this method differentiates wrt,
                # but are not in the method's param list
                wrt_diff_vars.append((p_name, p_type))
        if wrt_diff_vars:
            method_params = method_params + wrt_diff_vars

        scalar_only = all(pt == "ℝ" for _, pt in method.get("params", []))

        method_resolved = None
        if resolved_methods is not None and not wrt_diff_vars:
            method_resolved = resolved_methods.get(f"{name}.{method['name']}")
        method_arg = {**method, "params": method_params}
        try:
            m_lines = emit_method(method_arg,
                                  all_params,
                                  constructor_params,
                                  ast_to_torch_expr,
                                  scalar_only,
                                  resolved=method_resolved,
                                  resolved_names=resolved_names,
                                  grad_targets=grad_targets,
                                  dim_lets=dim_lets.get(method["name"]),
                                  field_grad_targets=field_grad_targets)
        except Exception:
            # Method was CIC verified but torch_lowering failed
            # fall back to raw-AST codegen for this method.
            if method_resolved is not None:
                print(f"  (CIC: lowering method '{name}.{method['name']}' ")
            m_lines = emit_method(method_arg,
                                  all_params,
                                  constructor_params,
                                  ast_to_torch_expr,
                                  scalar_only,
                                  resolved_names=resolved_names,
                                  dim_lets=dim_lets.get(method["name"]),
                                  field_grad_targets=field_grad_targets)
        class_lines.extend(m_lines)

    return "\n".join(class_lines)


def make_parser_rules():
    """
    PLY grammar functions for Physika class syntax.
    """

    def p_statement_class_no_params(p):
        """statement : CLASS ID COLON NEWLINE INDENT class_items DEDENT"""
        # Class with fields declared in the body (no constructor params).
        # Example:
        #   class Particle:
        #       mass : ℝ
        #       def kinetic_energy() : ℝ:
        #           .
        #           .
        #           .
        # Parameters:
        #   p[2] - class name
        #   p[6] - list of class_item nodes with field_decl and method_def
        from physika import parser as parser_mod
        name = p[2]
        class_def = build_class(None, p[6])
        parser_mod.symbol_table[name] = {"type": "class", "value": class_def}
        p[0] = ("class_def", name)

    def p_statement_class_with_params(p):
        """statement : CLASS ID LPAREN params RPAREN COLON NEWLINE INDENT class_items DEDENT"""
        # class with explicit constructor params in the header, usually to
        # define DL models and layers.
        # Example:
        #   class HNN(W1: ℝ[M,N], b1: ℝ[M]):
        #       def λ(x: ℝ[N]) → ℝ:
        # Parameters:
        #   p[2] - class name
        #   p[4] - constructor param list with types
        #   p[9] - list of class_item nodes with field_decl and method_def
        from physika import parser as parser_mod
        name = p[2]
        class_def = build_class(p[4], p[9])
        parser_mod.symbol_table[name] = {"type": "class", "value": class_def}
        p[0] = ("class_def", name)

    def p_class_items_multi(p):
        """class_items : class_items class_item"""
        # Accumulates multiple field/method items into a list.
        # p[1] - existing item list
        # p[2]  (next item appended)
        if isinstance(p[2], list):
            p[0] = p[1] + p[2]
        else:
            p[0] = p[1] + [p[2]]

    def p_class_items_single(p):
        """class_items : class_item"""
        # Base case:
        # A single field or method item starts the list.
        if isinstance(p[1], list):
            p[0] = p[1]
        else:
            p[0] = [p[1]]

    def p_class_item_field(p):
        """class_item : ID COLON type_spec NEWLINE"""
        # Field declaration inside a class body.
        # Example:
        # class Particle:
        #   mass : ℝ
        # Parameters:
        #    p[1] - field name
        #    p[3] - type spec
        p[0] = ("field_decl", p[1], p[3])

    def p_class_item_method(p):
        """class_item : class_method"""
        # Wraps a parsed class_method dict as a method_def item.
        p[0] = ("method_def", p[1])

    def p_class_method_params_body(p):
        """class_method : DEF LAMBDA LPAREN params RPAREN ARROW return_type COLON NEWLINE INDENT func_body_stmts class_method_return DEDENT
                        | DEF ID    LPAREN params RPAREN ARROW return_type COLON NEWLINE INDENT func_body_stmts class_method_return DEDENT
                        | DEF ID    LPAREN params RPAREN COLON return_type COLON NEWLINE INDENT func_body_stmts class_method_return DEDENT"""
        # Method with params and statements.
        #  methods; arrow → or colon : return-type separator.
        # Example:
        #   def loss(H: ℝ, target: ℝ[N]) → ℝ:
        #       dH : ℝ = grad(H, x)
        #       return dH
        # Parameters:
        #   p[2] - method name
        #   p[4] - params
        #   p[7] - return type
        #   p[11] - body statements
        #   p[12] - return node
        p[0] = {
            "name": p[2],
            "params": p[4],
            "return_type": p[7],
            "statements": p[11],
            "body": unwrap_return(p[12])
        }

    def p_class_method_params_simple(p):
        """class_method : DEF LAMBDA LPAREN params RPAREN ARROW return_type COLON NEWLINE INDENT class_method_return DEDENT
                        | DEF ID    LPAREN params RPAREN ARROW return_type COLON NEWLINE INDENT class_method_return DEDENT
                        | DEF ID    LPAREN params RPAREN COLON return_type COLON NEWLINE INDENT class_method_return DEDENT"""
        # Method with params and a single return expression (no statements between return and method definition).  # noqa :E501
        # Example:
        #   def dot(other: Vec) → ℝ:
        #       return this.x * other.x + this.y * other.y
        # Parameters:
        #   p[2] - method name
        #   p[4] - params
        #   p[7] - return type
        #   p[11] - return node
        p[0] = {
            "name": p[2],
            "params": p[4],
            "return_type": p[7],
            "statements": [],
            "body": unwrap_return(p[11])
        }

    def p_class_method_no_params_body(p):
        """class_method : DEF ID LPAREN RPAREN ARROW return_type COLON NEWLINE INDENT func_body_stmts class_method_return DEDENT
                        | DEF ID LPAREN RPAREN COLON return_type COLON NEWLINE INDENT func_body_stmts class_method_return DEDENT"""
        # Method with no params and intermediate statements before the return.
        # Example:
        #   def ke() : ℝ:
        #       v2 : ℝ = sum(this.vel * this.vel)
        #       return 0.5 * this.mass * v2
        # Parameters:
        #   p[2] - method name
        #   p[6] - return type
        #   p[10] - body statements
        #   p[11] - return node
        p[0] = {
            "name": p[2],
            "params": [],
            "return_type": p[6],
            "statements": p[10],
            "body": unwrap_return(p[11])
        }

    def p_class_method_no_params_simple(p):
        """class_method : DEF ID LPAREN RPAREN ARROW return_type COLON NEWLINE INDENT class_method_return DEDENT
                        | DEF ID LPAREN RPAREN COLON return_type COLON NEWLINE INDENT class_method_return DEDENT"""
        # Method with no params and a single return expression.
        # Example:
        #   def norm_sq() : ℝ:
        #       return this.x * this.x + this.y * this.y
        # Parameters:
        #   p[2] - method name
        #   p[6] - return type
        #   p[10] - return node
        p[0] = {
            "name": p[2],
            "params": [],
            "return_type": p[6],
            "statements": [],
            "body": unwrap_return(p[10])
        }

    def p_class_method_void(p):
        """class_method : DEF ID LPAREN params RPAREN COLON NEWLINE INDENT func_body_stmts DEDENT
                        | DEF ID LPAREN RPAREN COLON NEWLINE INDENT func_body_stmts DEDENT"""
        # Void method
        # no return type and no return statement.
        # Example:
        #   def train(J: ℝ, h: ℝ, n: ℝ, n_steps: ℕ, lr: ℝ):
        #       for step : ℕ(n_steps):
        #           .
        #           .
        #           .
        # Paremeters:
        #   p[2] - method name
        #   p[4] - params
        #   p[9] - body statements

        # Contains class params:
        # DEF ID ( params ) : NEWLINE INDENT stmts DEDENT
        if len(p) == 11:
            p[0] = {
                "name": p[2],
                "params": p[4],
                "return_type": None,
                "statements": p[9],
                "body": None,
            }
        # No params:
        # DEF ID (        ) : NEWLINE INDENT stmts DEDENT
        else:
            p[0] = {
                "name": p[2],
                "params": [],
                "return_type": None,
                "statements": p[8],
                "body": None,
            }

    def p_class_method_return_single(p):
        """class_method_return : RETURN func_expr NEWLINE
                               | func_expr NEWLINE"""
        # Single value return at the end of a class method.
        # Example:
        #   return this.x * this.x + this.y * this.y
        # Parameters:
        #   p[2] - return expression
        if len(p) == 4:
            p[0] = ("return_single", p[2])
        else:
            p[0] = ("return_single", p[1])

    def p_class_method_return_tuple(p):
        """class_method_return : RETURN return_expr_list NEWLINE"""
        # N-value tuple return at the end of a class method.
        # Example:
        #   return new_pos, new_vel, new_acc
        # Parameters:
        #   p[2] - list of expressions from return_expr_list
        p[0] = ("return_tuple", *p[2])

    def p_field_access(p):
        """factor      : factor DOT ID
           func_factor : func_factor DOT ID"""
        # Read a field from a class instance.
        # Example:
        #   vec.x
        # Parameters:
        #   p[1] - class instance
        #   p[3] - field name
        p[0] = ("field_access", p[1], p[3])

    def p_method_call(p):
        """factor      : factor DOT ID LPAREN args RPAREN
           func_factor : func_factor DOT ID LPAREN func_args RPAREN"""
        # Call a method on a class instance
        # Example:
        #   a.dot(b)
        # Parameters:
        #   p[1] - class instance
        #   p[3] - method name
        #   p[5] - argument list
        p[0] = ("method_call", p[1], p[3], p[5] or [])

    def p_type_class(p):
        """type_spec : ID"""
        # User defined class type.
        # Example:
        #   pos : Particle
        # Parameters:
        #   p[1] - class name used as a type annotation
        # R, Z and N are the scalar types ℝ, ℤ and ℕ.
        p[0] = ASCII_TYPES.get(p[1], ("struct_type", p[1]))

    def p_func_body_stmt_method_call(p):
        """func_body_stmt : func_factor DOT ID LPAREN func_args RPAREN NEWLINE"""
        # Method call used as a statement.
        # Example:
        #   inside another method
        #   p.step(force, dt)
        # Parameters:
        #   p[1] - class instance
        #   p[3] - method name
        #   p[5] - argument list
        p[0] = ("body_expr", ("method_call", p[1], p[3], p[5] or []))

    def p_func_body_stmt_field_assign(p):
        """func_body_stmt : func_factor DOT ID EQUALS func_expr NEWLINE"""
        # Field assignment on an instance inside a method.
        # Example:
        #   this.b = b
        # Parameters:
        #   p[1] - object expression ("var", "this")
        #   p[3] - field name
        #   p[5] - value expression
        p[0] = ("body_field_assign", p[1], p[3], p[5])

    def p_for_statement_field_assign(p):
        """for_statement : func_factor DOT ID EQUALS func_expr NEWLINE"""
        # Field assignment inside a for loop
        # Example:
        #   for i:ℕ(epochs):
        #       model.W1 = optimizer.step(model.W1, dW1)
        # Parameters:
        #   p[1] - object expression ("var", "this")
        #   p[3] - name of field/var being assigned
        #   p[5] - rhs expression
        p[0] = ("for_field_assign", p[1], p[3], p[5])

    def p_for_statement_method_call(p):
        """for_statement : func_factor DOT ID LPAREN func_args RPAREN NEWLINE"""
        # Method call used as a statement inside a top-level for or if body.
        # Example:
        #   for i:ℕ(epochs):
        #       model.train_step(x, y)
        # Parameters:
        #   p[1] - class instance
        #   p[3] - method name
        #   p[5] - argument list
        p[0] = ("body_expr", ("method_call", p[1], p[3], p[5] or []))

    def p_member_expr_base(p):
        """member_expr : ID"""
        # Base case for member expression.
        # Parameters:
        #   p[1] - variable name
        # Returns:
        #   ("var", name)
        p[0] = ("var", p[1])

    def p_member_expr_field(p):
        """member_expr : member_expr DOT ID"""
        # Recursive field access on a member expression.
        # Example:
        #   this.x
        #   this.model.bias
        # Parameters:
        #   p[1] - object expression
        #   p[3] - field name
        # Returns:
        #   ("field_access", object, field_name)
        p[0] = ("field_access", p[1], p[3])

    def p_member_expr_method(p):
        """member_expr : member_expr DOT ID LPAREN func_args RPAREN"""
        # Recursive method call on a member expression.
        # Example:
        #   this.model.forward(x)
        # Parameters:
        #   p[1] - object expression
        #   p[3] - method name
        #   p[5] - argument list
        # Returns:
        #   ("method_call", object, method_name, args)
        p[0] = ("method_call", p[1], p[3], p[5] or [])

    def p_func_loop_stmt_field_assign(p):
        """func_loop_stmt : member_expr DOT ID EQUALS func_expr NEWLINE"""
        # Field assignment on an instance inside a for loop.
        # Example:
        #   this.b = b
        # Parameters:
        #   p[1] - object expression ("var", "this")
        #   p[3] - field name
        #   p[5] - value expression
        p[0] = ("body_field_assign", p[1], p[3], p[5])

    def p_func_loop_stmt_field_index_assign_nd(p):
        """func_loop_stmt : member_expr LBRACKET multi_index_list RBRACKET EQUALS func_expr NEWLINE"""
        # Indexed assignment to a field inside a class-method loop.
        # Example:
        #   this.learnable_params[i] = (
        #       this.learnable_params[i] - lr * learnable_grads[i]
        #   )
        # Parameters:
        #   p[1] - target member expression
        #   p[3] - list of index expressions
        #   p[6] - right-hand-side expression
        p[0] = ("for_index_assign_nd", p[1], p[3], p[6])

    def p_func_loop_stmt_method_call(p):
        """func_loop_stmt : member_expr DOT ID LPAREN func_args RPAREN NEWLINE"""
        # Method call used as a statement inside a for loop of a class method.
        # Example:
        # class PhysikaClass:
        #   def loss(preds: ℝ[n], target: ℝ[n]) → ℝ:
        #       ...
        #   def train(target: ℝ[n], n_steps: ℕ):
        #       for step : ℕ(n_steps):
        #           loss: ℝ = this.loss(this(target), target)
        # Parameters:
        #   p[1] - class instance expression ("var", "this")
        #   p[3] - method name
        #   p[5] - argument list
        p[0] = ("body_expr", ("method_call", p[1], p[3], p[5] or []))

    return [
        p_statement_class_no_params,
        p_statement_class_with_params,
        p_class_items_multi,
        p_class_items_single,
        p_class_item_field,
        p_class_item_method,
        p_class_method_params_body,
        p_class_method_params_simple,
        p_class_method_no_params_body,
        p_class_method_no_params_simple,
        p_class_method_return_single,
        p_class_method_return_tuple,
        p_field_access,
        p_method_call,
        p_type_class,
        p_func_body_stmt_method_call,
        p_func_body_stmt_field_assign,
        p_for_statement_field_assign,
        p_for_statement_method_call,
        p_class_method_void,
        p_member_expr_base,
        p_member_expr_field,
        p_member_expr_method,
        p_func_loop_stmt_field_assign,
        p_func_loop_stmt_field_index_assign_nd,
        p_func_loop_stmt_method_call,
    ]


class ClassFeature(ELF):
    """
    Physika classes implemented as an ELF subclass.

    ``ClassFeature`` injects rules via ``REGISTRY`` at lexer, parser, type
    checker, and code generator.

    **Lexer rules**
    Adds two new tokens, ``CLASS`` reserved keyword (``"class"``) and ``DOT``
    token (``"."``) for field and method access

    **Parser rules**
    Twenty-six PLY grammar functions (see ``make_parser_rules``) handle class
    declarations with and without constructor parameters, field
    declarations, method definitions, and single or two tuple valued returns.

    **Type rules**
    Registers ``class_env`` entries so the type checker can
    resolve field types, method calls and constructor calls.

    **Forward rules**
    Three code-generation handlers were defined. ``class_def`` emits a complete
    ``nn.Module``. ``field_access`` emits ``obj.field``. ``method_call`` emits
    ``obj.method(args)``.

    Physika classes are fully differentiable using Pytroch as backend. Scalar
    and tensor constructor parameters are converted to ``torch.as_tensor``
    objects. Parameters used inside a forward method are wrapped in
    ``nn.Parameter``.

    Physika syntax example (see ``examples/physika_class.phyk``)::

        class Vec:
            x : ℝ
            y : ℝ
            def dot(other : Vec) : ℝ:
                return this.x * other.x + this.y * other.y
            def norm_sq() : ℝ:
                return this.x * this.x + this.y * this.y

        a = Vec(3.0, 4.0)
        a.norm_sq()

    Examples
    --------
    >>> from physika.lexer import lexer
    >>> from physika.parser import parser, symbol_table
    >>> from physika.utils.ast_utils import build_unified_ast
    >>> from physika.codegen import from_ast_to_torch
    >>> def run_phyk(src):
    ...     symbol_table.clear()
    ...     lexer.lexer.lineno = 1
    ...     ast = build_unified_ast(parser.parse(src, lexer=lexer), symbol_table)
    ...     exec(from_ast_to_torch(ast, print_code=False), {})

    >>> # Physika class example
    >>> src = '''
    ... class Vec:
    ...     x : ℝ
    ...     y : ℝ
    ...     def norm_sq() : ℝ:
    ...         return this.x * this.x + this.y * this.y
    ... a = Vec(3.0, 4.0)
    ... a.x
    ... a.y
    ... a.norm_sq()
    ... '''

    >>> # Execute code and verify outputs
    >>> run_phyk(src)
    3.0 ∈ ℝ
    4.0 ∈ ℝ
    25.0 ∈ ℝ
    """
    name = "physika-class"

    def __init__(self):
        """
        Initialize empty ClassFeature instance.

        Attributes
        ----------
        learnable_params : set[str]
            Variable names of learnable parameters which belongs to class
            (nn.Module) with a forward method. These names are used during
            code generation to identify assignments that should update
            learnable parameters under ``torch.no_grad()``.

        Examples
        --------
        >>> from physika.features.classes import ClassFeature
        >>> feature = ClassFeature()
        >>> feature.learnable_params
        set()
        >>> feature.learnable_params.update({"W1", "b1"})
        >>> "W1" in feature.learnable_params
        True    
        """
        self.learnable_params = set()

    def lexer_rules(self) -> dict:
        """
        Adds two new tokens, ``CLASS`` reserved keyword (``"class"``) and
        ``DOT`` token (``"."``) for field and method access.

        Returns
        -------
        dict
            Dictionary with reserved keywords, tokens and tokens functions

        Examples
        --------
        >>> from physika.features import ClassFeature
        >>> rules = ClassFeature().lexer_rules()
        >>> rules["reserved"]
        {'class': 'CLASS'}
        >>> rules["tokens"]
        ['CLASS', 'DOT']

        """

        def t_DOT(t: Any) -> Any:
            # regex matches a dot (".") for field and method access
            r"\."
            return t

        return {
            "reserved": {
                "class": "CLASS"
            },
            "tokens": ["CLASS", "DOT"],
            "token_funcs": [t_DOT],
        }

    def parser_rules(self) -> list:
        """
        Override ``parser_rules`` handler for new grammar rules.

        The PLY grammar functions (see ``make_parser_rules``) handle class
        declarations with and without constructor parameters, field declarations
        , method definitions, and single or two tuple valued returns.

        Returns
        -------
        list
            List of PLY grammar functions to be injected into ``physika.parser``.

        Examples
        --------
        >>> from physika.features import ClassFeature
        >>> rules = ClassFeature().parser_rules()
        >>> len(rules)
        23
        >>> rules[0].__name__
        'p_statement_class_no_params'
        """
        return make_parser_rules()

    def type_rules(self) -> dict:
        """
        Registers two type-checking handlers that validate field access and
        method calls on class instances. ``field_access``infers ``obj.field``
        by looking up the field name in the class_env and returns its declared
        type. Raises an error if the field does not exist or if a class
        constructor is not instance. ``method_call`` infers 
        ``obj.method(args)`` by checking the number of arguments and types
        against the method's declared parameters and returning its declared
        return type. Raises an error if the method does not exist
        or if argument types do not match.

        Returns
        -------
        dict
            Dispatch table mapping ``"field_access"`` and ``"method_call"`` AST
            tags to their type inference handlers.

        Examples
        --------
        >>> from physika.features import ClassFeature
        >>> rules = ClassFeature().type_rules()
        >>> sorted(rules.keys())
        ['field_access', 'method_call']
        """
        from physika.utils.types import (TInstance, TList, TScalar, TTensor,
                                         T_COMPLEX, T_REAL, Substitution,
                                         new_var)
        from physika.utils.type_checker_utils import from_typespec, type_to_str
        from typing import Callable, Any

        def learnable_params_type(class_name: str, class_env: dict,
                                  func_env: dict) -> TList:
            """
            Type of ``obj.learnable_params``: the list of parameter types.

            The elements are known for a model (a class with a ``λ`` method)
            built only from scalars and tensors. Submodules add parameters of
            their own, so the elements are then left unknown.

            Examples
            --------
            >>> from physika.features import ClassFeature
            >>> from physika.utils.types import TInstance, Substitution
            >>> check_field = ClassFeature().type_rules()["field_access"]
            >>> func_env = {"Net": (["ℝ", ("tensor", [(3, "invariant")])], TInstance("Net"))}
            >>> class_env = {"Net": {"fields": [], "methods": {"λ": {}}}}
            >>> def infer(expr, env, s, *_):
            ...     return TInstance("Net"), s
            >>> node = ("field_access", ("var", "net"), "learnable_params")
            >>> t, _ = check_field(node, {}, Substitution(), func_env, class_env, print, infer)
            >>> t.elements
            (ℝ, ℝ[3])
            """
            types = [
                t if isinstance(t, (TScalar, TTensor)) else from_typespec(t)
                for t in func_env.get(class_name, ([], None))[0]
            ]
            if ("λ" not in class_env[class_name].get("methods", {}) or
                    not all(isinstance(t, (TScalar, TTensor)) for t in types)):
                return TList(None)
            return TList(
                tuple(t for t in types
                      if isinstance(t, TTensor) or t in (T_REAL, T_COMPLEX)))

        def check_not_constructor(
            expr: tuple,
            class_env: dict,
            add_error: Callable[[str], None],
            expr_name: str,
        ) -> bool:
            """
            Physika classes must be initialized before accesing fields
            or methods. This function checks this behavior by looking at
            ASTNodes for classes fields and methods and comparing if these
            are also defined in the class enviroment.

            Parameters
            ----------
            expr: tuple
                ASTNode for the defined class that contains the parsed
                information for `field_access` or `method_call` expressions.
            class_env: dict
                Dictionary that contains details about fields, methods, and
                types used inside a class.
            add_error: Callable[[str], None]
                Append function to register an error.
            what: str
                Expression that is being called on a non-initialized class
                (``field_access`` or ``method_call``).

            Returns
            -------
            bool
                True if trying to accesing a field without class instance, False
                otherwise.

            Examples
            --------
            >>> from physika.features import ClassFeature
            >>> rules = ClassFeature().type_rules()
            >>> check_field = rules["field_access"]
            >>> class_env = {"Particle": {"class_params": [("x", "ℝ")], "fields": [], "methods": {}}}
            >>> # Wrong Particle.x, needs to be an instance first
            >>> node = ("field_access", ("var", "Particle"), "x")
            >>> def infer(expr, env, s):
            ...     return None, s
            >>> errors = []
            >>> _ = check_field(node, {}, {}, {}, class_env, errors.append, infer)
            >>> errors[0]
            "'Particle' is a class constructor, not an instance; use an instance to access field 'x'"
            """

            # ('field_access', ('var', 'Vect'), 'x')
            # is equivalent of:
            # Vect.x
            # where Vect is a Physika class
            if (isinstance(expr, tuple) and expr[0] == "var"
                    and expr[1] in class_env):
                add_error(
                    f"'{expr[1]}' is a class constructor, not an instance; "
                    f"use an instance to access {expr_name}")
                return True
            return False

        def check_field_access(
            node: tuple,
            env: dict,
            s: Substitution,
            func_env: dict,
            class_env: dict,
            add_error: Callable[[str], None],
            infer_expr: Callable[..., tuple],
        ) -> tuple[Any, Substitution]:
            """
            Type rules for ``field_access`` AST node.

            Infers the type of class instance, then looks ``field`` in the class
            definition to return its declared type. Registers an error if the
            field does not exist or if a class constructor is used
            directly instead of an instance.

            Parameters
            ----------
            node : tuple
                AST node of the form ``("field_access", obj_expr, field_name)``.
            env : dict
                Current type environment mapping variable names to their types.
            s : Substitution
                Substitution dict containing bindings accumulated so far.
            func_env : dict
                Function definitions available in scope.
            class_env : dict
                Class definitions mapping class names to their parameters and
                variables.
            add_error : Callable[[str], None]
                Callback to register a type error message.
            infer_expr : Callable
                Type inference function for sub-expressions.

            Returns
            -------
            tuple[Any, Substitution]
                The inferred field type and the updated substitution, or
                ``(None, s)`` if the type cannot be resolved.

            Examples
            --------
            >>> from physika.features import ClassFeature
            >>> from physika.utils.types import TInstance, Substitution
            >>> rules = ClassFeature().type_rules()
            >>> check_field = rules["field_access"]
            >>> s = Substitution()
            >>> class_env = {"Vec": {"class_params": [("x", "ℝ"), ("y", "ℝ")], "fields": [], "methods": {}}}
            >>> def infer(expr, env, s):
            ...     return TInstance("Vec"), s
            >>> node = ("field_access", ("var", "v"), "x")
            >>> t, _ = check_field(node, {}, s, {}, class_env, print, infer)
            >>> t
            ('scalar',)
            """
            _, obj_expr, field_name = node

            obj_type, s = infer_expr(obj_expr, env, s, func_env, class_env,
                                     add_error)
            if obj_type is not None:
                obj_type = s.apply(obj_type)

            if isinstance(obj_type, TInstance):
                # get class info (fields, methods, returm types)
                info = class_env.get(obj_type.class_name)
                if info:
                    all_fields = dict(
                        info.get("class_params", []) + info.get("fields", []))
                    if field_name in all_fields:
                        field_type = from_typespec(all_fields[field_name])
                        return (field_type
                                if field_type is not None else new_var()), s
                    # both are defined on every generated class
                    if field_name in ("learnable_params", "params"):
                        return learnable_params_type(obj_type.class_name,
                                                     class_env, func_env), s
                    add_error(
                        f"Class '{obj_type.class_name}' has no field '{field_name}'"
                    )
                    return None, s
            elif obj_type is None:
                # Case ClassName.field where ClassName is `var` not TInstance (error)
                if check_not_constructor(obj_expr, class_env, add_error,
                                         f"field '{field_name}'"):
                    return None, s
            # Field of a foreign object
            return new_var(), s

        def check_method_call(
            node: tuple,
            env: dict,
            s: Substitution,
            func_env: dict,
            class_env: dict,
            add_error: Callable[[str], None],
            infer_expr: Callable[..., tuple],
        ) -> tuple[Any, Substitution]:
            """
            Type inference rules fpr ``method_call`` AST nodes.

            Based on a ``method`` definition in a class, validates arguments
            and types against the method's declared parameters. Returns its
            declared return type.
            
            Registers an error if the method does not exist, argument count mismatches, or
            argument types do not match.

            Parameters
            ----------
            node : tuple
                AST node of the form
                ``("method_call", obj_expr, method_name, args)``.
            env : dict
                Current type environment mapping variable names to their types.
            s : Substitution
                Substitution dict containing bindings accumulated so far.
            func_env : dict
                Function definitions available in scope.
            class_env : dict
                Class definitions mapping class names to their definition dicts.
            add_error : Callable[[str], None]
                Callback to register a type error message.
            infer_expr : Callable
                Recursive type inference function for sub-expressions.

            Returns
            -------
            tuple[Any, Substitution]
                The inferred return type of the method and the updated
                substitution, or ``(None, s)`` if the type cannot be resolved.

            Examples
            --------
            >>> from physika.features import ClassFeature
            >>> from physika.utils.types import TInstance, Substitution
            >>> rules = ClassFeature().type_rules()
            >>> check_method = rules["method_call"]
            >>> s = Substitution()
            >>> ke = {"params": [], "return_type": "R"}
            >>> class_env = {"Particle": {"class_params": [("mass", "R")], "fields": [], "methods": {"ke": ke}}}
            >>> def infer(expr, env, s):
            ...     return TInstance("Particle"), s
            >>> node = ("method_call", ("var", "p"), "ke", [])
            >>> t, _ = check_method(node, {}, s, {}, class_env, print, infer)
            >>> t
            ('scalar',)
            """
            from physika.utils.type_checker_utils import class_dims, instantiate, scalar_list_as_array, unify, with_declared_dims
            _, obj_expr, method_name, args = node

            obj_type, s = infer_expr(obj_expr, env, s, func_env, class_env,
                                     add_error)
            if obj_type is not None:
                obj_type = s.apply(obj_type)
            # check proper method call ClassName.method() (classes must be first initialized)
            # this expression "ClassName.method()" would have the form of "('var', ClassName)"
            # which will infer to None
            if obj_type is None:

                if check_not_constructor(obj_expr, class_env, add_error,
                                         f"method '{method_name}'"):
                    return None, s
                # Foreign call such as torch.cumsum(x, 0)
                return new_var(), s

            if isinstance(obj_type, TInstance):
                info = class_env.get(obj_type.class_name)
                if info:
                    methods = info.get("methods", {})
                    if method_name in methods:
                        method_info = methods[method_name]
                        expected_params = method_info.get("params", [])
                        # Another instance may have other sizes, `this` has
                        # the ones that the calling method sees.
                        fixed = (class_dims(obj_type.class_name, class_env)
                                 if obj_expr == ("var", "this") else ())
                        signature, fresh_dims = instantiate([
                            from_typespec(spec) for _, spec in expected_params
                        ] + [from_typespec(method_info.get("return_type"))],
                                                            fixed)
                        *expected_types, return_type = signature

                        # check args matches
                        if len(args) != len(expected_params):
                            add_error(
                                f"Method '{obj_type.class_name}.{method_name}' expects "
                                f"{len(expected_params)} argument(s), got {len(args)}"
                            )
                        else:
                            for arg, (pname, _), expected_type in zip(
                                    args, expected_params, expected_types):
                                # Type check args
                                arg_type, s = infer_expr(
                                    arg, env, s, func_env, class_env,
                                    add_error)
                                if arg_type is not None:
                                    arg_type = scalar_list_as_array(
                                        expected_type, s.apply(arg_type))

                                # skip if either type is unknown
                                if expected_type is None or arg_type is None:
                                    continue

                                # unify arg_type and expected_type
                                try:
                                    s = unify(expected_type, arg_type, s)
                                except TypeError as e:
                                    add_error(
                                        with_declared_dims(
                                            f"Method '{obj_type.class_name}.{method_name}' "
                                            f"parameter '{pname}': expected "
                                            f"'{type_to_str(expected_type)}', "
                                            f"got '{type_to_str(s.apply(arg_type))}'"
                                            f": {e}", fresh_dims))

                        if return_type is None:
                            return new_var(), s
                        if isinstance(return_type, tuple):
                            return ("tuple_type", [
                                s.apply(t) if t is not None else None
                                for t in return_type[1]
                            ]), s
                        return s.apply(return_type), s

                    add_error(
                        f"Class '{obj_type.class_name}' has no method '{method_name}'"
                    )
                    return None, s
            return new_var(), s

        return {
            "field_access": check_field_access,
            "method_call": check_method_call,
        }

    def forward_rules(self) -> dict:
        """
        Three code-generation handlers were defined. ``class_def`` emits a complete
        ``nn.Module``. ``field_access`` emits ``obj.field``. ``method_call`` emits
        ``obj.method(args)``.

        Physika classes are fully differentiable using Pytroch as backend. Scalar
        and tensor constructor parameters are converted to ``torch.as_tensor``
        objects. Parameters used inside a forward method are wrapped in
        ``nn.Parameter``.

        Returns
        -------
        dict
            Dictionary containg code generation handlers.

        Examples
        --------
        >>> from physika.features import ClassFeature
        >>> from physika.features.classes import build_class
        >>> rules = ClassFeature().forward_rules()
        >>> class_def = build_class([("mass", "ℝ")], [])
        >>> code = rules["class_def"](("class_def", "Particle", class_def), **{})
        
        >>> # Physika code:
        >>> # class Particle:
        >>> #   mass: ℝ

        >>> nl = chr(10) # unicode for \n
        >>> expected = nl.join([
        ...     "class Particle(nn.Module):",
        ...     "    def __init__(self, mass):",
        ...     "        super().__init__()",
        ...     "        self.mass = torch.as_tensor(mass).to(torch.get_default_dtype())",
        ...     "        self.learnable_params = [self.mass]",
        ...     "",
        ...     "    @property",
        ...     "    def params(self):",
        ...     "        return list(self.parameters())",
        ...     "",
        ...     "    def update(self, lr, grads):",
        ...     "        with torch.no_grad():",
        ...     "            for p, g in zip(self.parameters(), grads):",
        ...     "                if g is not None:",
        ...     "                    p -= lr * g",
        ... ])
        >>> code == expected
        True
        """

        def emit_field_access(node: tuple, to_expr: Callable, **ctx) -> str:
            """
            Emit a Python string attribute acces given a ``field_access`` ASTNode.

            Parameters
            ----------
            node : tuple
                AST node of the form ``("field_access", obj_expr, field_name)``.
            to_expr : Callable
                Recursive codegen function that converts an AST node to a
                Python code string.
            **ctx
                Extra keyword arguments forwarded by the dispatch mechanism;
                not used directly.

            Returns
            -------
            str
                Python attribute access string, e.g. ``"p.mass"``.

            Examples
            --------
            >>> from physika.features import ClassFeature
            >>> rules = ClassFeature().forward_rules()
            >>> emit = rules["field_access"]
            >>> node = ("field_access", ("var", "p"), "mass")
            >>> emit(node, lambda n: n[1])
            'p.mass'
            """
            _, obj_expr, field_name = node
            return f"{to_expr(obj_expr)}.{field_name}"

        def emit_method_call(node: tuple, to_expr: Callable, **ctx) -> str:
            """
            Generates a ``method_call`` AST node as a Python method call.

            Parameters
            ----------
            node : tuple
                AST node of the form
                ``("method_call", obj_expr, method_name, args)``.
            to_expr : Callable
                Recursive codegen function that converts an AST node to a
                Python expression string.
            **ctx
                Extra keyword arguments forwarded by the dispatch mechanism;
                not used directly.

            Returns
            -------
            str
                Python method call string, e.g. ``"p.ke()"``.

            Examples
            --------
            >>> from physika.features import ClassFeature
            >>> rules = ClassFeature().forward_rules()
            >>> emit = rules["method_call"]
            >>> node = ("method_call", ("var", "p"), "ke", [])
            >>> emit(node, lambda n: n[1])
            'p.ke()'
            """
            _, obj_expr, method_name, args = node
            if (obj_expr == ("var", "torch") and method_name == "cat" and args
                    and args[0][0] == "array"):
                # cat consumes a sequence, even when the shapes differ.
                items = ", ".join(to_expr(a) for a in args[0][1])
                args_str = ", ".join([f"[{items}]"] +
                                     [to_expr(a) for a in args[1:]])
            elif (obj_expr == ("var", "torch") and method_name == "log"
                  and len(args) == 1):
                args_str = f"_math_tensor({to_expr(args[0])})"
            else:
                args_str = ", ".join(to_expr(a) for a in args)
            return f"{to_expr(obj_expr)}.{method_name}({args_str})"

        def emit_class_def(node: tuple, **ctx) -> str:
            """
            Emit a ``class_def`` AST node as a full PyTorch ``nn.Module`` class.

            Converts ``("class_def", name, class_def)`` into a Python source
            string by calling to ``generate_class``, which produces the
            ``__init__``, method defs, and ``params``/``update`` helpers.

            Parameters
            ----------
            node : tuple
                AST node of the form ``("class_def", name, class_def)`` where
                ``class_def`` is the dict returned by ``build_class``.
            **ctx
                Extra keyword arguments forwarded by the dispatch mechanism;
                not used directly.

            Returns
            -------
            str
                Full Python source string for an ``nn.Module`` subclass.

            Examples
            --------
            >>> from physika.features import ClassFeature
            >>> from physika.features.classes import build_class
            >>> rules = ClassFeature().forward_rules()
            >>> emit = rules["class_def"]
            >>> class_def = build_class([("mass", "ℝ")], [])
            >>> code = emit(("class_def", "Particle", class_def))
            >>> "class Particle(nn.Module):" in code
            True
            """
            _, name, class_def = node

            generated_class_def = generate_class(
                name, class_def, method_dim_lets=ctx.get("method_dim_lets"))
            self.learnable_params.update(class_def.get("learnable_params", []))
            return generated_class_def

        def emit_body_expr(node: tuple,
                           to_expr: Callable,
                           current_loop_var=None,
                           **ctx) -> str:
            """
            Emit a ``body_expr`` AST node when a method call is used inside
            a method body or for loop.

            Parameters
            ----------
            node : tuple
                AST node of the form ``("body_expr", method_call)`` where
                ``method_call`` is an AST node representing a method call.
            to_expr : Callable
                Code generation function that converts an  AST node to a
                Pytorch code (generally from_ast_to_torch util function).
            current_loop_var : str, optional
                Name of the current loop variable if inside a for loop,
                by default None.
            **ctx
                Extra keyword arguments forwarded by the dispatch mechanism.

            Returns
            -------
            str
                Python source string for a method call.

            Examples
            --------
            >>> from physika.features import ClassFeature
            >>> from physika.utils.ast_utils import ast_to_torch_expr
            >>> rules = ClassFeature().forward_rules()
            >>> emit = rules["body_expr"]
            >>> method_call = ("method_call", ("var", "p"), "ke", [])
            >>> code = emit(("body_expr", method_call), ast_to_torch_expr, current_loop_var=None)
            >>> "p.ke()" in code
            True
            """
            _, inner_expr = node
            return to_expr(inner_expr, current_loop_var=current_loop_var)

        def emit_body_field_assign(node: tuple,
                                   to_expr: Callable,
                                   current_loop_var=None,
                                   **ctx) -> str:
            """
            Emits a ``body_field_assign`` AST node when a field assignment statement
            is used inside a method body or for loop.

            
            Parameters
            ----------
            node : tuple
                AST node of the form ``('body_field_assign', obj_expr, field_name, expr)`` where
                ``obj_expr`` refers to `this` var name, ``field_name`` the name of the field being
                assigned and ``expr`` the expression to be done.
            to_expr : Callable
                Code generation function that converts an  AST node to a
                Pytorch code (generally ``from_ast_to_torch`` util function).
            current_loop_var : str, optional
                Name of the current loop variable if inside a for loop,
                by default None.
            **ctx
                Extra keyword arguments forwarded by the dispatch mechanism.

            Returns
            -------
            str
                Python source string for a method call.

            Examples
            --------
            >>> from physika.features import ClassFeature
            >>> from physika.utils.ast_utils import ast_to_torch_expr
            >>> rules = ClassFeature().forward_rules()
            >>> emit = rules["body_field_assign"]
            >>> field_assign = ("body_field_assign", ("var", "this"), "b", (add, 1, ("var", "b")))
            >>> code = emit(field_assign, ast_to_torch_expr, current_loop_var=None)
            >>> "self.b = (1 + b)" in code
            True
            """
            _, obj_expr, field_name, expr = node
            raw = to_expr(obj_expr, current_loop_var=current_loop_var)
            val_code = to_expr(expr, current_loop_var=current_loop_var)
            if raw == "this":
                # ``emit_method`` converts buffer field assignments
                return f"self.{field_name} = {val_code}"
            target = f"{raw}.{field_name}"
            if isinstance(obj_expr, tuple) and obj_expr[0] == "var":
                return f"{target} = _set_field({target}, {val_code})"
            return f"{target} = {val_code}"

        def emit_for_field_assign(node: tuple, to_expr: Callable,
                                  **ctx) -> str:
            """
            Emits a ``for_field_assign`` AST node when a field assignment statement
            is used inside Top level for loops.


            Parameters
            ----------
            node : tuple
                AST node of the form
                ``('for_field_assign', target, expr)`` where ``target`` is a
                ``field_access`` node representing the field being assigned and
                ``expr`` is the expression whose value is assigned to the field.
            to_expr : Callable
                Code generation function that converts an AST node to PyTorch
                source code (generally the ``ast_to_torch_expr`` utility function).
            **ctx
                Extra keyword arguments forwarded by the dispatch mechanism.

            Returns
            -------
            str
                Python source string for a method call.
            
            Examples
            --------
            >>> from physika.features import ClassFeature
            >>> from physika.utils.ast_utils import ast_to_torch_expr
            >>> feature = ClassFeature()
            >>> feature.learnable_params.add("W1")
            >>> rules = feature.forward_rules()
            >>> emit = rules["for_field_assign"]
            >>> field_assign = (
            ...     "for_field_assign",
            ...     ("field_access", ("var", "model"), "W1"),
            ...     ("var", "new_W1"),
            ... )
            >>> code = emit(field_assign, ast_to_torch_expr)
            >>> "with torch.no_grad():" in code
            True
            >>> "model.W1.copy_(new_W1)" in code
            True
            """
            _, obj_expr, field_name, expr = node
            raw = to_expr(obj_expr)
            if raw == "this":
                obj_code = "self"
            else:
                obj_code = raw
            val_code = to_expr(expr)
            target_code = f"{obj_code}.{field_name}"

            # update learnable params with ``torch.no_grad()``
            if field_name in self.learnable_params:
                return ("with torch.no_grad():\n"
                        f"      {target_code}.copy_({val_code})")
            return f"{target_code} = _set_field({target_code}, {val_code})"

        return {
            "field_access": emit_field_access,
            "method_call": emit_method_call,
            "class_def": emit_class_def,
            "body_expr": emit_body_expr,
            "body_field_assign": emit_body_field_assign,
            "for_field_assign": emit_for_field_assign
        }
