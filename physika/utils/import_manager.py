from physika.parser import parser
from physika.lexer import lexer
from pathlib import Path
from typing import Optional
from physika.parser import symbol_table
import physika

STDLIB_PATH = Path(physika.__file__).resolve().parent / "std"


def find_module(module_name: str, source_file_path: Path) -> Path:
    """
    Helper function to locate a Physika module file.

    Parameters
    ----------
    module_name : str
        Name of the Physika module
    source_file_path : Path
        Absolute path of the current Physika source file performing the import.

    Returns
    -------
    Path
        Absolute or relative path to the resolved ``.phyk`` module file.

    Examples
    --------
    >>> from pathlib import Path
    >>> from physika.utils.import_manager import find_module
    >>> source_file_path = Path(
    ...     "examples/example_import_statement.phyk"
    ... )
    >>> module_path = find_module(
    ...     "factorial",
    ...     source_file_path
    ... )
    >>> module_path.name
    'factorial.phyk'
    """
    # Split module name with `.`
    module_parts = module_name.split(".")

    if module_parts[0] == "std":
        search_paths = [STDLIB_PATH]
        module_path_str = ".".join(module_parts[1:])
    else:
        search_paths = [
            source_file_path.parent,
            *source_file_path.parent.parents,
        ]
        module_path_str = module_name

    # replace import statement syntax with `/` and add `.phyk` as suffix
    module_file = Path(module_path_str.replace(".", "/")).with_suffix(".phyk")
    for path in search_paths:
        file_name = path / module_file
        if file_name.exists():
            return file_name
    raise ImportError(f"module '{module_name}' not found")


def collect_func_dependencies(func_name: str, module_symbols: dict,
                              visited: set) -> set:
    """
    Recursively collects dependent functions.

    Parameters
    ----------
    func_name : str
        The function name to collect depdendencies for.
    module_symbols : dict
        Symbol table of the imported module
    visited : set
        Set of already-visited function names

    Returns
    -------
    set
        Set of all function names that ``func_name`` depends on
        (also include ``func_name`` itself).

    Examples
    --------
    >>> from physika.utils.import_manager import collect_func_dependencies
    >>> module_symbols = {
    ...     "dependent_f": {
    ...         "type": "function",
    ...         "value": {
    ...             "params": [("x", "ℝ")],
    ...             "return_type": "ℝ",
    ...             "body": ("pow", ("var", "x"), ("num", 2)),
    ...             "has_loop": False,
    ...             "statements": []
    ...         }
    ...     },
    ...     "square_f": {
    ...         "type": "function",
    ...         "value": {
    ...             "params": [("x", "ℝ")],
    ...             "return_type": "ℝ",
    ...             "body": ("call", "dependent_f", [("var", "x")]),
    ...             "has_loop": False,
    ...             "statements": []
    ...         }
    ...     }
    ... }
    >>> collect_func_dependencies("square_f", module_symbols, set()) == {
    ...     "square_f", "dependent_f"
    ... }
    True
    """
    if func_name in visited or func_name not in module_symbols:
        return visited
    visited.add(func_name)
    # AST node of function
    func_def = module_symbols[func_name]["value"]
    nodes_to_check = [func_def.get("body")] + func_def.get("statements", [])

    while nodes_to_check:
        node = nodes_to_check.pop()
        if isinstance(node, tuple):
            # find "call" AST
            if node[0] == "call":
                collect_func_dependencies(node[1], module_symbols, visited)
            nodes_to_check.extend(node[1:])
        elif isinstance(node, list):
            nodes_to_check.extend(node)

    return visited


def _top_level_names(module_ast: list) -> dict:
    """
    Map each top-level name defined by a module (function, class or
    global declaration) to the AST node that defines it.
    """
    defs: dict = {}
    for node in module_ast:
        if (isinstance(node, tuple) and len(node) > 1
                and isinstance(node[1], str)
                and node[0] in ("func_def", "class_def", "decl")):
            defs[node[1]] = node
    return defs


_BINDER_TAGS = ("decl", "assign", "pluseq", "for", "unpack")


def _bound_names(tree) -> set:
    """
    Names bound locally inside a definition: parameters, class fields,
    assignment targets and loop / for-expression indices. These shadow
    module globals of the same name, so they are not dependencies.
    """
    bound: set = set()
    stack = [tree]
    while stack:
        node = stack.pop()
        if isinstance(node, dict):
            for key in ("params", "class_params", "fields"):
                for entry in node.get(key) or []:
                    if isinstance(entry, (tuple, list)) and entry and \
                            isinstance(entry[0], str):
                        bound.add(entry[0])
            stack.extend(node.values())
        elif isinstance(node, (tuple, list)):
            if (isinstance(node, tuple) and len(node) > 1
                    and isinstance(node[0], str)
                    and any(tag in node[0] for tag in _BINDER_TAGS)):
                target = node[1]
                if isinstance(target, str):
                    bound.add(target)
                elif isinstance(target, list):
                    bound.update(t for t in target if isinstance(t, str))
            stack.extend(node)
    return bound


def _referenced_names(tree) -> set:
    """
    Collect every name a subtree may refer to at module level: called
    functions (``("call", name, ...)``), variables (``("var", name)``) and
    bare strings, which covers class names used as types or constructors.
    Locally bound names (see ``_bound_names``) are excluded.
    """
    names: set = set()
    stack = [tree]
    while stack:
        node = stack.pop()
        if isinstance(node, str):
            names.add(node)
        elif isinstance(node, (tuple, list)):
            stack.extend(node)
        elif isinstance(node, dict):
            stack.extend(node.values())
    return names - _bound_names(tree)


def collect_dependencies(name: str, module_symbols: dict, top_defs: dict,
                         visited: set) -> set:
    """
    Recursively collect every top-level definition ``name`` depends on:
    functions it calls, classes it uses and global variables it reads
    (e.g. a constant ``π`` used inside a function body).

    Parameters
    ----------
    name : str
        Top-level name to collect dependencies for.
    module_symbols : dict
        Symbol table of the imported module (functions and classes).
    top_defs : dict
        Top-level name -> defining AST node, from ``_top_level_names``.
    visited : set
        Names already collected.

    Returns
    -------
    set
        ``name`` plus everything it transitively depends on.

    Examples
    --------
    >>> from physika.utils.import_manager import collect_dependencies
    >>> module_symbols = {
    ...     "circ": {"type": "function", "value": {
    ...         "params": [("r", "ℝ")], "return_type": "ℝ",
    ...         "body": ("mul", ("var", "π"), ("var", "r")),
    ...         "statements": []}}}
    >>> top_defs = {"π": ("decl", "π", "ℝ", ("num", 3.14), 1),
    ...             "circ": ("func_def", "circ")}
    >>> sorted(collect_dependencies("circ", module_symbols, top_defs, set()))
    ['circ', 'π']
    """
    if name in visited or name not in top_defs:
        return visited
    visited.add(name)
    node = top_defs[name]
    if node[0] in ("func_def", "class_def") and name in module_symbols:
        tree = module_symbols[name]["value"]
    else:
        tree = node[2:]
    for ref in _referenced_names(tree):
        if ref in top_defs and ref != name:
            collect_dependencies(ref, module_symbols, top_defs, visited)
    return visited


def resolve_imports(local_program_ast: list,
                    source_file_path: Path,
                    _active: Optional[set] = None) -> list:
    """
    Resolve imported Physika symbols from external ``.phyk`` modules.

    Parameters
    ----------
    local_program_ast: list
        Parsed AST nodes of the current Physika source file.
    source_file_path: Path
        current file path

    Returns
    -------
    list
        Updated AST with imported definitions resolved and appended.

    Examples
    --------
    >>> from pathlib import Path
    >>> from physika.utils.import_manager import resolve_imports
    >>> local_program_ast = [
    ...     ('import', 'factorial', ['fact']),
    ...     ('expr', ('call', 'fact', [('num', 1.0)]), 0)
    ... ]
    >>> source_file_path = Path(
    ...     "examples/example_import_statement.phyk"
    ... )
    >>> resolved = resolve_imports(
    ...     local_program_ast,
    ...     source_file_path
    ... )
    >>> resolved[0][0]
    'func_def'
    >>> resolved[0][1]
    'fact'
    """
    extra_nodes: list[tuple] = []
    # ids of nodes that came from imports; only these may be replaced by a
    # later import of the same name (the importing file's own definitions
    # are never overwritten)
    imported_ids: set = set()
    for node in local_program_ast:
        if isinstance(node, tuple) and node[0] == "import":
            module_name = node[1]
            symbols = node[2]
            # load and parse the module
            module_path = find_module(module_name, source_file_path)
            with open(module_path, "r", encoding="utf-8") as f:
                source = f.read()

            module_key = str(Path(module_path).resolve())
            active = set() if _active is None else _active
            if module_key in active:
                raise ImportError(f"circular import involving '{module_name}'")

            saved_symbols = symbol_table.copy()
            symbol_table.clear()
            module_ast = parser.parse(source, lexer=lexer)
            # resolve the module's own imports first (transitive imports)
            active.add(module_key)
            try:
                module_ast = resolve_imports(module_ast, Path(module_path),
                                             active)
            finally:
                active.discard(module_key)
            module_symbols = symbol_table.copy()
            # restore original symbol table
            symbol_table.clear()
            symbol_table.update(saved_symbols)
            top_defs = _top_level_names(module_ast)
            for symbol in symbols:
                # collect functions, classes and globals it depends on
                deps = collect_dependencies(symbol, module_symbols, top_defs,
                                            set())

                found = False
                for module_node in module_ast:
                    if (isinstance(module_node, tuple) and len(module_node) > 1
                            and isinstance(module_node[1], str)
                            and (module_node[1] == symbol
                                 or module_node[1] in deps)):  # noqa
                        name = module_node[1]

                        if name == symbol:
                            found = True

                        if module_node in extra_nodes:
                            continue

                        # Replace an earlier declaration of the same name.
                        existing_index = next(
                            (i for i, node in enumerate(extra_nodes)
                             if id(node) in imported_ids
                             if isinstance(node, tuple) and len(node) > 1
                             and node[1] == name), None)
                        if existing_index is None:
                            extra_nodes.append(module_node)
                            imported_ids.add(id(module_node))
                        else:
                            extra_nodes[existing_index] = module_node
                            imported_ids.add(id(module_node))

                        if name in module_symbols:
                            symbol_table[name] = module_symbols[name]

                if not found:
                    raise ImportError(
                        f"cannot import '{symbol}' from '{module_name}'")
        else:
            extra_nodes.append(node)
    return extra_nodes
