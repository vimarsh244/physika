import re
from pathlib import Path
from typing import Any, Iterator, NamedTuple, Optional

import physika
import physika.runtime
from physika.lexer import lexer
from physika.parser import parser, symbol_table
from physika.utils.ast_utils import ASTNode
from physika.utils.name_utils import (Resolver, bound_names, declared_names,
                                      names_used_by_definition,
                                      names_used_by_statement,
                                      rename_definition, rename_statement)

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
    Recursively collects dependent functions and classes.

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
    for name in names_used_by_definition(module_symbols[func_name]):
        collect_func_dependencies(name, module_symbols, visited)

    return visited


class _Item(NamedTuple):
    """A function, a class or a declaration at the top level of a module."""
    pos: int  # index of the statement in the module
    names: list[str]
    node: Any  # statement, or symbol table entry of a function or class
    tag: str = ""  # "func_def" or "class_def"
    # For an imported constant that the module assigns again: the definition
    # it starts from. ``node`` is then ``name = name``.
    source: Optional["_Definition"] = None


class _Definition(NamedTuple):
    """A name and the module that defines it."""
    module: "_Module"
    name: str


class _Module:
    """The parsed definitions of one ``.phyk`` file."""

    def __init__(self, path: Path, nodes: list, symbols: dict) -> None:
        self.path = path
        self.nodes = nodes
        self.callables: dict[str, _Item] = {}  # functions and classes
        self.declarations: list[_Item] = []
        # imported name -> [(module name as written, module)]
        self.imports: dict[str, list[tuple[str, "_Module"]]] = {}
        self.order = 0  # a module comes after the modules it imports

        for pos, node in enumerate(nodes):
            if not isinstance(node, tuple):
                continue
            if node[0] in ("func_def", "class_def"):
                tag, name = node
                self.callables.setdefault(
                    name, _Item(pos, [name], symbols[name], tag))
            elif declared_names(node):
                self.declarations.append(_Item(pos, declared_names(node),
                                               node))

    def items(self, name: str) -> list[_Item]:
        """What defines ``name``: a function, a class or declarations."""
        if name in self.callables:
            return [self.callables[name]]
        return [d for d in self.declarations if name in d.names]


def _strings(node: Any) -> set[str]:
    """All strings in an AST: a superset of the names it mentions."""
    if isinstance(node, str):
        return {node}
    if isinstance(node, dict):
        node = list(node.values())
    if isinstance(node, (list, tuple)):
        return set().union(*map(_strings, node))
    return set()


class _Importer:
    """
    Collect the definitions a program imports, directly or not.

    Each file is parsed once, so a definition is identified by its module and
    its name. The generated code has a single namespace: definitions that
    would clash in it are renamed to ``<module>__<name>``.
    """

    def __init__(self, nodes: list, path: Path) -> None:
        self.modules: dict[Path, _Module] = {}
        self._loaded = 0
        self.main = _Module(path, nodes, symbol_table)
        self._load_imports(self.main)
        for module in [self.main, *self.modules.values()]:
            self._check_imports(module)
        self._used: dict[int, set[str]] = {}
        self._emitted: set[int] = set()
        self._pending: list[tuple[_Module, _Item]] = []
        self.names = self._choose_names()

    # Loading

    def _parse(self, path: Path) -> _Module:
        source = path.read_text(encoding="utf-8")
        saved_symbols = symbol_table.copy()
        saved_lineno = lexer.lexer.lineno
        symbol_table.clear()
        lexer.lexer.lineno = 1
        try:
            return _Module(path, parser.parse(source, lexer=lexer),
                           symbol_table)
        finally:
            symbol_table.clear()
            symbol_table.update(saved_symbols)
            lexer.lexer.lineno = saved_lineno

    def _load(self, path: Path) -> _Module:
        if path in self.modules:
            return self.modules[path]
        module = self._parse(path)
        if path == self.main.path and module.nodes == self.main.nodes:
            # a module imports the program back
            return self.main
        self.modules[path] = module
        self._load_imports(module)
        self._loaded += 1
        module.order = self._loaded
        return module

    def _load_imports(self, module: _Module) -> None:
        for node in module.nodes:
            if isinstance(node, tuple) and node[0] == "import":
                path = find_module(node[1], module.path).resolve()
                target = self._load(path)
                for name in node[2]:
                    module.imports.setdefault(name, []).append(
                        (node[1], target))

    def _lookup(self, module_name: str, module: _Module,
                name: str) -> _Definition:
        """The definition that importing ``name`` from ``module`` gives."""
        seen: list[_Module] = []
        origin = module
        while not module.items(name):
            if module in seen:
                chain = " -> ".join(m.path.stem for m in [*seen, module])
                raise ImportError(f"circular import of '{name}': {chain}")
            if name not in module.imports:
                raise ImportError(f"cannot import '{name}' from "
                                  f"'{module_name}' ({origin.path})")
            seen.append(module)
            module = module.imports[name][0][1]
        return _Definition(module, name)

    def _check_imports(self, module: _Module) -> None:
        """Reject imported names that have a second definition."""
        assigned = bound_names(module.nodes)
        for name, imports in module.imports.items():
            module_name, target = imports[0]
            source = self._lookup(module_name, target, name)
            for other_name, other in imports[1:]:
                other_source = self._lookup(other_name, other, name)
                if other_source != source:
                    raise ImportError(
                        f"'{name}' is imported from both '{module_name}' "
                        f"({source.module.path}) and '{other_name}' "
                        f"({other_source.module.path}) in {module.path}")
            if name not in module.callables and name not in assigned:
                continue
            if name in module.callables or name in source.module.callables:
                raise ImportError(
                    f"'{name}' is imported from '{module_name}' "
                    f"({source.module.path}) and also defined in "
                    f"{module.path}")
            # The module has its own variable, starting from the constant.
            pos = next(  # of the import
                i for i, n in enumerate(module.nodes)
                if isinstance(n, tuple) and n[0] == "import" and name in n[2])
            module.declarations.append(
                _Item(pos, [name], ("assign", name, ("var", name), 0),
                      source=source))
        module.declarations.sort(key=lambda d: d.pos)

    # Dependencies

    def _resolve(self, module: _Module, name: str) -> Optional[_Definition]:
        """What ``name`` means at the top level of ``module``."""
        if module.items(name):
            return _Definition(module, name)
        if name in module.imports:
            return self._lookup(*module.imports[name][0], name)
        return None

    def _uses(self, item: _Item) -> set[str]:
        """Names a function, a class or a declaration refers to."""
        if id(item.node) not in self._used:
            self._used[id(item.node)] = (names_used_by_definition(
                item.node) if item.tag else names_used_by_statement(item.node))
        return self._used[id(item.node)]

    def _dependencies(self, module: _Module,
                      item: _Item) -> Iterator[_Definition]:
        """Definitions that a function, class or declaration refers to."""
        if item.source:
            yield item.source
            return
        for name in sorted(self._uses(item)):
            definition = self._resolve(module, name)
            if definition is not None:
                yield definition

    def _closure(self, roots: list[_Definition]) -> list[_Definition]:
        """``roots`` and all they need, except what the program defines."""
        found: dict[_Definition, None] = {}
        stack = roots[::-1]
        while stack:
            definition = stack.pop()
            if definition in found or definition.module is self.main:
                continue
            found[definition] = None
            module, name = definition
            for item in module.items(name):
                stack.extend(_Definition(module, n) for n in item.names)
                stack.extend(self._dependencies(module, item))
        return list(found)

    # Names in the generated code

    def _choose_names(self) -> dict[_Definition, str]:
        roots = [
            self._lookup(*imports[0], name)
            for name, imports in self.main.imports.items()
        ]
        included = self._closure(roots)
        # names each module's included code mentions
        mentions = {
            self.main:
            _strings([
                self.main.nodes,
                [item.node for item in self.main.callables.values()]
            ])
        }
        for module, name in included:
            mentions.setdefault(module, set()).update(
                _strings([item.node for item in module.items(name)]))
        everything = set().union(*mentions.values())

        def interferes(definition: _Definition) -> bool:
            """Whether other code uses the same name for something else."""
            module, name = definition
            others = any(
                name in mentioned and self._resolve(other, name) != definition
                for other, mentioned in mentions.items())
            # A clash of functions is found below. Here, one could only
            # replace a runtime function that other code calls.
            if name in module.callables:
                return others and hasattr(physika.runtime, name)
            return others

        # The program refers to what it imports by its plain name, unless it
        # has its own variable of that name.
        explicit = [
            d for d in included if self._resolve(self.main, d.name) == d
        ]
        names = {definition: definition.name for definition in explicit}
        taken = {
            *names.values(), *self.main.callables,
            *bound_names(self.main.nodes)
        }
        for definition in included:
            if definition in names:
                continue
            name = definition.name
            if name in taken or interferes(definition):
                stem = re.sub(r"\W", "_", definition.module.path.stem)
                name = base = f"{stem}__{name}"
                count = 1
                while name in taken or name in everything:
                    count += 1
                    name = f"{base}_{count}"
            taken.add(name)
            names[definition] = name
        return names

    def _renaming(self, module: _Module, item: _Item) -> Resolver:
        used = self._uses(item)

        def resolve(name: str, is_size: bool) -> str:
            if is_size and name not in used:
                return name  # free dimension variable
            definition = self._resolve(module, name)
            if definition is None:
                return name
            return self.names.get(definition, name)

        return resolve

    # Output

    def nodes(self) -> list:
        """The program with each import replaced by what it needs."""
        program: list[ASTNode] = []
        for pos, node in enumerate(self.main.nodes):
            if not (isinstance(node, tuple) and node[0] == "import"):
                program.append(node)
                continue
            for name in node[2]:
                source = self._lookup(*self.main.imports[name][0], name)
                self._emit(source, pos, program)
            for item in self.main.declarations:
                if item.pos == pos:  # assigned again below
                    program.append(self._rename(self.main, item))
        return program

    def _emit(self, root: _Definition, import_pos: int, program: list) -> None:
        """Append ``root`` and all it needs that is not in the program yet."""
        items = {
            id(item.node): (module, item)
            for module, name in self._closure([root])
            for item in self._last_items(module, name)
        }
        for module, item in sorted(items.values(),
                                   key=lambda i: (i[0].order, i[1].pos)):
            if not item.tag:
                self._emit_declaration(module, item, import_pos, program)
            elif id(item.node) not in self._emitted:
                self._emitted.add(id(item.node))
                name = self.names[_Definition(module, item.names[0])]
                symbol_table[name] = rename_definition(
                    item.node, self._renaming(module, item))
                program.append((item.tag, name))

    def _emit_declaration(self, module: _Module, item: _Item, import_pos: int,
                          program: list) -> None:
        """Append a declaration, after the ones its value is computed from."""
        if id(item.node) in self._emitted:
            return
        if (module, item) in self._pending:
            self._raise_circular(module, item)
        self._pending.append((module, item))
        for source, name in self._values_needed(module, item):
            if source is self.main:
                first = source.items(name)[0]
                if first.pos >= import_pos:
                    self._raise_circular(source, first)
                continue
            before = item.pos if source is module else None
            for needed in self._last_items(source, name, before):
                self._emit_declaration(source, needed, import_pos, program)
        self._pending.pop()
        self._emitted.add(id(item.node))
        program.append(self._rename(module, item))

    def _last_items(self,
                    module: _Module,
                    name: str,
                    before: Optional[int] = None) -> list[_Item]:
        """
        The items that give ``name`` its value at the end of the module, or
        before a statement: the last one and, while they use the previous
        value (``x = x + 1``), the ones above it.
        """
        items = [
            i for i in module.items(name) if before is None or i.pos < before
        ]
        start = len(items) - 1
        while start > 0 and _Definition(module, name) in self._values_needed(
                module, items[start]):
            start -= 1
        return items[max(start, 0):]

    def _values_needed(self, module: _Module,
                       item: _Item) -> Iterator[_Definition]:
        """Declared values read by ``item``, or by the functions it calls."""
        seen: set[_Definition] = set()
        stack = list(self._dependencies(module, item))
        while stack:
            definition = stack.pop()
            if definition in seen:
                continue
            seen.add(definition)
            source, name = definition
            if name in source.callables:
                stack.extend(self._dependencies(source,
                                                source.callables[name]))
            else:
                yield definition

    def _raise_circular(self, module: _Module, item: _Item) -> None:
        cycle = [*self._pending, (module, item)]
        if (module, item) in self._pending:
            cycle = cycle[cycle.index((module, item)):]
        chain = " -> ".join(f"'{i.names[0]}' ({m.path.name})"
                            for m, i in cycle)
        raise ImportError("circular import: a value is needed before it is "
                          f"defined: {chain}")

    def _rename(self, module: _Module, item: _Item) -> ASTNode:
        if item.source:
            tag, name, _, line = item.node
            return (tag, self.names.get(_Definition(module, name), name),
                    ("var", self.names[item.source]), line)
        return rename_statement(item.node, self._renaming(module, item))


def resolve_imports(local_program_ast: list, source_file_path: Path) -> list:
    """
    Resolve imported Physika symbols from external ``.phyk`` modules.

    Imported functions and classes come with the functions, classes and
    top-level declarations that they use, from their own module and from the
    modules it imports. No other statement of a module is run. A definition
    that would clash with another one is renamed to ``<module>__<name>``.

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

    Raises
    ------
    ImportError
        If a module or a name is missing, an imported name has two different
        definitions, or modules need each other's values in a cycle.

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
    if not any(
            isinstance(node, tuple) and node[0] == "import"
            for node in local_program_ast):
        return list(local_program_ast)
    return _Importer(local_program_ast,
                     Path(source_file_path).resolve()).nodes()
