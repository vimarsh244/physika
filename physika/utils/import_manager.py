import re
from pathlib import Path
from typing import Any, Iterable, Iterator, NamedTuple, Optional

import physika
import physika.runtime
from physika.lexer import lexer
from physika.parser import parser, symbol_table
from physika.utils.ast_utils import ASTNode
from physika.utils.lexer_utils import resolve_superscript_names
from physika.utils.name_utils import (DECLARATIONS, Resolver, bound_names,
                                      changed_names, declared_names,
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


class _Definition(NamedTuple):
    """A name and the module that defines it."""
    module: "_Module"
    name: str


def _resolve_powers(nodes: list, symbols: dict) -> list:
    """
    Read ``r²`` as a power of ``r`` where ``r`` is defined and ``r²`` is not.

    ``build_unified_ast`` does this for the whole program, too late to see
    that a definition using ``r²`` needs the ``r`` of its module.
    """
    imported = [("decl", name) for node in nodes
                if isinstance(node, tuple) and node[0] == "import"
                for name in node[2]]
    kinds: dict[str, dict] = {"function": {}, "class": {}}
    for name, entry in symbols.items():
        if entry["type"] in kinds:
            kinds[entry["type"]][name] = entry["value"]
    program = imported + [node for node in nodes if node is not None]
    resolve_superscript_names({
        "program": program,
        "functions": kinds["function"],
        "classes": kinds["class"],
    })
    return program[len(imported):]


class _Module:
    """The parsed definitions of one ``.phyk`` file."""

    def __init__(self, path: Path, nodes: list, symbols: dict) -> None:
        nodes = _resolve_powers(nodes, symbols)
        self.path = path
        self.nodes = nodes
        self.assigned = bound_names(nodes)  # at the top level
        self.callables: dict[str, _Item] = {}  # functions and classes
        self.declarations: list[_Item] = []
        # imported name -> names of the modules it is imported from
        self.imports: dict[str, list[str]] = {}
        # name -> positions of the statements, not declarations, changing it
        self.changes: dict[str, list[int]] = {}
        self.order = 0  # modules are loaded after the ones that need them

        for pos, node in enumerate(nodes):
            if not isinstance(node, tuple):
                continue
            if node[0] in ("func_def", "class_def"):
                tag, name = node
                self.callables.setdefault(
                    name, _Item(pos, [name], symbols[name], tag))
            elif node[0] == "import":
                for name in node[2]:
                    self.imports.setdefault(name, []).append(node[1])
            elif declared_names(node):
                self.declarations.append(_Item(pos, declared_names(node),
                                               node))
            else:
                for name in changed_names(node):
                    self.changes.setdefault(name, []).append(pos)

    def sets(self, name: str, before: Optional[int] = None) -> bool:
        """Whether a statement (before a position) gives ``name`` a value."""
        positions = [d.pos for d in self.declarations if name in d.names]
        positions += self.changes.get(name, [])
        return any(before is None or pos < before for pos in positions)

    def items(self, name: str) -> list[_Item]:
        """What defines ``name``: a function, a class or declarations."""
        if name in self.callables:
            return [self.callables[name]]
        return [d for d in self.declarations if name in d.names]

    def name_of(self, name: str) -> str:
        """The name of the definition, as written where it is defined."""
        if name in self.callables:
            return self.callables[name].names[0]
        for item in self.declarations:
            for declared in item.names:
                if declared == name:
                    return declared
        return name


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
        self.main = _Module(path, nodes, symbol_table)
        # what each name imported by a module refers to, once needed
        self._imported: dict[tuple[_Module, str], _Definition] = {}
        self._used: dict[int, set[str]] = {}
        self._emitted: set[int] = set()
        self._pending: list[tuple[_Module, _Item]] = []
        self._importing: list[tuple[_Module, str]] = []
        # Functions that the program imports and replaces by a variable. The
        # program gets a copy, so that other functions can still call them.
        self._copied: set[_Definition] = set()
        self.names = self._choose_names()

    # Loading

    def _parse(self, path: Path) -> _Module:
        source = path.read_text(encoding="utf-8")
        saved_symbols = symbol_table.copy()
        saved_lineno = lexer.lexer.lineno
        importer, lexer.module = lexer.module, path.stem
        symbol_table.clear()
        lexer.lexer.lineno = 1
        try:
            return _Module(path, parser.parse(source, lexer=lexer),
                           symbol_table)
        finally:
            symbol_table.clear()
            symbol_table.update(saved_symbols)
            lexer.lexer.lineno = saved_lineno
            lexer.module = importer

    def _load(self, path: Path) -> _Module:
        if path in self.modules:
            return self.modules[path]
        module = self._parse(path)
        if path == self.main.path and module.nodes == self.main.nodes:
            # a module imports the program back
            return self.main
        module.order = -len(self.modules)
        self.modules[path] = module
        return module

    # Dependencies

    def _lookup(self, module_name: str, importer: _Module,
                name: str) -> _Definition:
        """The definition behind ``from module_name import name``."""
        path = find_module(module_name, importer.path).resolve()
        module = self._load(path)
        if name in module.imports:
            source = self._import(module, name)
            if name not in source.module.callables or not module.sets(name):
                return source
        elif name not in module.callables and not module.sets(name):
            raise ImportError(f"cannot import '{name}' from "
                              f"'{module_name}' ({module.path})")
        return _Definition(module, module.name_of(name))

    def _import(self, module: _Module, name: str) -> _Definition:
        """
        What the imported ``name`` refers to in ``module``.

        Modules are loaded and checked here, when a name is needed: errors in
        what the program does not use must not stop it.
        """
        key = (module, name)
        if key in self._imported:
            return self._imported[key]
        if key in self._importing:
            chain = " -> ".join(
                m.path.stem for m, _ in
                [*self._importing[self._importing.index(key):], key])
            raise ImportError(f"circular import of '{name}': {chain}")
        self._importing.append(key)
        module_name, *others = module.imports[name]
        source = self._lookup(module_name, module, name)
        for other_name in others:
            other = self._lookup(other_name, module, name)
            if other != source:
                raise ImportError(
                    f"'{name}' is imported from both '{module_name}' "
                    f"({source.module.path}) and '{other_name}' "
                    f"({other.module.path}) in {module.path}")
        self._importing.pop()
        if name in module.callables:
            raise ImportError(f"'{name}' is imported from '{module_name}' "
                              f"({source.module.path}) and also defined in "
                              f"{module.path}")
        if (module is not self.main and name not in source.module.callables
                and module.sets(name)):
            # The value would depend on which module is imported first.
            raise ImportError(
                f"'{name}' is imported from '{module_name}' "
                f"({source.module.path}) and changed in {module.path}; only "
                "the program itself can change an imported variable")
        self._imported[key] = source
        return source

    def _resolve(self,
                 module: _Module,
                 name: str,
                 before: Optional[int] = None) -> Optional[_Definition]:
        """
        What ``name`` means at the top level of ``module``, at its end or
        before a statement.
        """
        if name in module.imports:
            source = self._import(module, name)
            # A variable can replace an imported function. The program's own
            # statements are not renamed, so it does not matter there.
            if (module is self.main or name not in source.module.callables
                    or not module.sets(name, before)):
                return source
        if name in module.callables or module.sets(name):
            return _Definition(module, module.name_of(name))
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
        before = None if item.tag else item.pos
        for name in sorted(self._uses(item)):
            definition = self._resolve(module, name, before)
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
        roots = [self._import(self.main, n) for n in self.main.imports]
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

        def meaning(module: _Module, name: str) -> Optional[_Definition]:
            # An import that nothing needed so far is not looked up.
            if (module, name) not in self._imported and name in module.imports:
                return None
            return self._resolve(module, name)

        def interferes(definition: _Definition) -> bool:
            """Whether other code uses the same name for something else."""
            module, name = definition
            others = any(
                name in mentioned and meaning(other, name) != definition
                for other, mentioned in mentions.items())
            # A clash of functions is found below. Here, one could only
            # replace a runtime function that other code calls.
            if name in module.callables:
                return others and hasattr(physika.runtime, name)
            return others

        # The program refers to what it imports by its plain name.
        names = {definition: definition.name for definition in roots}
        taken = {*names.values(), *self.main.callables, *self.main.assigned}
        for definition in included:
            name = definition.name
            if definition in names:
                if (name not in definition.module.callables
                        or name not in self.main.assigned
                        or not self._is_used(definition, included)):
                    continue
                self._copied.add(definition)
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

    def _is_used(self, definition: _Definition,
                 included: list[_Definition]) -> bool:
        """Whether another definition, or itself, refers to ``definition``."""
        return any(definition in self._dependencies(module, item)
                   for module, name in included for item in module.items(name))

    def _renaming(self, module: _Module, item: _Item) -> Resolver:
        used = self._uses(item)
        before = None if item.tag else item.pos

        def resolve(name: str, is_size: bool) -> str:
            if is_size and name not in used:
                return name  # free dimension variable
            definition = self._resolve(module, name, before)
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
                self._emit(self._import(self.main, name), pos, program)
        return program

    def _emit(self, root: _Definition, import_pos: int, program: list) -> None:
        """Append ``root`` and all it needs that is not in the program yet."""
        items = {
            id(module.callables[name]): (module, module.callables[name])
            for module, name in self._closure([root])
            if name in module.callables
        }
        for module, name in self._values_read([root]):
            if module is not self.main:
                items.update((id(item.node), (module, item))
                             for item in self._last_items(module, name))
        for module, item in sorted(items.values(),
                                   key=lambda i: (i[0].order, i[1].pos)):
            if not item.tag:
                self._emit_declaration(module, item, import_pos, program)
            elif id(item.node) not in self._emitted:
                self._emitted.add(id(item.node))
                definition = _Definition(module, item.names[0])
                names = [self.names[definition]]
                if definition in self._copied:
                    names.append(definition.name)
                for name in names:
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
        items = items[max(start, 0):]
        for pos in module.changes.get(name, ()):
            if (not items or pos > items[0].pos) and (before is None
                                                      or pos < before):
                raise ImportError(
                    f"the value of '{name}' ({module.path}) cannot be "
                    "imported: a loop, a condition or an assignment to one of "
                    "its elements or fields changes it, and only declarations "
                    "of an imported module run")
        return items

    def _values_needed(self, module: _Module,
                       item: _Item) -> Iterator[_Definition]:
        """Declared values read by ``item``, or by the functions it calls."""
        return self._values_read(self._dependencies(module, item))

    def _values_read(
            self, definitions: Iterable[_Definition]) -> Iterator[_Definition]:
        """The declared values among ``definitions`` and their functions."""
        seen: set[_Definition] = set()
        stack = list(definitions)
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
        node = rename_statement(item.node, self._renaming(module, item))
        # In ``f = f(3)`` the first ``f`` is this variable, and the second one
        # can be an imported function.
        final = rename_statement(
            item.node,
            lambda name, _: self.names.get(_Definition(module, name), name))
        assert isinstance(node, tuple) and isinstance(final, tuple)
        slots = DECLARATIONS[node[0]]
        return tuple(final[i] if i in slots else child
                     for i, child in enumerate(node))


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
        definitions, modules need each other's values in a cycle, or a
        needed value is changed by a statement that does not run.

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
