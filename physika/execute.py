import argparse
from pathlib import Path
from typing import List, Optional

import torch

import physika.runtime
from physika.lexer import lexer
from physika.parser import parser, symbol_table
from physika.codegen import from_ast_to_torch
from physika.type_checker import TypeChecker
from physika.utils.print_utils import print_type_check_results
from physika.utils.ast_utils import build_unified_ast
from physika.utils.import_manager import resolve_imports
from physika.utils.user_functions import with_source_names

from physika.core.elab.elab import Elab
from physika.core.inductive import mk_builtin_env
from physika.units import dim_analysis
from physika.solver.solver import solve_equations, solve_bindings


def main(argv: Optional[List[str]] = None) -> None:
    """
    Type check, compile and run a ``.phyk`` program.

    Parameters
    ----------
    argv : list of str, optional
        Command arguments without the executable name. Defaults to
        ``sys.argv[1:]``.
    """
    # Without allow_abbrev=False, "--print" would be read as a known flag.
    cli = argparse.ArgumentParser(
        prog="physika",
        description="Type check, compile and run a Physika program.",
        allow_abbrev=False)
    cli.add_argument("file", type=Path, help="program to run (.phyk)")
    cli.add_argument("--print-ast",
                     action="store_true",
                     help="also print the parsed syntax tree")
    cli.add_argument("--print-code",
                     action="store_true",
                     help="also print the generated PyTorch code")
    cli.add_argument("--no-run",
                     action="store_true",
                     help="type check and generate code, but do not run it")
    cli.add_argument("--verbose",
                     action="store_true",
                     help="also list what the CIC checker did not verify")
    args = cli.parse_args(argv)

    source_file_path = args.file.resolve()
    try:
        source = args.file.read_text(encoding="utf-8")
    except OSError as error:
        cli.error(f"cannot read {args.file}: {error.strerror}")
    except UnicodeDecodeError as error:
        cli.error(f"cannot read {args.file}: not UTF-8 text ({error})")

    # Parse tokens to AST
    local_program_ast = parser.parse(source, lexer=lexer)
    local_program_ast = resolve_imports(local_program_ast, source_file_path)

    physika_nodes = [s for s in local_program_ast]

    # Build CIC env with user defined functions
    cic_elab = Elab(mk_builtin_env())

    unified_ast: dict = {}
    func_sigs: dict = {}  # name keys, (param units, return units) values
    solved_bindings: dict = {}  # Solve-derived closed forms, name -> AST
    if physika_nodes:
        unified_ast = build_unified_ast(physika_nodes,
                                        symbol_table,
                                        print_ast=args.print_ast)

        # 1. CIC elaboration and kernel check
        cic_result = cic_elab.elaborate(unified_ast)
        cic_errors = list(cic_result.get("errors", []))

        resolved_functions = set(cic_result.get("resolved_bodies") or {})
        resolved_methods = set(cic_result.get("resolved_methods") or {})

        # Dimensional analysis check
        unit_errors = dim_analysis(unified_ast, cic_elab.state.env, func_sigs)

        if unit_errors:
            print(f"{len(unit_errors)} dimensional analysis error(s) found.")
            for e in with_source_names(unit_errors, unified_ast):
                print(f"  ✗ {e}")

        # Kernel-verified equation solving
        solve_report = solve_equations(unified_ast, cic_elab.state.env)
        if solve_report:
            print("\nEquation solver:")
            for line in with_source_names(solve_report, unified_ast):
                print(f"  {line}")

        # solve closed forms as runtime bindings
        solved_bindings = solve_bindings(unified_ast, cic_elab.state.env)

        if cic_errors:
            print(f"(CIC: {len(cic_errors)} construct(s) not fully verified "
                  "yet; switching to HM type checking and standard codegen "
                  "for those)")
            for e in with_source_names(cic_errors, unified_ast):
                print(f"    - {e}")

        deferred = cic_result.get("deferred", [])
        if deferred:
            hint = "" if args.verbose else "; --verbose lists them"
            print(f"(CIC: {len(deferred)} definition(s) or statement(s) not "
                  "verified, left to the fallback type checker"
                  f"{hint})")
        if args.verbose:
            for note in deferred:
                print(f"    - {note}")

        # 2. Fall back to the Hindley-Milner for terms that failed elaboration.
        type_status = TypeChecker(
            unified_ast,
            skip_functions=resolved_functions,
            skip_methods=resolved_methods,
        ).run()
        print_type_check_results(type_status)

    if not physika_nodes:
        return

    generated_code = from_ast_to_torch(
        unified_ast,
        print_code=args.print_code,
        resolved_bodies=cic_result.get("resolved_bodies"),
        resolved_methods=cic_result.get("resolved_methods"),
        resolved_program=cic_result.get("resolved_program"),
        resolved_program_fvar_names=cic_result.get(
            "resolved_program_fvar_names"),
        cic_env=cic_elab.state.env,
        func_sigs=func_sigs,
        solve_bindings=solved_bindings,
    )
    if args.no_run:
        return
    # A copy, so that a function of the program, such as its own `max`, does
    # not replace what the functions of the runtime call.
    with torch.device(physika.runtime.DEVICE):
        exec(generated_code, dict(vars(physika.runtime)))


if __name__ == "__main__":
    main()
