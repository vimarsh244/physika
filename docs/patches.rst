Replaying reviewed patches
==========================

The current compiler includes PHY-01 through PHY-15. The historical
``upstream+all`` profile stops at PHY-09. Use
``physika-patch`` to compare a trusted, self-contained program across
historical revisions without changing your checkout. This requires Git
and a clone containing the historical commits. Install this branch and run
these commands from the clone root. A wheel installation can use
``--repo /path/to/clone``.

.. code-block:: bash

   uv run physika-patch verify upstream+all
   echo '2*3**2' > example.phyk
   uv run physika-patch run upstream example.phyk --f64 >> runs.jsonl
   uv run physika-patch run upstream+all example.phyk --f64 >> runs.jsonl

The control prints 36 and the corrected expression prints 18.
Use a full clone if Git reports a missing object. No network fetch happens
during replay. A missing commit, unknown profile or digest mismatch stops
the operation.

Profiles and change history
---------------------------

The 2026-12-19 comparison uses the following immutable bases.

* ``pin`` exports ``408dba31e01763dbb4b89c2c9f92ae9f5ea768c4``.
* ``upstream`` exports ``688d30ca8657aba86f0ffc56b08cf9d1a9de098d``.
* ``pin+lexer`` and ``upstream+lexer`` apply the respective PHY-08/09
  fixes for qualified names and identifiers beginning with type keywords.
* ``upstream+all`` adds precision handling (PHY-01), operator precedence
  and indexing (PHY-02 to PHY-04), math builtins (PHY-05/06), and
  package discovery and standard library data (PHY-07).

Each invocation exports the chosen revision to a new temporary directory.
The loader checks SHA-256 digests of the bundled files in
``physika/patch_data`` before applying them in order. Verification also
applies the test reference updates for the complete series, reverses every
diff, and checks the original file names and contents. Program runs omit
the reference diff. The temporary directory is discarded on exit.

Verification checklist
----------------------

#. Keep the complete JSON lines, including failed runs. Match program hash,
   precision and base commit before comparing output. Each record includes
   a UTC timestamp, elapsed seconds and patch hashes.
#. Check exit status, diagnostics, output count, units and numerical
   tolerances separately. A successful process exit alone cannot establish
   a correct numerical answer. Pick expectations before viewing results.
#. For a proposed change, add a minimal failing example plus unaffected
   controls. Review the diff and expected outputs independently before
   updating the approved hashes. No program or model can select an
   arbitrary patch through this command.

Only run trusted programs. The child uses Python isolated mode with a
60-second timeout, but this does not restrict filesystem or network access.
Only the input file is copied, so sibling imports are unavailable.

Current compiler behaviour
--------------------------

Run the following with the current ``physika`` CLI. The three outputs are
1.5, 2.0 and 5.0.

.. code-block:: text

   s = [1.0, 2.0]
   c = torch.cumsum(s, 0) / 2.0
   c[1]
   A = [[1.0, 2.0], [3.0, 4.0]]
   A[0][1]
   abs(3.0+4j)

The checker keeps the rank of an unknown foreign result unresolved when
scaling by a scalar. Real and imaginary projections preserve tensor shape
and return real components. Nested calls respect a loop binding of ``i``.
Chained scalar subscripts select one element, and complex scalar arguments
keep both components in math builtins. Natural loop indices can be compared
with real thresholds, including in the fallback type checker.

Tensor selection in the current compiler
----------------------------------------

Boolean masks select matching rows. Integer vectors preserve order and
repeated indices. A one-element vector retains its axis, whereas a scalar
selects a single position. This example prints the second row twice.

.. code-block:: text

   a = [[1.0, 2.0], [3.0, 4.0]]
   rows = a[torch.lt(a[:, 0], 4.0)]
   idx = [1, 1].long()
   rows[idx]

Use an integer dtype for vector indices. PyTorch checks data-dependent
shapes at execution time. The compiler also preserves literal sequences
in ``torch.cat`` and promotes scalar arguments to ``torch.log``.
