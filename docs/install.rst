Installation
============

Requirements
------------

- Python >= 3.9
- PyTorch
- PLY
- NumPy

Install from source
-------------------

.. code-block:: bash

   git clone https://github.com/deepforestsci/physika.git
   cd physika
   pip install -e ".[dev]"

Running a program
-----------------

.. code-block:: bash

   physika examples/example_arrays.phyk

Flags
-----

``--print-ast``
    Print the parsed Abstract Syntax Tree, then run the program.

``--print-code``
    Print the generated PyTorch source code, then run the program.

``--no-run``
    Type check and generate code, but do not run the program. Combine it with
    the flags above to only print.

``--verbose``
    Also list the functions, methods and statements whose constructs the CIC
    checker does not support yet. The Hindley-Milner type checker covers those,
    so this is not an error report.
