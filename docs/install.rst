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
    Also list the functions, methods and statements that the CIC checker did
    not verify because they use constructs it does not support yet. Without
    the flag, Physika prints only how many there are. The Hindley-Milner type
    checker examines them instead. It accepts values whose type it cannot
    infer, so an error in such a definition may only show up at run time.
