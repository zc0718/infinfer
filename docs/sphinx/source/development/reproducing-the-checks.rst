Reproducing the checks
======================

.. admonition:: Scope of this page

   **Answers:** the commands that build the package, run the project checks and build the
   documentation locally.
   **Not here:** CI workflow internals or the meaning of individual claims (see
   :doc:`../evidence/gallery`).

Build and test the package
--------------------------

.. code-block:: bash

   conan create . -s build_type=$(python3 .github/misc/meta.py build_type) --build=missing

This builds the library, creates the package and runs the package test suite, including the Python
consumer when the extension is enabled.

Project checks
--------------

.. code-block:: bash

   bash .github/project/ci.sh

The script runs every project check, then runs each check's own ``--selftest`` so that a check that
cannot fail is caught. The repository-wide source checks can also be run directly:

.. code-block:: bash

   python3 .github/misc/gates.py all

Documentation
-------------

.. code-block:: bash

   python3 docs/build.py

The build produces the Doxygen reference in English and Chinese and the Sphinx site. English is the
Sphinx delivery language; generated pages are rebuilt from their generators rather than edited.
