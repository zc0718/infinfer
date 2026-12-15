Install and build
=================

.. admonition:: Scope of this page

   **Answers:** how to build, test and install the library with the supported toolchains.
   **Not here:** the toolchain admission policy (see :doc:`guides/toolchain-scope`) or runtime
   usage (see :doc:`guides/infr-quickstart`).

Requirements
------------

- Python 3.10+, Conan 2.0+ and a C11/C++17 compiler (GCC, Clang or MSVC); CMake is supplied by
  Conan.
- Documentation: Doxygen, Graphviz and Sphinx with ``sphinx-rtd-theme``.
- Tests: GTest, supplied by the ``test_package`` recipe.

Build, test and package
-----------------------

.. code-block:: bash

   conan create . -s build_type=Release --build=missing
   bash .github/project/ci.sh
   python3 docs/build.py

``conan create`` builds the library, installs the package and runs the package tests. The project
check suite under ``.github/project/`` adds every repository gate with its own self-test, and
``docs/build.py`` produces the Doxygen and Sphinx sites.

Without Conan
-------------

A plain CMake configure over the tree builds the C and C++ libraries without the package recipe;
:doc:`guides/building-without-conan` lists what that path does not provide.

Targets
-------

The package builds for desktop hosts, Cortex-A targets under Linux, and Cortex-M bare-metal targets.
The compilers admitted for those builds are listed in :doc:`guides/toolchain-scope`; board-level
acceptance is described in :doc:`guides/on-board-acceptance`.

License
-------

Apache-2.0. See ``LICENSE`` in the repository root.
