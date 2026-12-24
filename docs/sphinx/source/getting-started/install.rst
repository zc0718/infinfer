Install and build
=================

.. admonition:: Scope of this page

   **Answers:** how to get the headers and library for a host or target, and the
   minimal build checks to run before integrating it.
   **Not here:** porting a new board (see :doc:`../guides/build-port-board`) or model
   conversion (see :doc:`../guides/model-to-infr-runtime`).

Requirements
------------

- A C11 compiler (or C++17 for C++ application code); CMake or a small static-archive
  build is enough.
- A cross-toolchain if the target is a Cortex-M or Cortex-A board.
- Optional: Conan 2.0+, Python 3.10+ and CMake if you prefer package-managed builds.
- Documentation tooling is only needed by documentation maintainers: Doxygen,
  Graphviz and Sphinx with the theme declared in the documentation configuration.

Package-managed build
---------------------

The package recipe builds the library, runs the package tests and produces an
installable CMake/Conan package. A minimal recipe flow is:

.. code-block:: sh

   conan create . -s build_type=Release --build=missing

On a host build with ``enable_python_bindings`` enabled, the package also installs
``lib/infinfer_python*`` and ``lib/infinfer_import/``. Add the package's ``lib/``
directory to ``PYTHONPATH`` to use ``import infinfer_python`` (including
``onnx_check`` / ``onnx_to_infr`` / ``tflite_check`` / ``tflite_to_infr`` /
``infr_to_onnx``) or ``python3 -m infinfer_import --help``. Python conversion is a
host-side operation; cross builds skip the Python bindings.

For cross builds, pass the target profile and toolchain file from your board project.
Keep the generated toolchain file in the firmware project so the build is
reproducible.

Without Conan
-------------

The SDK is self-contained: copy the public include directory and the compiled archive
for the target ABI into your project, add the include path and link the archive.
No package manager, operating system or dynamic loader is required on the target.
The detailed flags, linker script advice and acceptance checklist are in
:doc:`../guides/build-port-board`.

Smoke check
-----------

After a build, compile and run a minimal program against the public header:

.. code-block:: c

   #include <infinfer/infinfer.h>

   int main(void)
   {
       return infr_kernel_init() == INFR_OK ? 0 : 1;
   }

Then run the artifact path from :doc:`first-run` on the host before flashing a board.
A host pass with a known artifact is the cheapest way to separate a build problem
from a board problem.

Targets
-------

The library builds for desktop hosts (x86-64/ARM64), Cortex-A Linux targets and
Cortex-M bare-metal targets. The compilers admitted by a port and the board acceptance
record are described in :doc:`../guides/build-port-board`.

License
-------

Apache-2.0. See the ``LICENSE`` file distributed with the package.
