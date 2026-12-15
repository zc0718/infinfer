Project configuration
=====================

.. admonition:: Scope of this page

   **Answers:** which configuration files define the project's identity, build, dependencies and
   documentation, and what each file owns.
   **Not here:** the public C API (see :doc:`c-api`) or per-target toolchain rules (see
   :doc:`../guides/build-port-board`).

Configuration files
-------------------

``metadata.json``
   Project identity (name, version, license, description, authors), build and documentation
   settings. Documentation fields such as ``doc_languages``, ``doc_versions`` and
   ``doc_doxygen_folders`` are read by ``docs/build.py``.

``conanfile.py`` and ``conandata.yml``
   Conan package recipe, dependency versions and package layout. The recipe builds the C and C++
   libraries and, when enabled, the Python extension.

``CMakeLists.txt``
   Build graph over the public headers and ``src/`` sources: the C library, the C++ library and
   their installation rules. ``docs/build.py`` invokes the documentation toolchain.

``.github/project/``
   Project-owned checks and their self-tests, invoked by ``.github/project/ci.sh``.

Where to look next
------------------

The generated :doc:`../evidence/capability` page is derived from ``src/kernel/matrix.yml``, not from
hand-written configuration. The documentation build and its language settings are described in
:doc:`../development/reproducing-the-checks`.
