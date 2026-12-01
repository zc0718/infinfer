Building without Conan
======================

The README's entry point is `conan create`, and for most users that is the right
one: it resolves the toolchain, builds, runs the test suite and leaves a package
behind. But it is not the only entry, and until this page existed the
documentation implied it was. Everything in the library — the kernel layer, the
C++ runtime, the backend adapters — compiles with a compiler and one `-I` flag.

The recipe
----------

From a fresh clone, with no package manager involved:

.. code-block:: sh

   # 1. compile every translation unit in the library
   for f in $(find src -name '*.c' -o -name '*.cpp'); do
       case "$f" in
           src/cpptest.cpp|src/etl.cpp) continue ;;   # see below
       esac
       case "$f" in
           *.c)   cc  -std=c11   -O2 -Iinclude -c "$f" -o "build/$(echo "$f" | tr / _).o" ;;
           *.cpp) c++ -std=c++17 -O2 -Iinclude -c "$f" -o "build/$(echo "$f" | tr / _).o" ;;
       esac
   done

   # 2. archive it
   ar rcs build/libinfinfer.a build/*.o

   # 3. use it
   cc -std=c11 -Iinclude main.c build/libinfinfer.a -lm -lstdc++ -o my_app

The last line is worth a note: a **C** consumer of this library links with
`-lstdc++`, because the runtime layer is C++ and the C API is a façade over it.
That is not an accident of the build; it is what "one library, two dialects"
costs, and hiding it would only move the surprise later.

Two files are skipped, and they are the only two out of eighty-seven
translation units that need this:

.. list-table::
   :widths: 26 74
   :header-rows: 1

   * - File
     - Why it cannot be in a Conan-free build
   * - ``src/cpptest.cpp``
     - includes ``<Eigen/Dense>``: the template's C++ demonstration unit
   * - ``src/etl.cpp``
     - includes ``<etl/algorithm.h>``: the template's ETL demonstration unit

Neither is part of the library. Their dependency is exactly what the package
manager was buying, which is why they are the ones that fall out.

What is measured, and what is not
----------------------------------

Measured on 2026-12-01, from a clean clone of the repository: **85 of 87
translation units compile** with the commands above, the archive is about 180 KB,
and a consumer compiled with `cc` links against it and runs — it initialises the
registry and resolves `relu`, which means the registration chain and the tier
table are live, not merely linked.

Checked on every run of the gate sweep, not just measured once: the consumer gate
builds the whole tree this way and runs a consumer against the result. It used to
do that only when the package cache was empty — which made the documented path
depend on whether somebody had run `conan create` on the machine, i.e. it was
checked precisely in the configuration where it is *not* used.

**Not covered by this path**, and each for a stated reason:

- the packaged artifact. `conan create` produces headers plus archive with the
  layout the recipe declares; the recipe's own configuration (defines, options)
  is not reproduced here. A build from source is evidence that the code compiles,
  not that the package is identical.
- the test suite. It needs a test framework, which is a dependency, which is the
  thing this page is about avoiding.
- the bare-metal targets. Those need a cross compiler — see the page on which
  toolchains may build this project — but not Conan: the acceptance chains build
  their images with the cross compiler directly.

Why this matters beyond convenience
-----------------------------------

A library that can only be built through one package manager has a dependency on
that package manager, and "no vendor lock-in" that stops short of the build
system is a narrower promise than it sounds. The useful test is not whether Conan
is available but whether the source is self-sufficient: one compiler, one include
path, one archive. It is, and the two files above are the whole of the exception.
