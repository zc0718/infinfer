Building without Conan
======================

.. admonition:: Scope of this page

   **Answers:** how to build the library with a plain C/C++ compiler and no package manager, and
   what that path does not provide.
   **Not here:** adding dependencies or choosing a cross toolchain (see :doc:`toolchain-scope`).

The README's entry point is `conan create`, and for most users that is the right
one: it resolves the toolchain, builds, runs the test suite and leaves a package
behind. But it is not the only entry, and until this page existed the
documentation implied it was. Everything in the library — the kernel layer, the
C++ runtime, the backend adapters — compiles with a compiler and one `-I` flag.

The recipe
----------

From a fresh clone, with no package manager involved:

.. literalinclude:: ../../scripts/build_without_conan.sh
   :language: sh
   :caption: `build_without_conan.sh`

A **C** consumer of this library links with `-lstdc++`, because the runtime
layer is C++ and the C API is a façade over it. That is not an accident of the
build; it is what "one library, two dialects" costs, and hiding it would only
move the surprise later.

Nothing is skipped. The template once shipped two demonstration units that could
not build this way (one needed Eigen, one ETL); they were removed, so the rule is
now the strong one: **every** translation unit in the library builds with a
compiler and `-Iinclude`, and the gate fails if one stops doing so. The empty
exemption set in the gate is kept as the place a future exemption has to declare
itself.

What is measured, and what is not
----------------------------------

Measured by the gate on every run: **all** translation units in the library
compile with the commands above (2026-12-08: 103 objects, no exceptions), the
archive is about 180 KB, and a consumer compiled with `cc` links against it and
runs — it initialises the registry and resolves `relu`, which means the
registration chain and the tier table are live, not merely linked.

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
- the bare-metal targets, which are covered in their own section below.

The bare-metal side
-------------------

"Without Conan" on a microcontroller means something narrower than on a host, and
the difference is worth stating precisely rather than implying it.

Measured on 2026-12-01: the same headers compile for a Cortex-M0 with nothing but
`-Iinclude` and a cross compiler —

.. code-block:: sh

   arm-none-eabi-gcc -mcpu=cortex-m0 -mthumb -std=c11 -O2 -Iinclude -c main.c -o main.o

— and the result is an 844-byte object. The acceptance chains go further than
that object: they compile the kernel tier and a driver into complete images and
link them against a board linker script, with the compiler invoked directly.

The part that has to be said out loud: on those targets the **build** does not use
Conan, but the **compiler binary** is still resolved from a Conan package, by
version probe, because a cross toolchain has to come from somewhere and pinning
it is what makes the evidence comparable across boards. So the honest statement
is "no Conan in the bare-metal build", not "no Conan anywhere on the machine". A
cross compiler installed by any other means works identically — the flags are the
ones above.

Why this matters beyond convenience
-----------------------------------

A library that can only be built through one package manager has a dependency on
that package manager, and "no vendor lock-in" that stops short of the build
system is a narrower promise than it sounds. The useful test is not whether Conan
is available but whether the source is self-sufficient: one compiler, one include
path, one archive. It is, and the example above is the whole of the recipe.
