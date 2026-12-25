Verify, measure and bound a claim
==================================

.. admonition:: Scope of this page

   **Answers:** how to check determinism, how to read an emulated instruction count
   without turning it into chip time, how to structure a local validation record, and
   how evidence levels bound what a page may claim.
   **Not here:** a build/port recipe (see :doc:`build-port-board`) or model conversion
   (see :doc:`model-to-infr-runtime`).

Engineering claims are easy to make and hard to keep true. This guide describes the
discipline used throughout the documentation: a number has a source, a method and a
boundary; an emulator result is not a silicon measurement; and a local validation is
not a CI gate.

1. What "verified" means
-------------------------

A verification statement is a tuple, not a number:

.. list-table:: A claim needs all five fields
   :header-rows: 1
   :widths: 22 78

   * - Field
     - Question it answers
   * - Object
     - Which artifact, source revision and target?
   * - Input
     - Which exact input(s), shapes and preprocessing?
   * - Reference
     - Compared with what: scalar row, independent implementation, held-out labels?
   * - Rule
     - Bit equality, relative tolerance, index equality, or a statistical metric?
   * - Scope
     - Host, emulator model, physical part; measured or simulated?

If any field is missing, the reader will fill it with the most flattering assumption.
A useful test: could another engineer reproduce the result from the statement alone?
If not, it is an anecdote.

2. Reference first, target second
---------------------------------

The scalar tier is the correctness definition for the library. When a platform or
vendor tier disagrees with it, the first debug step is not to change the tier's
threshold; it is to compare the exact kernel cell, input corpus and tolerance rule.
The public parity evidence distinguishes:

- **bit equality** for elementwise and integer cells;
- **a relative window** for accumulating cells (for example, a small multiple of
  machine epsilon).

A comparison is not a single shape. A cell should be exercised over a corpus of
lengths, including zero/short/full lengths and saturation edges where the operator has
clamping. A tier that matches only at the benchmark shape is not verified.

For a graph-level result, the same idea holds at a coarser grain. Compare the same
``.infr`` bytes and the same input tensors; if the output differs, check slot layout,
quantization table ownership and parameter alignment before suspecting arithmetic.
Maximum absolute difference is a useful scalar summary, but report the rule and the
number of compared elements.

3. Determinism and repeatability
--------------------------------

A deterministic run means repeated executions on the same target, artifact and input
produce the same result under the stated conditions. Record:

- the **input** (hash or exact fixture) and the **artifact** (length and hash);
- the **target/ABI** and **toolchain flags** (optimizer level can change floating-point
  contraction);
- whether the graph is in ``EVAL`` or a gradient-retaining mode;
- the **kernel tier policy** (a fallback cell can change a result's path);
- the number of repeats and the comparison rule.

Do not claim determinism across unspecified floating-point settings. If your compiler
uses fused multiply-add contraction by default, record that flag; comparing two builds
with different contraction settings is not a determinism test.

A simple deterministic check is:

.. code-block:: c

   uint64_t hash = 1469598103934665603ULL;
   for (int i = 0; i < output_count; ++i) {
       uint32_t bits;
       memcpy(&bits, &output[i], sizeof bits);
       hash ^= bits;
       hash *= 1099511628211ULL;
   }
   printf("output_hash=%016llx\r\n", (unsigned long long)hash);

Run the same program three times and compare the hash. Then run the same artifact on
the host and the target and compare the full output with the declared rule; a hash
difference tells you there is a problem, the full diff tells you where.

4. Reading an instruction count
--------------------------------

An instruction count in a functional emulator (for example QEMU's execution trace) is
a useful, reproducible proxy for "how much work does this graph ask the target to
do". It is **not** a clock-cycle count and **not** a wall-clock latency.

.. list-table:: From instruction count to a bounded statement
   :header-rows: 1
   :widths: 26 74

   * - Quantity
     - How to treat it
   * - Instructions executed
     - A deterministic software cost under a given toolchain, ISA and input
   * - Budget (e.g. 20 ms at 64 MHz)
     - A derived upper bound only if IPC and clock are stated as assumptions
   * - Ratio to budget
     - A workload comparison, not a measured frame rate on silicon
   * - Emulator name
     - Part of the method; a Renode board model and a QEMU CPU model are different scopes

Example: a recorded count of 1,652,346 instructions for a model, compared with a
budget of 1,280,000 at 64 MHz and IPC = 1, gives a ratio of about 1.29×. The honest
sentence is: "the instruction count is above the assumed 20 ms budget at 64 MHz,
IPC = 1; no silicon latency is claimed." The dishonest sentence is: "it misses the
20 ms deadline on the chip" — the chip was never measured.

The same discipline applies to an accelerated counter or a Renode board model. A
Renode board model can prove that an image boots on a named board configuration; it
does not prove the wall-clock performance of a physical board.

5. Evidence levels
------------------

The documentation uses levels to prevent category errors. A higher-level statement
must not quietly borrow the authority of another level.

.. list-table:: Evidence ladder used in this project
   :header-rows: 1
   :widths: 14 40 46

   * - Level
     - What it is
     - What it cannot prove
   * - Host
     - Compiles and runs on a developer host; independent reference comparison
     - Board memory, clock, peripheral behavior or silicon latency
   * - Emulated
     - Runs in a functional emulator (CPU model, board model, instruction trace)
     - Physical board timing, power, analog behavior or vendor silicon parity
   * - Emulated board
     - Boots/runs on a named board model in an emulator (e.g. Renode)
     - A physical board measurement; it is still a model
   * - Physical board
     - Runs on the named physical part under a recorded clock/memory map
     - Production power/thermal/EMC qualification unless tested
   * - Silicon measured
     - Throughput/power measured on the chip against a vendor library
     - Model accuracy or a universal workload claim

Whenever a page says ``not yet``, it is marking an empty row in this table on purpose.
Do not remove it because a related lower-level result exists.

6. Local validation versus CI
------------------------------

There are two different jobs, and mixing them creates brittle gates:

**Local validation** answers "does this story still reproduce today for this
engineer?" It may use a local model, a downloaded dataset, a host inference runtime or
a board on a desk. It produces a reading, an image or a GIF, and a short record of
model/data provenance. It is useful to run often while authoring a page.

**CI gates** protect contracts that must hold on every commit in a clean checkout:
public header annotations, document structure/language/path rules, generated evidence
drift and the core library tests/KAT chains. CI should not require a locally
downloaded dataset, a vendor SDK or a case demo's output bytes to exist.

Consequences:

- A docs example may be validated locally and included with its observed output; it
  does not need to become a CI job or a KAT chain.
- A generated evidence page must still have a deterministic generator and a drift
  check, because it is a published contract.
- A local instruction count can be quoted in a showcase with its target and method,
  but it is not a substitute for a parity test or a board acceptance record.

This separation keeps the demos honest without turning the CI into a machine that
downloads models and renders GIFs on every push. If you later automate a demo, put
its artifacts in a dedicated local validation area and do not make its success a
precondition for unrelated library changes.
Structural extension evidence
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The seven structure classes A-G and the six initial bounded extensions are supported
by a manifest, focused fixtures, unit tests, profile decisions and committed
measurement notes under ``.github/project/qa/measure/``. That evidence is structural:
it shows that a class can be declared, negotiated, planned, built and refused by name.
It does not prove model accuracy, full-model decode loops, throughput, latency or
silicon performance, and it does not make the runtime a general dynamic-shape or
control-flow engine. Future model families remain unimplemented until a real model
and a separate design justify them. State this scope whenever a structure extension
result is quoted.
7. Writing a bounded claim
---------------------------

Use this template when adding a number or a visual to a page:

.. code-block:: text

   <Object and version> runs on <host/emulator/board> with <input>.
   Compared with <reference>, <metric> is <value> under <rule>.
   This is <evidence level>; it does not prove <the missing scope>.

Two more rules from experience:

- **Do not let a figure carry a claim its caption denies.** A GIF of a host model is
  not evidence of a board run; say so in the caption and in the hero status.
- **Do not let a recording overwrite a measurement.** If an input fixture is fixed by
  seed, call it a fixture; if it came from a real model, state its license and sample
  provenance.

8. Quick audit checklist
-------------------------

Before you publish a case page or a claim:

- [ ] The artifact or model identity and version are stated.
- [ ] The input fixture/provenance and its split are stated (train/test/illustration).
- [ ] The reference implementation or labels are identified.
- [ ] The comparison rule and the number of compared values are stated.
- [ ] The target/evidence level is stated; missing scopes say ``not yet``.
- [ ] A visual has a caption saying what it does **not** show.
- [ ] No internal ratio or local path is presented as a public product claim.  - [ ] A structure-extension result is labelled structural and does not borrow a
        model, throughput or silicon claim.- [ ] The local validation can be repeated from the documented method.

Next steps
----------

- Read the design behind the tiers in :doc:`../architecture/kernels-and-adaptation`
  and the modes/memory legs in :doc:`../architecture/graph-and-memory`.
- See the public evidence pages: :doc:`../evidence/evidence` and
  :doc:`../evidence/gallery`.
- Apply the checklist to the stories in :doc:`../showcase/application-stories`.
  - Add a bounded structure extension with :doc:`../development/add-a-structure-extension`.
