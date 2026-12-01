How a `.tflite` model maps onto these operators
===============================================

This page records the operator-level decisions taken when a model from another
runtime has to run here. They are decisions, not preferences: each one changes
what a blob contains, so they are written down once instead of being re-argued
per model.

The audit comes first
---------------------

``python3 .github/project/qa/prep/tflite_subset_audit.py <model.tflite>`` reads a
model with the schema that ships inside the vendored tflite-micro tree and prints
the operators it actually uses, their versions and the tensor types, then checks
them against ``src/kernel/matrix.yml``. It exits non-zero when something is
outside the subset.

Why a tool rather than a document: a graph one operator outside the subset does
not fail at import, it fails as a wrong number several layers later. The audit
also settles the question that a page like this tends to get wrong — *what the
model contains* versus *what it is supposed to contain*.

Mapping
-------

.. list-table::
   :widths: 26 30 44
   :header-rows: 1

   * - TFLite operator
     - This library
     - The decision behind it
   * - ``FULLY_CONNECTED``
     - ``fc``
     - weights are already ``[out][in]``; no transposition. ``transpose_b`` is
       refused rather than silently applied, because a wrong transpose produces
       plausible numbers
   * - ``DEPTHWISE_CONV_2D`` with input depth 1
     - ``conv2d`` with ``groups = 1``
     - with one input channel, depthwise + a multiplier *is* a dense
       convolution. Calling it ``dwconv2d`` would be a label, not a computation
   * - ``DEPTHWISE_CONV_2D`` with input depth > 1
     - ``dwconv2d`` with ``groups = in_channels``
     - the case the operator is named for
   * - ``CONV_2D``
     - ``conv2d``
     - weight layout transposed from ``[oc][kh][kw][ic]`` to ``[oc][kh][kw][ic]``
       — TFLite already uses that order, so the transposition is a no-op that is
       still asserted, not assumed
   * - ``RESHAPE``
     - **elided**
     - see below
   * - ``SOFTMAX``
     - not part of the numeric comparison
     - softmax is monotone: the predicted label is already visible in the int8
       logits, so comparing logits plus ``argmax`` tests the arithmetic without
       dragging in an activation that is re-normalised anyway
   * - anything else
     - refused, with the node name
     - a named refusal beats a best-effort import that is wrong three layers
       later

``RESHAPE`` is a view, not a copy
---------------------------------

A reshape does not move bytes. In a graph whose slots carry byte lengths, the
correct mapping is therefore **elision**: the consuming node reads the producing
node's slot, and the reshape disappears from the node table. That keeps the arena
identical to what a hand-written graph would need.

The elision is only allowed when the byte count is unchanged — same element
count, same element size — which is checked rather than assumed. A reshape that
changes the byte count, or one that reorders elements, is refused: the first is a
different operator wearing the same name, the second is a transpose.

This is why ``reshape`` does **not** appear in the operator matrix. Adding it
there would claim a runtime operation that this engine never performs.

What stays on the host
----------------------

Audio models ship as a *classifier* plus a *front-end* (spectrogram, mel filter,
quantisation), and the front-end is a graph of ``CAST``/``DIV``/``MINIMUM``/``MAXIMUM``/``STRIDED_SLICE``
that no microcontroller kernel set implements as graph operators. It stays on the
host: the blob carries features that were computed once and stored, exactly like
any other input tensor. The claim is then about the classifier, and it says so.

The quantisation rule is the one already in the tree
----------------------------------------------------

``(accumulator + bias) * multiplier + zero_point``, saturated, with
``multiplier = (input.scale * weight.scale[channel]) / output.scale``. It is not
re-derived here: the same rule is the reference implementation in the int8
convolution tests, so an imported model and a hand-written fixture agree by
construction rather than by hope.

What this page does not do
--------------------------

It does not promise that any particular model imports. It names the mapping and
the refusals, and the audit tool names what a given file actually needs. A model
that passes the audit still has to be compared against an independent
implementation of the same arithmetic before anything is claimed about it.
