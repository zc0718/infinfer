How a `.tflite` model maps onto these operators
===============================================

.. admonition:: Scope of this page

   **Answers:** which TFLite operators map onto library rows and which stay on the host.
   **Not here:** ONNX mapping or per-cell test evidence (see :doc:`../capability`).

This page records the operator-level decisions taken when a model from another
runtime has to run here. They are decisions, not preferences: each one changes
what a blob contains, so they are written down once instead of being re-argued
per model.

The audit comes first
---------------------

The subset audit reads a model with the schema that ships inside the vendored
tflite-micro tree and prints the operators it actually uses, their versions and
the tensor types, then checks them against the capability matrix. It exits
non-zero when something is outside the subset.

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

The rule is one bucket in the TFLite front end:

.. literalinclude:: ../../../../api/infinfer_import/tflite_subset.py
   :language: python
   :start-at: # Operators that change how a tensor is spelled
   :end-before: # Operators a real model uses
   :caption: The reshape alias rule in the TFLite front end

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

Two things are deliberately **not** in the vocabulary
------------------------------------------------------

Both were asked for by a model family, and both answers are decisions rather than
backlog items, because a backlog item nobody intends to build is a promise with a
different spelling.

**Non-maximum suppression** is a selection over boxes, not a layer over a dense
tensor: its output length depends on the data, so a ``matrix.yml`` cell would
claim a per-element tier story that cannot exist (there is nothing to vectorise
across a variable candidate count, and the cost is dominated by comparisons and a
partial sort). A detection case that needs it gets a bounded L2 helper -- fixed
candidate capacity, fixed output capacity -- and that helper is a *triggered*
deliverable: it starts when a detection model enters the supported set. Writing
the cell today would put "NMS" on the capability page as something that is owed
and can never be judged the way the other cells are judged.

**Mixed 16x8 quantisation** (int16 activations, int8 weights, int64 bias) is what
two real unet decoders contain, and it is not served. The distinction matters:
``int16`` *does* exist in the matrix -- as an element type of the ``fc``/``dot``
kernels, where the DSP extension accumulates ``int16 x int16`` into ``int64``
natively. What does not exist is a **layer-level** 16x8 path: ``conv2d`` and
``transpose_conv`` take int8 activations, and a second activation width needs its
own requantisation rules (a different accumulator width, a different saturation
bound, per-channel scales applied at a different point) plus its own evidence,
which is a second numeric width across every tier rather than a row in a table.
No claim on this page depends on it, so the honest form is an exclusion that names
the reason: those decoders are refused by name, and the reason is the lack of the
16x8 path, not the lack of a transposed convolution.

What this page does not do
--------------------------

It does not promise that any particular model imports. It names the mapping and
the refusals, and the audit tool names what a given file actually needs. A model
that passes the audit still has to be compared against an independent
implementation of the same arithmetic before anything is claimed about it.
