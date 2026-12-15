Memory model
============

.. admonition:: Scope of this page

   **Answers:** where a graph's bytes live, what the three legs own, and how transient operator
   scratch is borrowed and returned.
   **Not here:** the format of a slot record (see :doc:`blob-format`) or measured arena sizes (see
   :doc:`../evidence`).

Caller-owned legs
-----------------

The runtime performs no hidden allocation on the MCU path. The caller brings three regions:

- **workspace** (``infr_workspace_init``) -- activation slots for an ``EVAL`` graph, plus transient
  scratch that composed operators borrow during a forward call.
- **activation** (``infr_activation_region``) -- retained intermediate slots for ``GRAD`` and
  ``STEP`` graphs.
- **state** (``infr_state_init``) -- parameter and persistent slots; sealed with
  ``infr_state_seal`` once initialisation is finished.

Borrow and return
-----------------

An operator that needs scratch takes a mark (``infr_workspace_mark``), allocates from the workspace
(``infr_workspace_alloc``) and releases back to the mark. A forward pass therefore leaves the
workspace where it found it; a caller can assert that the used watermark returns to the expected
floor.

Planning from an image
----------------------

``infr_blob_graph_plan`` reports the minimum bytes for the state leg and the workspace leg that
slot allocation needs. Those figures are floors for ``infr_graph_init``: an operator that borrows
scratch during forward needs extra workspace capacity, and a short leg produces
``INFR_ERR_BUFFER_TOO_SMALL`` rather than growing silently.
