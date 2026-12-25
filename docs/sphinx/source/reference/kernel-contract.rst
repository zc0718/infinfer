Kernel contract
===============

.. admonition:: Scope of this page

   **Answers:** what a kernel body looks like, what it may and may not receive, and how the matrix
   decides which cells exist.
   **Not here:** graph-level APIs (see :doc:`c-api`) or a step-by-step kernel walkthrough (see
   :doc:`../development/add-a-kernel`).

Signature rules
---------------

A kernel body is a plain C function registered behind one registry. It receives element counts and
pointers, not shapes or strides: shape belongs to the graph layer. A body validates its pointers,
accepts a quantisation record only for the cells that use one, and returns an ``infr_status`` code.

The single source
-----------------

``src/kernel/matrix.yml`` declares every kernel cell (kernel name, ``dtype``/``quant`` pair, tiers
that implement it, front-end operator names, gradient status). Tests, the registry and the
rendered :doc:`../evidence/capability` page derive from that file; a cell that is not declared is not
dispatchable.

Composed rows and structure extensions
--------------------------------------

The matrix also declares composed operator rows built from kernel cells. The initial structure
extension operators ``stateful_scan``, ``sparse_conditional`` and ``gather`` are such composed
rows: they are executed by trusted built-in handlers in the graph layer, compose ordinary
shape-free kernels (``mul``, ``add``, ``copy``), and declare ``fp32/none`` with an explicit
no-gradient reason. They do not change the kernel signature rule or load arbitrary extension
code. See :doc:`../architecture/model-boundaries` and
:doc:`../development/add-a-structure-extension` for the class vocabulary and extension workflow.

Tiers
-----

A cell may be implemented by a scalar reference row and by one or more vector or DSP tiers. Every
tier row is judged against the scalar row on the target it targets; a tier that is declared but not
implemented is shown as pending rather than as available.
