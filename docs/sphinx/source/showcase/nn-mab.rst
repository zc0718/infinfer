Neural contextual bandit on public Treasury yields
==================================================

.. admonition:: Scope of this page

   **Answers:** how a small graph and the `forward → backward → step` primitives
   implement a neural contextual bandit on public Treasury-yield data, and what
   the recorded host run produced.
   **Not here:** a trading system, investment advice, an alpha claim, a cost or
   slippage model, or a target timing measurement.

**On 1,501 public daily Treasury yield observations (2019–2024), a 6→6→3 graph
predicting three arm rewards and choosing with a deterministic UCB bonus ends at
terminal wealth 1.187941 against 1.090588 for equal weight and 1.158466 for fixed
cash.**

**Where it ran:** ``host`` (deterministic replay of the public U.S. Department of
the Treasury daily par yield curve; 22-day warm-up, 1,479 evaluated days).
**Not yet:** a target timing run, transaction costs, financing spreads or a
physical deployment.

.. _fig-nn-mab:

.. figure:: ../../images/ALL_nn_mab.png
   :alt: Neural UCB cumulative wealth and rolling arm shares on public Treasury yields
   :width: 96%

   Left: cumulative wealth of the neural UCB, fixed cash and equal-weight
   baselines on the host replay. Right: 60-day rolling arm shares chosen by the
   neural UCB. The arms are duration-approximated proxies; this does **not** show
   a tradable P&L, a cost model, or a target timing result.

One idea
--------

The runtime does not hide a policy or a target. It exposes explicit primitives:
a graph in ``INFR_GRAPH_STEP`` mode can run forward, accept a caller-written
target and loss seed, run backward, and update only its trainable parameter slots
with ``infr_graph_step``. A PID teacher and a bandit reward are therefore both
application policies built on the same primitives.

Here the three arms are simplified daily carry-plus-duration proxies:

- **cash**: the 3-month bill carry,
- **2-year**: 3-month-like carry minus a 1.9-year duration effect from the 2-year
  yield change,
- **10-year**: carry minus a 7.5-year duration effect from the 10-year yield
  change.

The six normalised inputs are the 10Y−3M and 10Y−2Y slopes, the 1-day and 5-day
10Y changes, the 1-day 2Y change, and 20-day 10Y volatility. A 6→6→3 MLP (63
parameters) predicts the next-day reward for each arm. The application adds a
deterministic UCB term, picks the highest score, writes the realised reward into
the chosen arm's target slot (other slots keep the prediction), runs forward once
more so the squared-loss activations match that target, seeds the loss, runs
``infr_graph_backward``, and calls ``infr_graph_step(0.05)``.

The data source is the public **U.S. Department of the Treasury, Daily Treasury
Par Yield Curve Rates** CSV for 2019–2024 (``home.treasury.gov``; public-domain
U.S. government data), normalised to ``Date,3 Mo,2 Yr,10 Yr``.

Minimal C/C++ example
---------------------

The graph and learning loop are small enough to fit in one device-shaped example.
The complete program is the Doxygen example ``nn-mab.cxx``; this block shows the
core update pattern:

.. code-block:: cpp

   static const infr_graph_slot kSlots[14] = {
       /* X(7) W1(42) Z1(6) H(6) W2(18) Y0(3) B2(3) Y(3)
          T(3) NEGT(3) M1(1) DIFF(3) SQ(3) LOSS(1) */
       {.elem_count = 7,  .rows = 1, .cols = 7, .dtype = INFR_DTYPE_F32},
       {.elem_count = 42, .rows = 6, .cols = 7, .is_parameter = 1, .dtype = INFR_DTYPE_F32},
       {.elem_count = 6,  .rows = 1, .cols = 6, .dtype = INFR_DTYPE_F32},
       {.elem_count = 6,  .rows = 1, .cols = 6, .dtype = INFR_DTYPE_F32},
       {.elem_count = 18, .rows = 3, .cols = 6, .is_parameter = 1, .dtype = INFR_DTYPE_F32},
       {.elem_count = 3,  .rows = 1, .cols = 3, .dtype = INFR_DTYPE_F32},
       {.elem_count = 3,  .rows = 1, .cols = 3, .is_parameter = 1, .dtype = INFR_DTYPE_F32},
       {.elem_count = 3,  .rows = 1, .cols = 3, .dtype = INFR_DTYPE_F32},
       {.elem_count = 3,  .rows = 1, .cols = 3, .dtype = INFR_DTYPE_F32},
       {.elem_count = 3,  .rows = 1, .cols = 3, .dtype = INFR_DTYPE_F32},
       {.elem_count = 1,  .rows = 1, .cols = 1, .dtype = INFR_DTYPE_F32},
       {.elem_count = 3,  .rows = 1, .cols = 3, .dtype = INFR_DTYPE_F32},
       {.elem_count = 3,  .rows = 1, .cols = 3, .dtype = INFR_DTYPE_F32},
       {.elem_count = 1,  .rows = 1, .cols = 1, .dtype = INFR_DTYPE_F32},
   };

   /* One day: forward predicts three rewards, then the caller writes the
      chosen arm's reward into T and reruns the small graph for the loss. */
   infr_graph_forward(&graph);
   const float *pred = (const float *)infr_graph_slot_data(&graph, MAB_Y);
   float *target = (float *)infr_graph_slot_data(&graph, MAB_T);
   memcpy(target, pred, 3U * sizeof(float));
   target[arm] = (float)(reward * 1000.0);
   infr_graph_forward(&graph);
   float *seed = (float *)infr_graph_grad_data(&graph, MAB_LOSS);
   seed[0] = 1.0F;
   infr_graph_backward(&graph);
   infr_graph_step(&graph, 0.05F);

Build and run
-------------

Compile the complete Doxygen example ``nn-mab.cxx`` against the library and
pass it a normalised Treasury CSV plus an output directory:

.. code-block:: sh

   c++ -O2 -std=c++17 -I"$INFER_INCLUDE" nn-mab.cxx -L"$INFER_LIB" -linfinfer -lm -o nn-mab
   ./nn-mab treasury_yields.csv out

The program prints the summary and writes ``mab_matrix.csv`` and
``mab_trace.csv`` under the output directory. Repeated runs with the same CSV
produce byte-identical matrix and trace files.

What you see
------------

The host replay evaluates 1,479 days after the 22-day warm-up. Terminal wealth
starts at 1.0; maximum drawdown is relative to the running peak.

.. list-table::
   :header-rows: 1
   :widths: 26 22 22 30

   * - Policy
     - Terminal wealth
     - Max drawdown (%)
     - Picks / share (cash / 2Y / 10Y)
   * - ``neural_ucb``
     - 1.187941
     - 1.6479
     - 1117 / 341 / 21
   * - ``neural_greedy``
     - 1.158466
     - 0.0000
     - 1479 / 0 / 0
   * - ``tabular_ucb``
     - 1.173866
     - 2.3926
     - 769 / 699 / 11
   * - ``equal_weight``
     - 1.090588
     - 9.2251
     - —
   * - ``fixed_cash``
     - 1.158466
     - 0.0000
     - —
   * - ``fixed_2y``
     - 1.114263
     - 6.0925
     - —
   * - ``fixed_10y``
     - 0.996100
     - 23.3642
     - —
   * - ``best_fixed_hindsight``
     - 1.158466
     - 0.0000
     - —

On this sample the neural UCB ends above equal weight, fixed cash and the
plain tabular UCB; the no-exploration variant locks onto cash. That is one
fixed configuration on one historical sample, not a claim that the same result
generalises to live markets.

Honest edge
-----------

- **Not a trading system or investment advice.** The arms are simplified
  duration-approximated proxies with no transaction costs, financing spreads,
  taxes, slippage or market impact.
- **Not an alpha claim.** The data is a single public sample and the
  configuration was not cross-validated; results depend on the period, arms and
  features.
- **Not a target timing claim.** This is a host replay; no device timing or
  memory measurement is claimed for this application.
- **Not a general training framework.** One small graph updates one sample at a
  time with a fixed learning rate, using the same ``forward → backward → step``
  boundary described in :doc:`../getting-started/scope`.

Deep dive
---------

- The graph/adaptation primitives are explained in
  :doc:`../architecture/kernels-and-adaptation` and
  :doc:`../architecture/graph-and-memory`.
- For a teacher-rule application of the same primitives, see
  :doc:`adaptive-pid`; for self-supervised on-device fine-tuning, see
  :doc:`motor-aging`.
- The complete example is the Doxygen profile for ``nn-mab.cxx``; it reads a
  normalised Treasury CSV and an output directory and writes ``mab_matrix.csv``
  and ``mab_trace.csv``.
