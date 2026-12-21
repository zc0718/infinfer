Nine application stories: control, markets, vision, audio and LLM
=================================================================

.. admonition:: Scope of this page

   **Answers:** which application stories exist, what each one demonstrates, and what
   its evidence status means.
   **Not here:** the capability matrix (see :doc:`../evidence/capability`), the symbol
   reference, or the full measured record (see :doc:`../evidence/evidence`).

Most readers arrive with a scene in mind, not a feature list: *can a small device read a
handwritten digit, hold a control loop, choose among market arms, find objects in an
image, hear a keyword, emit tokens, or keep a model tuned while a motor ages?* This
section puts the scenes
first. Every story is written the same way:

- **Scene** — the user need and the visible result.
- **Minimal C/C++ example** — a small, device-shaped program you can copy, compile and
  flash; it does not depend on a repository checkout or a host helper script.
- **Build / flash / run** — the mechanical steps, in the spirit of a blink-LED
  bring-up.
- **Proof and honest edge** — only the recorded numbers, the ``not yet`` items and the
  boundaries that keep the story truthful.

At a glance
-----------

.. list-table::
   :header-rows: 1
   :widths: 22 48 30

   * - Story
     - What it shows
     - Status
   * - :doc:`adaptive-pid`
     - One tiny learner tunes PID gains for a 10 ms motion plant and a 100 ms thermal
       plant through the same graph update.
     - ``host`` + simulated; target timing **not yet**
   * - :doc:`motor-aging`
     - A 31-parameter inverse-dynamics head fine-tunes on the device from its own
       encoder and applied-voltage data while a simulated motor ages; final static
       error at 100 rad/s is 0.0097 rad/s against 17.5 rad/s for a frozen head.
     - ``host`` + simulated plant; physical motor **not yet**
   * - :doc:`nn-mab`
     - A 63-parameter neural contextual bandit predicts rewards for three
       Treasury-yield arms and explores with UCB; terminal wealth 1.187941 against
       1.090588 for equal weight on the 2019–2024 host replay.
     - ``host`` public Treasury data; target timing and cost model **not yet**
   * - :doc:`digit-recognizer`
     - The same 37,160 B ``.infr`` reads handwritten digits on a Cortex-M4 model and
       an AArch64 Linux target (historical asset not shipped; see the page's not-yet note).
     - ``host`` + ``emulated``; physical board **not yet**
   * - :doc:`yolo-object-recognition`
     - A real YOLOX-Nano model finds bears, beds, people and skis in COCO images; a
       device-side detector/NMS graph shows the same call pattern.
     - ``host`` reference + ``emulated`` graph; YOLO artifact on device **not yet**
   * - :doc:`real-time-audio`
     - An int8 keyword model maps 49×40 audio features to four logits in a 20 ms
       always-on window — and reports that the M4 count is above budget.
     - ``host`` + ``emulated``; over budget; no accuracy claim
   * - :doc:`mcu-decoder`
     - A 13,468 B int8 decoder graph runs on an emulated MCU path; a host reference
       shows a real greedy token stream.
     - ``host`` + ``emulated``; chip memory budget **not yet**
   * - :doc:`vendor-backend`
     - One graph selects scalar, SIMD or vendor tiers without changing its ``.infr``
       bytes, while the scalar reference stays the correctness definition.
     - tier selection + parity evidence; vendor silicon parity **not yet**
   * - :doc:`vision-detector`
     - Detector boxes plus NMS on a fixed int8 fixture, with the measured M4 cost
       above a 30 fps frame budget.
     - ``host`` + ``emulated``; no mAP claim; M4 below 30 fps

Where to go next
----------------

- New to the library's abstractions? Start with :doc:`../architecture/principles`, then
  :doc:`digit-recognizer` or :doc:`yolo-object-recognition`.
- Need to build, port or select a backend? Use :doc:`../guides/build-port-board`.
- Need to map a model into ``.infr`` and understand the runtime objects? Use
  :doc:`../guides/model-to-infr-runtime`.
- Need to check determinism, measure an emulated cost or read a claim? Use
  :doc:`../guides/verify-measure-claim`.
