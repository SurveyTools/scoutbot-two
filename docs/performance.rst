Performance
===========

This page explains how Scoutbot measures performance -- Core ML backend timing, batched tile
inference, and cross-image concurrency -- and how to read the current benchmark output. For the
settings to use on your hardware, start with `Tile throughput (December 2026)`_.

Tile throughput (December 2026)
-------------------------------

Measured on an M5 Pro (18 cores, 48 GB) on 2026-12-01 over BB25 survey JPEGs (9504x6336 px,
60 MP, 425 tiles of 512 px per image) with ``v3`` / ``v3-coreml``. Every row is a full
``batch-resumable`` run over the same 48 images (every eighth frame of one transect), start-up
included. The baseline is the single-process ``scoutbot batch`` of the same release before these
changes (0.35 img/s on this machine).

.. list-table::
   :header-rows: 1

   * - Backend and settings
     - Workers x batch (planned)
     - img/s
     - vs baseline
   * - Core ML, ``--processes 1``
     - 1 x 32
     - 0.67
     - 1.9x
   * - Core ML, ``--processes auto``
     - 3 x 32
     - 0.87
     - 2.5x
   * - Core ML, ``--processes auto --compute-units mixed``
     - 4 x 32 (2 Neural Engine + 2 GPU)
     - **1.27**
     - **3.6x**
   * - MPS (``v3 --device mps``), ``--processes 1``
     - 1 x 8
     - 0.25
     - --
   * - MPS, ``--processes auto``
     - 2 x 8
     - 0.32
     - --

MPS before batched tile inference ran at 0.16 img/s, so batching plus two workers doubles it.
Core ML is still about four times faster than MPS on this machine; use a Core ML config on Apple
Silicon when you can. CUDA has not been re-measured yet (see :doc:`roadmap`).

Where the speed came from
~~~~~~~~~~~~~~~~~~~~~~~~~~~

* **Batched tile inference.** SAHI 0.11.36 sends one tile per model call. Scoutbot now slices
  and merges with SAHI's own functions but sends tiles in batches; its output is checked to be
  identical to SAHI's. It also skips a second full-image decode that SAHI performs, so the CPU
  work per image fell from ~0.76 s to ~0.23 s.
* **Scoutbot's own Core ML runner** replaces Ultralytics' Core ML backend, which added ~45% per
  tile, pinned the Neural Engine and could not take a batch. Single-process Core ML went from
  2.49 to 1.46 s per image.
* **Several workers, sized to the machine.** ``--processes auto`` stops at the point where more
  workers stopped helping (Neural Engine 3, GPU 3, mixed 4, MPS 2), or earlier if memory or cores
  run out.
* **Mixed Neural Engine + GPU workers.** Once the Neural Engine is saturated (~0.9 img/s, close to
  its raw ~0.93 img/s for 425 tiles), the GPU is a second, independent accelerator. Mixed runs
  reach 83% of the 1.66 img/s raw ceiling of both together.

Batch size
~~~~~~~~~~

Single process, BB25:

.. list-table::
   :header-rows: 1

   * - Batch size
     - Core ML runner (s/img)
     - MPS (s/img)
     - MPS GPU memory per worker
   * - 1
     - 1.69
     - 6.14
     - 1.2 GB
   * - 8
     - 1.49
     - 4.30
     - 1.2 GB
   * - 16
     - 1.46
     - 4.62
     - 2.3 GB
   * - 32
     - 1.46
     - 4.50
     - 3.3 GB
   * - 64
     - 1.44
     - 4.37
     - 8.2 GB
   * - 128
     - 1.47
     - 4.06
     - 12.8 GB

Core ML levels off from batch 16; the planner uses 32. MPS gets nearly all its gain at batch 8,
and larger batches cost about 100 MB of GPU memory per tile; on 24 MP images, batch 32 and above
were *slower* (1.87 s at 8, 2.76 s at 128). The planner therefore uses 8 for MPS.

Mixed compute units and repeatability
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Which worker an image lands on varies from run to run, and the Neural Engine and GPU differ by
fp16 rounding. Against a Neural Engine-only run of 37 images, a mixed run matched 269 of 273
detections (IoU >= 0.9, confidence within 0.011). Of the other four, two sat at the 0.45
threshold and dropped out; two kept their confidence but changed size, because a borderline box
from a neighbouring tile was merged in. Use the default (Neural Engine only) when runs must be
repeatable.

Reading the run summary
~~~~~~~~~~~~~~~~~~~~~~~

``--summary-json`` now also records:

* ``resources`` -- what was probed (available memory, cgroup limit, cores, free GPU memory), the
  planned workers and batch size with the reasons, any warnings, and ``swap_used_delta_bytes``.
  A swap increase means the estimate was too optimistic for this machine.
* ``batch_size_reductions`` -- per worker, how many times GPU out-of-memory halved the batch.
* ``per_worker_overrides`` -- per worker, its compute units (mixed runs).
* ``start_method`` -- ``forkserver``, or ``spawn`` for workers that use Metal (MPS and Core ML on
  the GPU), which fail in forked processes.

Smaller machines
~~~~~~~~~~~~~~~~

Planner choices for 60 MP images, from the measured costs. These are computed, not run: macOS
cannot cap a process group's memory, so they are unverified on real 8 GB and 16 GB Macs.

.. list-table::
   :header-rows: 1

   * - Machine (free memory)
     - Core ML
     - Core ML mixed
     - MPS
   * - 8 GB Mac (~3.5 GB free)
     - 2 x 8
     - 2 x 8
     - 1 x 1, warns it will swap
   * - 16 GB Mac (~8 GB free)
     - 3 x 32
     - 4 x 32
     - 2 x 8
   * - 48 GB M5 Pro (26 GB free)
     - 3 x 32
     - 4 x 32
     - 2 x 8

An MPS worker needs ~2.9 GB for a 60 MP image, so an 8 GB Mac should use a Core ML config.

Core ML benchmark
-----------------

``benchmarks/benchmark_coreml.py`` runs the full SAHI-tiled pipeline over the images in
``examples/`` for each variant. The benchmark now produces two views of the same run:

* a human-readable comparison table for quick inspection
* an optional machine-readable JSON summary via ``--summary-json``

The benchmark is still a full pipeline test, not an isolated model microbenchmark. It measures
the serial tile path that Scoutbot actually uses, so the numbers include Python, SAHI,
Ultralytics, Core ML dispatch, and post-processing overhead.

.. note::

   ``examples/`` images are stored via Git LFS. Before running the benchmark::

       brew install git-lfs   # once per machine
       git lfs install        # once per clone
       git lfs pull           # downloads the actual images (~23 MB)

   Or point ``--images`` at your own directory of aerial survey JPEGs.

::

   uv run python benchmarks/benchmark_coreml.py
   uv run python benchmarks/benchmark_coreml.py --family cls
   uv run python benchmarks/benchmark_coreml.py --summary-json benchmark-summary.json

What the benchmark records
--------------------------

The structured benchmark summary tracks the timings that matter for the M1 / M4 gap:

* image discovery and validation
* image decode / load time
* model fetch / export / load time
* slice generation
* per-tile model invocation count
* per-tile prediction time
* post-processing / NMS time
* result serialization
* Core ML compute-unit metadata where the runtime can provide it
* direct ``coremltools`` prediction timing when the Core ML path exposes it

The summary also records warm-up timing separately so the first image does not contaminate the
timed average.

How to read the output
----------------------

The human table is for people. It shows mean milliseconds per image, relative speedup, and parity
against the PyTorch CPU baseline.

The JSON summary is for automation. It is intended for downstream analysis, pipeline diagnostics,
and future agentic tuning. The machine-readable form is useful when Scoutbot is part of a broader
pipeline and the benchmark result needs to be consumed without scraping terminal output.

The Core ML run still reflects the real serial tile path, so it should not be read as a clean
hardware throughput benchmark. Earlier M1 / M4 wall-clock numbers were too close because they
included this dispatch overhead. The structured summary exists so future investigations can see
which phase is actually expensive instead of guessing from one aggregate number.

Current M1 / M4 comparison
~~~~~~~~~~~~~~~~~~~~~~~~~~

The July 2026 M1 and M4 JSON summaries both ran the same ``examples/`` corpus with six timed
images after one warm-up image (880 timed tile invocations per variant). The M4 is consistently
faster, but the full-pipeline Core ML gap is smaller than a raw hardware comparison would suggest
because serial tile orchestration and post-processing remain part of the measured wall time.

.. list-table::
   :header-rows: 1

   * - Family / variant
     - M1 ms/img
     - M4 ms/img
     - M1 / M4
   * - ``onecls`` / ``pt-cpu``
     - 33680.4
     - 24626.9
     - 1.37x
   * - ``onecls`` / ``pt-mps``
     - 7582.2
     - 3252.9
     - 2.33x
   * - ``onecls`` / ``coreml``
     - 3618.6
     - 2191.7
     - 1.65x
   * - ``cls`` / ``pt-cpu``
     - 18096.2
     - 13851.6
     - 1.31x
   * - ``cls`` / ``pt-mps``
     - 7580.9
     - 3173.2
     - 2.39x
   * - ``cls`` / ``coreml``
     - 3147.7
     - 2196.5
     - 1.43x

For Core ML specifically, the attributed ``perform_inference`` totals were 1.74x slower on M1 for
``onecls`` and 1.44x slower for ``cls``. The unattributed full-pipeline remainder was also slower
on M1 (1.51x and 1.43x respectively), which means the comparison is not only a Core ML runtime
question. Both machines reported ``compute_units_requested=all`` and ``compute_units_actual=null``.
That ``all`` label was inaccurate: Ultralytics' Core ML backend pinned ``CPU_AND_NE`` at the time.
Scoutbot's own runner now loads the requested compute units, and reports ``cpu_and_ne`` by
default. ``compute_units_actual`` stays ``null`` because coremltools cannot report which unit ran.

Compute-unit observability
--------------------------

The benchmark phase-total output now surfaces Core ML compute-unit metadata when the runtime
provides it. The suffix on each phase-total line takes one of three forms:

* **Non-Core ML variants** (``pt-cpu``, ``pt-mps``): no suffix. Compute-unit fields are not
  applicable and are omitted entirely so the line stays uncluttered::

      pt-cpu   tiles=128 invocations=2

* **Core ML variant with known actual**: both fields are printed::

      coreml   tiles=128 invocations=2 requested=cpu_and_ne actual=cpu_and_ne

* **Core ML variant where actual cannot be determined**: the requested value is shown and
  ``actual`` is rendered as ``null`` (not ``unknown``) to make the absence explicit::

      coreml   tiles=128 invocations=2 requested=cpu_and_ne actual=null

The ``requested`` value is the compute-unit hint passed to Core ML at model load time.
The ``actual`` value is read back from the runtime after inference; ``null`` means the
runtime did not expose this information for that invocation, not that inference failed.

When ``actual=null`` appears, confirm ANE engagement via Activity Monitor's *Neural Engine*
column (0% means the model fell back to CPU/GPU), or investigate whether the ``coremltools``
version exposes the compute-unit readback API for the installed runtime.

Concurrency benchmark (CUDA)
----------------------------

``benchmarks/benchmark_concurrency.py`` measures a different axis than the Core ML benchmark: how
throughput scales when whole images are processed concurrently on a single CUDA GPU. It runs the
full ``v3`` pipeline over a directory of images in three modes -- ``sequential``, ``threaded``,
and ``multiprocess`` -- and reports mean milliseconds per image, relative speedup, and per-phase
timing totals drawn from the same observability events the rest of Scoutbot emits.

::

   uv run python benchmarks/benchmark_concurrency.py
   uv run python benchmarks/benchmark_concurrency.py --modes sequential multiprocess --processes 8

The finding
~~~~~~~~~~~

Profiling on real survey imagery (8000x5320px, ``v3``) on an RTX 5070 showed each ``pipeline()``
call splits roughly **55% GPU inference / 45% CPU**, where the CPU portion is SAHI slice
generation and NMS merge -- pure single-threaded Python that runs *between* GPU calls. On the full
Matetsi survey the GPU sat at ~30% utilization while one CPU core pinned at ~90-100% and the other
23 cores stayed idle: the serial CPU pre/post-processing was starving the GPU, not the GPU itself
being the bottleneck.

Two ways to overlap that work were measured:

* **Threading** (shared model, one process) plateaued at roughly **-22%** and stopped improving
  past ~8 workers. Python's GIL means threads only overlap the fraction of work that releases it
  (GPU kernel launches), not the CPU-bound 45%.
* **Multiprocessing** (separate processes, each with its own model, no shared GIL) reached roughly
  **-55% (about 2x)** and plateaued around 8 processes. The model is small enough (~1-2 GB VRAM)
  that several loaded copies share one 12 GB GPU comfortably. On the full Matetsi survey this is
  about **9 hours instead of ~20**.

This is a CUDA / NVIDIA observation and is distinct from the Core ML M1 / M4 gap above: the
CPU-versus-accelerator balance, and therefore the payoff from concurrency, differs by backend.

``batch_resumable(processes=N)`` (see :doc:`usage` and :doc:`configuration`) turns this finding
into a first-class, resume-safe mode. Every ``processes>1`` run -- and, when requested via
``summary_json`` / ``--summary-json``, every sequential run too -- emits a machine-readable
summary in-band with fields drawn from the same observability events described below:
``per_worker_counts`` (how evenly work was balanced across workers), ``phase_totals_ns``
(including a derived ``sahi+post`` CPU bucket), and ``inference_duty_per_worker``. The latter is
an honest proxy for how much of a worker's wall time was spent in GPU inference calls -- it is
**not** a GPU-occupancy measurement, since it cannot see time spent on the GPU by other workers.

Two axes, one measured
~~~~~~~~~~~~~~~~~~~~~~~~

There are two independent ways to parallelize this workload:

* **Cross-image** -- process several images at once, each on its own model copy. This is what the
  benchmark measures and what delivered the ~2x above.
* **Within-image** -- run the tiles of a *single* image as larger batched inferences. This is now
  measured and on by default; see `Tile throughput (December 2026)`_.

The two combine: ``--processes auto`` plans the worker count and the batch size together.

Productionization has landed
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The benchmark itself proves the speedup but deliberately **discards results**; it does not append
to the resumable JSONL file. The hard part of exposing this as a first-class mode was write
integrity: ``batch_resumable`` guarantees crash-safe resume by appending each result to a single
JSONL file, and several processes appending to that file directly would interleave and corrupt
lines (writes larger than ``PIPE_BUF`` are not atomic).

``batch_resumable(processes=N)`` (see :doc:`usage` and :doc:`configuration`) now solves this with
a single-writer design: worker processes each load their own model copy and process images
independently, but only the parent process writes to the JSONL file, appending one flushed result
at a time in completion order as workers finish. Workers are launched via ``forkserver`` (or
``spawn`` for workers that use Metal, which fail in forked processes). A lost
or hung worker is treated as dead once it misses a bounded per-result deadline
(``SCOUTBOT_MP_RESULT_TIMEOUT``, default 600 seconds) and aborts the run fail-fast; everything
already flushed to disk stays valid, so re-running the same command resumes the rest. A
machine-readable run summary (``summary_json`` / ``--summary-json``) is available in both modes.
Remaining real-survey validation at scale and per-GPU default guidance for ``processes`` are
tracked in :doc:`roadmap`.

What remains deferred
---------------------

The current benchmarks do not try to measure every possible optimization. The following remain
follow-up work:

* re-measuring CUDA with batched tile inference, and the per-worker CUDA costs the planner needs
  (until then CUDA runs one tile per call and ``--processes auto`` picks one worker)
* direct hardware counters for ANE utilization

Observability Follow-up
-----------------------

The next investigation is tracked in :doc:`roadmap`. The benchmark now emits structured phase
timings and a machine-readable summary, so the follow-up can focus on explaining the remaining
overhead instead of inferring it from a single opaque wall-clock number.
