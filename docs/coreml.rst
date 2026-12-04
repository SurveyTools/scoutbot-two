Core ML (Apple Neural Engine)
-----------------------------

Scoutbot can run the v3 / v3-cls localizers as Core ML ``.mlpackage`` bundles, so inference
is dispatched through Apple's Core ML runtime (and is eligible for the Neural Engine) on
macOS. The Core ML configs mirror their PyTorch counterparts and produce detections within
sub-pixel / FP16 tolerance of the ``.pt`` models — see `Parity and caveats`_.

This is a macOS feature. It requires ``coremltools>=9.0``. See :doc:`installation` for Apple
Silicon setup and explicit export commands.

Configs
~~~~~~~

Two Core ML configs are registered in ``scoutbot.model_store`` alongside ``v3`` / ``v3-cls``:

``v3-coreml`` — single-class detector
   * Bundle: ``yolov8-onecls.kaza.mlpackage``
   * Source: ``v3``

``v3-cls-coreml`` — multi-class species classifier
   * Bundle: ``yolov8-cls.kaza.mlpackage``
   * Source: ``v3-cls``

Each carries ``backend: 'coreml'`` and a ``source`` key naming the ``.pt`` config it is exported
from. Select one the same way as any other config::

    import scoutbot
    wic, detections = scoutbot.pipeline('image.jpg', config='v3-cls-coreml')

or via the CLI / env var (``CONFIG=v3-coreml``, ``--config v3-coreml``).

Exporting the bundles
~~~~~~~~~~~~~~~~~~~~~~

Unlike the ``.pt`` models, the Core ML bundles are **not hosted** — they are exported on demand
from their source ``.pt`` model and cached at ``~/.osw/models/``. The first time a Core ML
config is used, ``scoutbot.model_store.fetch()`` fetches the source ``.pt`` (downloading it if
needed) and converts it; subsequent runs reuse the cached bundle. Nothing extra is required to use
a Core ML config — the export happens transparently.

To build (or rebuild) the bundles explicitly::

    uv run scoutbot export-coreml                       # export all coreml configs
    uv run scoutbot export-coreml --config v3-coreml    # one config
    uv run scoutbot export-coreml --force               # re-export even if present

Or from Python::

    from scoutbot import loc
    loc.export_coreml('v3-coreml', force=True)

The export is::

    YOLO(pt_path).export(format='coreml', quantize='fp16', nms=False, imgsz=slice_width)

* ``quantize='fp16'`` — FP16 weights (a Neural Engine eligibility requirement). ultralytics
  ``>=8.3`` replaced the boolean ``quantize=True`` with explicit precision values
  (``'fp16'`` / ``'int8'`` / ``8`` / ``16`` / ...); the older ``half=True`` spelling is deprecated.
* ``nms=False`` — no built-in NMS; SAHI performs class-agnostic NMS downstream, so baking it
  into the model would double up.
* ``imgsz`` is taken from the config's slice size (512), giving the model a **fixed** 512×512
  input. Static shapes are an ANE requirement, and matching the slice size avoids a resize on
  every tile.

Ultralytics writes ``<pt_stem>.mlpackage`` next to the source ``.pt``; since the ``.pt`` lives in
the cache, the bundle lands exactly where ``fetch()`` expects it.

How it runs in the pipeline
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``scoutbot.pipeline()`` slices each image into 512×512 tiles with SAHI's own slicing code and
sends them to ``tile_batched.Yolov8DetectionModel`` in batches (32 by default on a typical Mac;
see :doc:`configuration`). For a ``.mlpackage`` model, that class hands the tiles to
``CoreMLTileRunner`` (``scoutbot/tile_batched/coreml_runner.py``), Scoutbot's own Core ML runner.
It replaced Ultralytics' Core ML backend, which pinned the Neural Engine, ran only the first tile
of a batch, and added ~45% overhead per tile.

The runner:

1. **Loads** the bundle with ``coremltools.models.MLModel`` and the requested compute units.
2. **Letterboxes** each tile exactly as Ultralytics' predictor does (a no-op for full-size
   tiles) and passes it as an RGB image. The model's input colour space is RGB and SAHI's tiles
   are RGB, so this path needs no channel flip (the ``.pt`` path flips to the BGR Ultralytics
   expects).
3. **Predicts the whole batch** with coremltools' batch API, which was faster than a loop of
   single calls (Neural Engine 358 vs 320 tiles/s, GPU 362 vs 208).
4. **Decodes** with Ultralytics' own ``non_max_suppression`` and ``scale_boxes``, with the
   arguments its ``predict()`` uses, so the output matches the old path: on 37 survey images,
   273 of 273 detections were identical.

The ``--device`` option does not apply to Core ML; events report the device as ``coreml``.

Model contract
^^^^^^^^^^^^^^

The runner reads the model's input name and size, output name, class names and NMS flag from the
bundle, and raises rather than decoding an unexpected layout. It requires:

* exactly one output: the raw ``[1, 4 + classes, anchors]`` box tensor
* ``nms: False`` in the metadata ``args``: a bundle with NMS built in already emits final boxes
* as many ``names`` in the metadata as classes in the output

The one-class ``v3-coreml`` bundle lists 45 names; the runner takes the class count from the
output shape, so this works as long as the two agree.

Compute units
^^^^^^^^^^^^^

Choose the hardware with ``--compute-units`` (``compute_units=`` in the API): ``ane`` (Neural
Engine, the default, ``cpu_and_ne``), ``gpu`` (``cpu_and_gpu``), ``all``, ``cpu``
(``cpu_only``), or ``mixed`` for multiprocess runs, which alternates workers between the Neural
Engine and the GPU. On an M5 Pro, the Neural Engine and the GPU each run this model at about the
same speed, and mixed workers use both at once (1.27 img/s against 0.87 for the Neural Engine
alone; see :doc:`performance`).

* GPU compute units load and run reliably in fresh processes. Workers that use the GPU (``gpu``,
  ``all``, ``mixed``) therefore start with ``spawn``: in forked processes Metal intermittently
  fails with *"Unable to reach MTLCompilerService"* and the worker aborts.
* A GPU crash on other macOS hosts (an MPSGraph assertion, which is why Ultralytics pinned the
  Neural Engine) aborts the process and can't be caught. In multiprocess mode the run stops
  fail-fast and resumes on re-run; GPU units stay opt-in for that reason.
* ``mixed`` runs are not exactly repeatable; see :doc:`usage`.

Runtime observability
~~~~~~~~~~~~~~~~~~~~~

Scoutbot now exposes opt-in runtime hooks for the Core ML path. The public entry points accept an
optional ``observer=`` argument, and the private observability layer emits structured timing and
state events for model fetch, export, load, batch execution, and per-image pipeline runs.

Those events carry the cache-hit / export state that explains whether the bundle was reused or
rebuilt, and the benchmark summary surfaces Core ML compute-unit metadata directly from the event
stream. The current implementation is intentionally lightweight: no observer means no extra work.

Compute-unit metadata
^^^^^^^^^^^^^^^^^^^^^

Each inference event can carry two compute-unit fields:

``compute_units_requested``
   The compute units the runner loaded the model with (e.g. ``cpu_and_ne``, ``cpu_and_gpu``).
   It is now accurate: before Scoutbot's own runner, configs said ``all`` while Ultralytics
   loaded ``cpu_and_ne`` regardless. It is always known for Core ML variants and ``None`` for
   plain PyTorch variants. In mixed runs, each worker's units are also listed in the run
   summary's ``per_worker_overrides``.

``compute_units_actual``
   The physical hardware that executed inference, as reported by the Core ML runtime.
   Currently always ``null``: coremltools does not expose a public API to query which
   hardware unit (ANE, GPU, or CPU) ran a given prediction — ``MLModel.compute_unit``
   returns the loading parameter, not a runtime measurement. The field and the call site
   are retained so a future coremltools release that adds a real runtime query can be
   wired in without touching callers. For now the benchmark renders it as ``actual=null``.

   To confirm ANE engagement in practice, watch Activity Monitor's Neural Engine column
   while the benchmark runs: non-zero Neural Engine % indicates ANE utilisation.

The distinction matters when diagnosing performance: ``requested=cpu_and_ne actual=null`` is the
expected output on current Apple Silicon — Core ML was asked for the Neural Engine (with the CPU
for unsupported layers), but the runtime does not report which unit ran each layer.

The benchmark aggregates these fields across all timed inference events. If every event
reports the same value the summary collapses to a single scalar; if values differ across
events the summary keeps the full list so mixed-unit runs are visible.

For non-Core ML variants (``pt-cpu``, ``pt-mps``) neither field is set, so the benchmark
omits the compute-unit suffix entirely — the phase-total line shows only tile and invocation
counts.

When investigating the M1 / M4 gap, use the structured benchmark summary in :doc:`performance`
to separate the serial SAHI tile overhead from the Core ML-specific work.

Performance and benchmarks
~~~~~~~~~~~~~~~~~~~~~~~~~~

Core ML benchmark numbers, interpretation caveats, and planned diagnostics live in
:doc:`performance`. The short version: with batched tiles, the runner and ``--processes auto``,
Core ML on an M5 Pro runs at 0.87 img/s on 60 MP survey frames (1.27 with ``mixed``), close to
the Neural Engine's raw capacity. The older M1 / M4 figures there were taken through the
Ultralytics path, before these changes.

Parity and caveats
~~~~~~~~~~~~~~~~~~~

* **Detection parity** vs the ``.pt`` models is sub-pixel for matched boxes, with confidence
  within the expected FP16 tolerance (< 0.01). The handful of unmatched detections are borderline
  boxes the rounding nudges across the confidence threshold — the benchmark gates matches by
  centre distance so these show honestly as unmatched counts rather than inflating the worst-case
  pixel delta.
* **ANE engagement is not guaranteed.** The speedup proves the model is Neural-Engine *eligible*
  (FP16, static shapes), not that the ANE is actually carrying the load. Confirm by watching
  Activity Monitor's *Neural Engine* column during a run — 0% means it fell back to GPU/CPU
  (re-check that FP16 and the static input size survived export).
* **Re-export after changing the slice size.** ``imgsz`` is baked into the bundle at export time;
  if a config's ``slice_width`` changes, rebuild with ``scoutbot export-coreml --force`` so the
  fixed input matches the tiles.
* **Torch / coremltools version pairing.** The export and inference paths have been
  validated with Torch 2.13.0 and the locked ``coremltools`` version listed in ``uv.lock``.
  Future Torch or ``coremltools`` bumps should re-run ``scoutbot export-coreml --force`` and the
  Core ML benchmark before updating performance claims.
