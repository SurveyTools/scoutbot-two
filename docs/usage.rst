Usage
=====

Scoutbot can be run from the command line or imported as a Python package. Commands accept the
same model configs documented in :doc:`configuration`.

Single image
------------

Run one image and print JSON to stdout:

.. code-block:: bash

   uv run scoutbot pipeline /path/to/image.jpg --config v3 --device mps

Save JSON to a file:

.. code-block:: bash

   uv run scoutbot pipeline /path/to/image.jpg --config v3-cls --output results.json

Use ``--model NAME`` to select a model by registry name instead of a config alias. This
requires the model to already be in the local registry (run ``scoutbot fetch`` once first):

.. code-block:: bash

   uv run scoutbot fetch --config v3             # register on first use
   uv run scoutbot pipeline /path/to/image.jpg --model scoutbot-v3 --device mps

Batch
-----

Process multiple images and print JSON to stdout:

.. code-block:: bash

   uv run scoutbot batch --config v3 --device mps images/*.jpg

Save batch output:

.. code-block:: bash

   uv run scoutbot batch --config v3 --device mps --output results.json images/*.jpg

Use ``--no-progress`` for quiet batch runs in scripts:

.. code-block:: bash

   uv run scoutbot batch --config v3-coreml --no-progress images/*.jpg

``batch`` also accepts ``--processes`` and ``--compute-units``; see `Faster runs: workers, batch
size and compute units`_. Its output is in input order whatever the number of workers.

Resumable batch
---------------

For large surveys, write each image result incrementally to JSONL. Re-running the same command
skips completed images and resumes the remaining work:

.. code-block:: bash

   uv run scoutbot batch-resumable --output survey.jsonl --config v3 --device mps images/*.jpg

Each JSONL line contains one image result, including a ``model`` provenance block with the
registry name, MD5, framework, and the effective SAHI parameters used for that run:

.. code-block:: json

   {
     "filepath": "/path/to/img.jpg",
     "wic": 0.832,
     "detections": [],
     "timestamp": "2026-05-09T12:00:00Z",
     "config": "v3",
     "model": {
       "name": "scoutbot-v3",
       "file": "yolov8-onecls.kaza.20260729.pt",
       "md5": "c4954cd3957b286913c886c4219cd6c5",
       "framework": "yolov8",
       "run_config": {
         "confidence_threshold": 0.45,
         "slice_height": 512,
         "slice_width": 512,
         "overlap_height_ratio": 0.25,
         "overlap_width_ratio": 0.25,
         "perform_standard_pred": false,
         "postprocess_class_agnostic": true
       }
     }
   }

Faster runs: workers, batch size and compute units
--------------------------------------------------

Two settings decide speed, on both ``batch`` and ``batch-resumable``:

* **Tiles per model call (batch size).** Each image is cut into overlapping 512 px tiles (425 for
  a 60 MP survey frame), and tiles are sent to the model in batches. You normally don't set this:
  it is chosen from the memory available and measured costs for each backend (8 for MPS, 32 for
  Core ML on a typical Mac). ``DETECTOR_BATCH_SIZE`` overrides it (see :doc:`configuration`).
  Batching never changes the detections.
* **Worker processes (``--processes``).** ``--processes N`` processes N images at once, each
  worker with its own copy of the model. ``--processes auto`` chooses N, and the batch size,
  from the memory, GPU memory and CPU cores this run can use, stopping where more workers
  stopped helping on that backend. The default is ``1``.

.. code-block:: bash

   uv run scoutbot batch-resumable --output survey.jsonl --config v3-coreml \
     --processes auto images/*.jpg

Recommended settings
~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1

   * - Hardware
     - Use
     - Measured
   * - Apple Silicon
     - ``--config v3-coreml --processes auto`` (or ``v3-cls-coreml``)
     - 0.87 img/s on an M5 Pro, 2.5x the single-process run
   * - Apple Silicon, fastest
     - add ``--compute-units mixed`` (see below)
     - 1.27 img/s on an M5 Pro
   * - Apple Silicon without Core ML exports
     - ``--config v3 --device mps --processes auto``
     - 0.32 img/s on an M5 Pro; about four times slower than Core ML
   * - NVIDIA GPU (CUDA)
     - ``--processes N``; ``auto`` picks one worker until CUDA costs are measured
     - ~2x at ``--processes 8`` on an RTX 5070 (before batching)

See :doc:`performance` for the measurements.

Small machines and HPC jobs
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``--processes auto`` sizes the run to what it can actually use: the available memory, the
container or Slurm memory limit (cgroup), the CPUs it may run on, and free CUDA memory. It keeps
20% spare. On an 8-16 GB laptop or a job with ``--mem=8G`` it picks fewer workers and smaller
batches. If even one worker won't fit, it warns that the run is likely to swap, and continues.

* On an 8 GB Mac, use a Core ML config: an MPS worker needs about 2.9 GB for a 60 MP image.
* An explicit ``--processes N`` or ``DETECTOR_BATCH_SIZE`` is used exactly as given; the planner
  only warns if the estimate says it won't fit.
* If a GPU runs out of memory mid-run (another program, a display on a laptop GPU), the worker
  halves its batch and retries instead of failing.
* The run summary's ``resources`` block (``--summary-json``) records what was probed, what was
  chosen and why, and the change in swap use. Growing swap means the run needed more memory than
  estimated; set ``--processes`` lower.

Core ML compute units
~~~~~~~~~~~~~~~~~~~~~~~

Core ML configs run on the Neural Engine by default. ``--compute-units`` chooses where:
``ane`` (Neural Engine, the default), ``gpu``, ``all``, ``cpu``, or, for ``batch`` and
``batch-resumable``, ``mixed``. ``mixed`` alternates workers between the Neural Engine and the
GPU, using both at once; it needs ``--processes 2`` or more (or ``auto``).

.. code-block:: bash

   uv run scoutbot batch-resumable --output survey.jsonl --config v3-coreml \
     --processes auto --compute-units mixed images/*.jpg

.. warning::

   ``mixed`` runs are not exactly repeatable. Which worker an image lands on varies between
   runs, and the Neural Engine and GPU round differently. A detection close to the confidence
   threshold can appear in one run and not another, and a box can change size when a borderline
   neighbouring box is merged in. On 37 survey images, 269 of 273 detections matched a Neural
   Engine-only run. Use the default when runs must be repeatable.

``--compute-units`` is refused for ``.pt`` configs, and ``mixed`` is refused with
``--processes 1`` or when ``auto`` can only fit one worker.

How multiprocess runs behave
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Multiprocess mode runs on Linux and macOS. On platforms without the ``forkserver`` start method
-- notably Windows -- ``--processes`` logs a warning and falls back to the sequential path
instead of failing, so a caller that always sets it (such as Habitat Hub) still runs.

``batch-resumable`` writes results to the JSONL file in **completion order**, not input order;
resume matches on the ``filepath`` field, so completion order does not affect correctness. Sort
the output file by ``filepath`` afterwards if a consumer needs input order.

If a worker process is lost or stops responding, the run aborts (fail-fast) rather than silently
dropping results. Everything already written to the JSONL file stays valid and durable, so
re-running the exact same command resumes from where it left off, processing only the remaining
images:

.. code-block:: bash

   uv run scoutbot batch-resumable --output survey.jsonl --config v3 --device cuda:0 \
     --processes 8 images/*.jpg

Pass ``--summary-json PATH`` to also write a machine-readable run summary (throughput, per-worker
image counts, phase timing totals, and the ``resources`` block) alongside the JSONL output. This is
written for both the sequential and multiprocess paths:

.. code-block:: bash

   uv run scoutbot batch-resumable --output survey.jsonl --config v3 --device cuda:0 \
     --processes 8 --summary-json survey-summary.json images/*.jpg

See :doc:`performance` for how to interpret the summary fields.

Other commands
--------------

.. code-block:: bash

   uv run scoutbot fetch --config v3            # download model
   uv run scoutbot get_classes --config v3-cls  # list species labels
   uv run scoutbot export-coreml                # export Core ML bundles
   uv run scoutbot example                      # run on a built-in test image

**Registry commands**

List all models in the local registry:

.. code-block:: bash

   uv run scoutbot models

Print the full registry entry for a specific model as JSON:

.. code-block:: bash

   uv run scoutbot models info scoutbot-v3

Register a local model file (for custom or community models not in the built-in catalog):

.. code-block:: bash

   uv run scoutbot register \
     --name my-custom-model \
     --path /path/to/model.pt \
     --arch yolov8 \
     --description "Fine-tuned on XYZ dataset" \
     --threshold 0.4 \
     --slice-height 512 \
     --slice-width 512 \
     --overlap 0.25

Once registered, pass the model name to ``--model`` on any inference command instead of ``--config``.

Python API
----------

.. code-block:: python

   import scoutbot

   # Single image
   wic_score, detections = scoutbot.pipeline('/path/to/image.jpg', config='v3')

   # Batch (reuses a loaded model)
   wic_list, detects_list = scoutbot.batch(
       filepaths,
       config='v3',
       backend_device='mps',
   )

   # Resumable batch writes JSONL incrementally
   summary = scoutbot.batch_resumable(
       filepaths=filepaths,
       output_path='survey.jsonl',
       config='v3',
       backend_device='mps',
   )

   # Multiprocess resumable batch: each worker process loads its own model
   # copy; results land in completion order.
   summary = scoutbot.batch_resumable(
       filepaths=filepaths,
       output_path='survey.jsonl',
       config='v3',
       backend_device='cuda:0',
       processes=8,
       summary_json='survey-summary.json',
   )

   # Size workers and batch to this machine; Neural Engine + GPU on a Mac
   wic_list, detects_list = scoutbot.batch(
       filepaths,
       config='v3-coreml',
       processes='auto',
       compute_units='mixed',
   )

   # Download a model and list supported classes
   model_path = scoutbot.fetch(config='v3')
   classes = scoutbot.get_classes(config='v3-cls')

Output schema
-------------

The CLI returns image paths mapped to a ``wic`` score and a ``loc`` detection list:

.. code-block:: json

   {
     "/path/to/image.jpg": {
       "wic": 0.832,
       "loc": [
         {"l": "elephant", "c": 0.832, "x": 4596, "y": 2322, "w": 77, "h": 148}
       ]
     }
   }

The Python ``pipeline()`` function returns ``(wic_score, detections)`` for one image. Each
detection is a dictionary:

.. code-block:: python

   {
       'l': 'elephant',  # label
       'c': 0.832,       # confidence, 0-1
       'x': 4596,        # top-left x coordinate in source-image pixels
       'y': 2322,        # top-left y coordinate in source-image pixels
       'w': 77,          # bounding-box width in pixels
       'h': 148,         # bounding-box height in pixels
   }

The ``wic`` score is the maximum detection confidence for the image, or ``0.0`` when there are no
detections.

Review notes
------------

Bounding boxes use source-image pixel coordinates. ``x`` and ``y`` are the top-left corner;
``w`` and ``h`` are width and height in pixels. Map detections back to source imagery using the
image path keys in JSON output or the ``filepath`` field/order in JSONL output.

Confidence ``c`` and the ``--loc-thresh`` command-line option control which detections are
returned. Reviewers should pay special attention to:

* detections close to the confidence threshold
* duplicate or merged boxes near tile boundaries
* class-label uncertainty when using multi-class configs

Visualisation
-------------

A standalone visualisation tool is provided in ``tools/visualise.py``. It renders
bounding boxes and confidence scores from Scoutbot JSON output onto the source image.
By default it hands the result to the OS default handler for the file URI (Preview on
macOS, ``xdg-open`` on Linux); use ``--output`` with ``--no-display`` to save without
opening anything.

.. code-block:: bash

   uv run python tools/visualise.py IMAGE.jpg DETECTIONS.json
   uv run python tools/visualise.py IMAGE.jpg DETECTIONS.json --threshold 0.5
   uv run python tools/visualise.py IMAGE.jpg DETECTIONS.json --output annotated.jpg --no-display

When the JSON file contains multiple image entries (e.g. from ``scoutbot batch``
output), specify which image to display with ``--image-key``:

.. code-block:: bash

   uv run python tools/visualise.py IMAGE.jpg batch_results.json --image-key /path/to/image.jpg

Pass ``--help`` for the full option list.
