Configuration
=============

Configuration controls model selection, device selection, thresholds, and tile batching.

Model configs
-------------

.. list-table::
   :header-rows: 1

   * - Config
     - Backend
     - Description
   * - ``v3``
     - PyTorch / Ultralytics
     - Single-class detector
   * - ``v3-cls``
     - PyTorch / Ultralytics
     - Multi-class species detector
   * - ``v3-coreml``
     - Core ML
     - Local Core ML export of ``v3`` for macOS
   * - ``v3-cls-coreml``
     - Core ML
     - Local Core ML export of ``v3-cls`` for macOS

Select a config with ``--config``:

.. code-block:: bash

   uv run scoutbot pipeline image.jpg --config v3-cls

Or set ``LOC_CONFIG`` / ``CONFIG`` for API calls that use the default config:

.. code-block:: bash

   export LOC_CONFIG=v3-coreml

Environment variables
---------------------

.. list-table::
   :header-rows: 1

   * - Variable
     - Default
     - Effect
   * - ``SCOUTBOT_DEVICE``
     - ``cuda:0``
     - Inference device for PyTorch configs. Accepted CLI values are ``cuda:0``, ``cuda``,
       ``mps``, and ``cpu``.
   * - ``LOC_CONFIG`` / ``CONFIG``
     - ``v3``
     - Default model config. ``LOC_CONFIG`` is checked first; ``CONFIG`` is used as a fallback.
   * - ``DETECTOR_BATCH_SIZE``
     - unset (planned)
     - Tiles sent to the model in one call, on every backend. Unset, the batch size is planned
       from the memory available and measured per-backend costs (see `Batch size and workers`_).
       Set it to override; the value is used exactly, with a warning if the estimate says it won't
       fit. Must be a positive integer.
   * - ``YOLO_AUTOINSTALL``
     - ``true`` (Ultralytics)
     - Set to ``false`` to stop Ultralytics trying to ``pip install`` missing optional packages
       at model load, or ``pi-heif`` when an image fails to open. The attempts fail inside a
       ``uv`` environment and only add delay and noise; Scoutbot runs without them.
   * - ``VERBOSE``
     - unset
     - Enable debug logging when set to any value.
   * - ``SCOUTBOT_MP_RESULT_TIMEOUT``
     - ``600``
     - Per-result deadline in seconds for ``batch_resumable(processes=N)`` /
       ``--processes N`` when ``N`` > 1 (``batch`` too). A worker that does not return a result within
       this many seconds is treated as dead, which aborts the run fail-fast (see
       `Parallel execution`_). Re-running the same command resumes the remaining work.
   * - ``OSW_HOME``
     - ``~/.osw``
     - Shared Overhead Survey Workflow toolchain directory. The model registry and per-tool
       registry paths default to sub-directories under it.
   * - ``OSW_REGISTRY_PATH``
     - ``$OSW_HOME/model-registry.json``
     - Full path to the OSW Model Registry file. Overrides ``OSW_HOME`` for the registry location.
   * - ``OSW_MODELS_DIR``
     - ``$OSW_HOME/models``
     - Directory holding the downloaded model files and on-demand Core ML exports. Overrides
       ``OSW_HOME`` for the models location.

Device guidance
---------------

Use ``cuda`` or ``cuda:0`` for NVIDIA GPUs, ``mps`` for PyTorch acceleration on Apple Silicon,
and ``cpu`` for portable CPU inference. Core ML configs are macOS-only and run through Scoutbot's
own Core ML runner; ``--device`` does not apply to them. Choose Core ML hardware with
``--compute-units`` instead:

.. list-table::
   :header-rows: 1

   * - ``--compute-units``
     - API value
     - Runs on
   * - ``ane`` (default)
     - ``cpu_and_ne``
     - Neural Engine, CPU for unsupported layers
   * - ``gpu``
     - ``cpu_and_gpu``
     - GPU
   * - ``all``
     - ``all``
     - Core ML's choice of Neural Engine, GPU or CPU
   * - ``cpu``
     - ``cpu_only``
     - CPU only
   * - ``mixed`` (``batch``, ``batch-resumable``)
     - ``mixed``
     - Workers alternate Neural Engine / GPU; needs 2+ processes

``--compute-units`` is refused for ``.pt`` configs. ``mixed`` results can differ slightly between
runs; see :doc:`usage`.

Parallel execution
-------------------

``batch`` and ``batch_resumable`` accept ``processes=N`` (CLI: ``--processes N``) to process
images across ``N`` worker processes on a single machine instead of the default sequential loop
(``processes=1``), or ``processes='auto'`` (``--processes auto``) to size ``N`` to the machine.
Multiprocess mode runs on Linux and macOS (CUDA, MPS and Core ML). Workers start with the
``forkserver`` method, except workers that use Metal -- MPS, and Core ML on the GPU (``gpu``,
``all``, ``mixed``) -- which start with ``spawn``, because Metal fails in forked processes. On
platforms that do not provide a ``forkserver`` start method -- notably Windows, which offers only
``spawn`` -- ``processes=N`` is not honored: scoutbot logs a warning and runs the sequential path
instead of failing. This keeps callers that always pass ``N`` (e.g. Habitat Hub) working without a
platform check of their own.

Each worker process loads its own copy of the model, so ``N`` copies must all fit at once: in GPU
memory on CUDA, and in system memory on Apple Silicon, where the GPU and Neural Engine share it.
As a data point, the ``v3`` model uses roughly 1-2 GB of VRAM per copy on CUDA, so around 8
copies share a 12 GB GPU comfortably. ``--processes auto`` does this sizing for you; see `Batch
size and workers`_.

Batch size and workers
----------------------

When ``DETECTOR_BATCH_SIZE`` is unset, or ``--processes auto`` is used, Scoutbot probes what the
run can use and plans from costs measured per backend (``scoutbot/_resources.py``):

* **Memory**: the smaller of the memory available now and, on Linux, the room left under this
  process's cgroup memory limit, which is how containers and Slurm jobs (``--mem``) limit memory.
  The tightest limit on the path from the process's own cgroup up to the root wins.
* **Cores**: the CPUs this process may run on (``os.process_cpu_count()``), which respects
  Slurm and ``taskset`` CPU affinity.
* **GPU memory** (CUDA): free memory on the device, queried in a short-lived child process so the
  parent never holds a CUDA context. That child needs the ``forkserver`` start method, so on
  platforms without it (Windows) free GPU memory is not probed and the plan has no GPU budget;
  ``sources`` records ``unavailable (no forkserver)``.

The planner keeps 20% of memory and GPU memory spare. Under ``auto`` it aims for
``min(cores - 1, the backend's measured worker cap)`` workers, gives each the largest batch size
that measurably helped on that backend and fits its share of memory, and drops a worker only
when even batch size 1 would not fit. The measured caps on an M5 Pro are Core ML 3 (Neural Engine
or GPU), Core ML mixed 4, and MPS 2. CUDA and plain CPU have no measured costs yet: they keep one
tile per call and ``auto`` picks one worker, unless set explicitly.

Batch size and workers trade off: each worker holds its own model and batch, so a larger batch
leaves room for fewer workers. Explicit ``--processes N`` and ``DETECTOR_BATCH_SIZE`` are always
used as given; the planner logs a warning, and continues, when its estimate says they won't fit.
If a GPU runs out of memory anyway, the worker halves its batch size and retries.

Every choice is logged and recorded in the run summary's ``resources`` block
(``--summary-json``):

``probed``
   ``memory_bytes``, ``cores``, ``gpu_free_bytes`` and ``sources`` (``cgroup`` or ``psutil`` for
   memory).
``plan``
   ``processes``, ``batch_size``, the cost-table ``backend``, the estimated memory, the
   ``reasons`` for each choice and any ``warnings``.
``swap_used_delta_bytes``
   How much more swap was in use at the end than at the start. A clear increase means the
   estimate was too optimistic for this machine; lower ``--processes``.

The summary's ``batch_size_reductions`` counts out-of-memory halvings per worker.

Thresholds and slicing
----------------------

``--loc-thresh`` is an integer percentage from 0 to 100. The CLI converts it to the detector
confidence threshold used by the pipeline. The default is ``45``.

All current configs use 512×512 slices with 25% overlap in both dimensions. SAHI merges
detections across slice boundaries with class-agnostic NMS.

Cache location
--------------

Models are cached in the OSW models directory — ``OSW_MODELS_DIR`` (default ``~/.osw/models/``,
under ``OSW_HOME``; see `Environment variables`_). On Windows this resolves under the user's home
directory, for example ``C:\Users\<user>\.osw\models\``.

PyTorch ``.pt`` models are downloaded and verified with MD5 sidecars. Core ML ``.mlpackage``
bundles are exported locally from the verified source ``.pt`` model and cached in the same
directory.

Model download sources
----------------------

Scoutbot tries download sources in order and uses the first that succeeds.
The built-in order is:

1. **Google Cloud Storage** (``storage.googleapis.com/osw-public-models``) — primary
2. **Azure Blob Storage** (``scoutmodels.blob.core.windows.net``) — fallback

If GCS is unreachable or resets the connection mid-transfer, the download automatically retries
from Azure with no user action required. A warning is logged for each skipped source. Once any
source delivers the file and the local MD5 is verified against the value pinned in ``CONFIGS``, the
model is registered in the local registry and subsequent runs resolve from cache with no network
access.

See :doc:`models` for the full URL listing per model.
