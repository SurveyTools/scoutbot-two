# Tile Inference Throughput Implementation Plan (CUDA, MPS, Apple Silicon Core ML)

**Goal:** Make `scoutbot batch` / `batch-resumable` use the hardware a run has, whatever the
backend. Today every backend sends one 512 px tile per inference call, `batch` is always
single-process, and Core ML runs only on the Neural Engine. Fix that without changing the JSONL
result schema or the resume guarantees.

The faster settings must also suit smaller machines: an 8–16 GB laptop, a 6–8 GB GPU, or an HPC
job with a memory limit. Batch size and worker count therefore adapt to the memory, GPU memory and
CPU cores the run actually has, instead of assuming a 48 GB workstation or a 12 GB card.

**Architecture:** the work is ordered so the backend-agnostic levers come first and the
Apple-only work comes last. Each phase is separately reviewable and leaves the tree shippable:

| Phase | Lever | CUDA | MPS (`.pt`) | Core ML |
|---|---|---|---|---|
| 0 | Correct tile channel order; guard against silently dropped tiles | yes | yes | yes |
| 1 | `batch --processes N` (cross-image parallelism) | yes | yes | yes |
| 2 | Batched sliced prediction (within-image batching); resource-aware batch size and `--processes auto` | yes | yes | batching after Phase 3; resources yes |
| 3 | Scoutbot-owned Core ML runner with native compute units | no | no | yes |
| 4 | Per-worker settings (mixed ANE+GPU; mechanism also fits multi-GPU) | mechanism only | no | yes |
| 5 | Re-benchmark every backend and set defaults | yes | yes | yes |

Two changes from the first draft of this plan, and why:

- **Batched sliced prediction moved ahead of the Core ML work.** It is the only within-image
  speed-up, and the CUDA profile (below) suggests CUDA gains the most from it.
- **The Ultralytics compute-unit workaround was dropped.** The first draft swapped
  `yolo.predictor.model.backend.model` and then deleted that code a phase later. The Core ML runner
  sets compute units natively and also removes the Ultralytics per-tile overhead, so it replaces the
  workaround. The cost: mixed ANE+GPU runs arrive after Phase 3, not after Phase 2.

**Tech Stack:** Python 3.13, `multiprocessing` (forkserver), SAHI 0.11.36 (pinned exactly),
Ultralytics 8.4.90, coremltools 9.0, `uv`, pytest, Click, Sphinx.

## Evidence

### Apple Silicon (measured 2026-11-29, M5 Pro, 18 cores, 48 GB)

Workload: BB25 survey JPEGs, 9504×6336 px, 425 tiles of 512 px per image, `v3-coreml`.
Benchmark scripts were throwaway scratch code and are not part of this plan.

| Measurement | Result |
|---|---|
| Steady-state sequential pipeline | ~3.0 s/img: 2.27 s inference (5.3 ms/tile × 425) + 0.76 s SAHI decode/slice/merge |
| Raw `MLModel.predict`, single stream, ANE | ~3.0 ms/tile (so ~45% of in-pipeline inference time is Ultralytics per-tile overhead) |
| `scoutbot batch` (sequential), 24 images | 0.31 img/s |
| `batch-resumable --processes 4` (all ANE) | 0.69 img/s; per-worker inference time rises 2.3 → 4.0 s/img, so the ANE is saturated |
| `batch-resumable --processes 8` (all ANE) | 0.57 img/s (worse: ANE contention) |
| Raw tile throughput, 4 workers | ANE 397 tiles/s; GPU 391 tiles/s; **3 ANE + 3 GPU 705 tiles/s** |
| Real pipeline, 3 ANE + 3 GPU workers, 48 images (prototype) | **0.92 img/s** (3× the current `batch`) |
| GPU vs ANE detection parity, 24 images | 28/29 detections matched at IoU ≥ 0.9; max \|Δconf\| 0.007; the unmatched one sat at the 0.45 cut-off |

### CUDA (from `docs/performance.rst`, RTX 5070, 8000×5320 px, `v3`)

- Each `pipeline()` call is ~55% GPU inference and ~45% single-threaded SAHI CPU work. The GPU
  sat at ~30% use while one CPU core was pinned.
- `--processes` reached ~2× and plateaued around 8 processes. Threading gave only ~22%.
- Within-image batching has never been measured; `performance.rst` lists it as deferred.

### `v3-coreml` model spec (read 2026-12-01 from `~/.osw/models/yolov8-onecls.kaza.mlpackage`)

- `mlProgram`. One image input, `image`: 512×512, colour space RGB.
- One multi-array output, `var_1137`, shape `[1, 49, 5376]`: raw `4 + nc` rows by 5376 anchors
  (64² + 32² + 16² at stride 8/16/32). Metadata `args` says `nms: False`, `batch: 1`,
  `quantize: 16`, `dynamic: False`.
- Metadata carries `imgsz`, `stride` and `names`. `names` lists **45 classes** (index 0 is
  `detection`), so `nc` = 45 even for the one-class model. The runner must read `nc` from the
  output shape and the names from the metadata, not assume one class.
- The output name is auto-generated, so the runner reads input and output names from the spec.

### Root causes found in code

- SAHI 0.11.36 `get_sliced_prediction` hard-codes `num_batch = 1`, so
  `Yolov8DetectionModel.perform_inference` always receives one tile and `DETECTOR_BATCH_SIZE`
  has no effect, on every backend.
- Ultralytics' `CoreMLBackend` hard-codes `ComputeUnit.CPU_AND_NE` to avoid an MPSGraph crash
  seen on some macOS hosts. `CONFIGS[...]['compute_units_requested'] = 'all'` is therefore
  inaccurate today. `CPU_AND_GPU` and `ALL` ran without crashing on the M5 Pro.
- For an image-input (static) Core ML model, `CoreMLBackend.forward` runs only `im[0]`. A list
  of tiles passed to `model.predict()` on the Core ML path **silently drops** every tile but the
  first. SAHI sends one tile today, but any caller passing a list hits it now.
- **Channel order:** SAHI's own `UltralyticsDetectionModel.perform_inference` passes
  `image[:, :, ::-1]`, because Ultralytics treats numpy input as BGR and flips it to RGB.
  Scoutbot's override passes SAHI's RGB tiles straight through, so the model sees red and blue
  swapped. (Corrected 2026-12-01: not "always". The initial v3.0.0 read images with
  `cv2.imread`, which gives BGR, so it was correct; the swap began with `8ec0075` on 2026-05-08,
  when slicing moved to SAHI's PIL loader, and ships in 0.5.0.) On `scout.example.jpg`,
  channel-correct input gave **8 detections at ≥ 0.45 against 3 today**, with three new
  detections at 0.84. Every inference path goes through this method: `pipeline`, `batch`,
  `batch_resumable`, `_batch_mp`, `get_classes`, and both benchmarks.

### Throughput targets are hypotheses, not commitments

- **Core ML ceiling:** 705 tiles/s raw mixed throughput ÷ 425 tiles ≈ **1.66 img/s**, before
  any per-tile overhead. The prototype's 0.92 img/s is ~55% of that. The SAHI CPU work
  (0.76 s/img) runs in parallel across workers on 18 cores, so it sets per-image latency rather
  than aggregate throughput, unless the cores saturate. Reaching ~1.5 img/s needs the runner to
  approach raw `MLModel` speed, or the batch API to beat it. Phase 5 reports results against this
  ceiling.
- **CUDA:** no target. Phase 2 and Phase 5 measure it. Batching shrinks the GPU share, so
  the 45% CPU share becomes the limit and the best `--processes` value is likely to change.

## Global Constraints

- **Runner:** prefix every Python and tooling command with `uv run`. Run tests with
  `uv run --extra test pytest ...` unless the environment already has the `test` extra synced.
- **Git:** no `git add`, `git commit`, or other staging or commit commands. Each task ends at a
  **review checkpoint** with a suggested commit message, and the user commits. Work happens on
  branch `optim-silicon`.
- **TDD:** write the failing test first and run it red before implementing. The fast suite is
  `uv run --extra test pytest -m "not slow"`. Tests that need real models or hardware are marked
  `slow`, with `skipif(sys.platform != 'darwin')` or a `torch.cuda.is_available()` /
  `torch.backends.mps.is_available()` skip as needed. CUDA slow tests run in
  `.github/workflows/cuda.yml`.
- **Quality gates (before each review checkpoint):** `uv run ruff format --check .`,
  `uv run ruff check .`, `uv run mypy scoutbot`.
- **Output invariants:** the per-image JSONL schema (`filepath`, `wic`, `detections`,
  `timestamp`, `config`, optional `model`) and the `batch` JSON schema (`{filepath: {wic, loc}}`)
  stay unchanged. The `processes=1` paths keep today's behaviour except for the Phase 0 fix.
- **Adapt to resources, visibly:** defaults (batch size, and worker count under
  `--processes auto`) come from the probed memory, GPU memory and cores, using per-worker costs
  measured in Task 2.2. Explicit user values are honoured exactly, with a warning when they exceed
  the estimate; they are never quietly reduced. Every adaptation is logged and recorded in the run
  summary. Probes respect container and HPC limits (cgroup memory limit, CPU affinity), not just
  the host's totals.
- **Measure on the backend you claim for:** every performance claim or default comes from a run
  on that backend. No CUDA defaults are inferred from Apple numbers, or the reverse.
- **Defaults:** Core ML keeps today's compute units (ANE via `CPU_AND_NE`). Mixed ANE+GPU is
  opt-in, because the worker an image lands on is nondeterministic, so near-threshold detections
  can flicker between runs (fp16 jitter, |Δconf| ≤ ~0.01).
- **No silent fallbacks (P3):** if a requested compute unit or device can't be honoured, or an
  inference call returns a different number of results than tiles sent, raise with a clear
  message.
- **Model resolution:** use `scoutbot.model_store` / `scoutbot._resolve_model`. Add no new
  `loc.fetch` call sites.
- **Process start:** keep `multiprocessing.get_context('forkserver')`, and never call
  `set_start_method`. Create every shared primitive (`Value`, `Pool`) from the **same** context
  object. forkserver was confirmed working on darwin with Core ML: 24/24 and 48/48 images, 0
  errors. **Exception (found 2026-12-01):** MPS cannot run in forkserver children (Metal
  fails with "Unable to reach MTLCompilerService" even with nothing preloaded), so
  `_batch_mp.start_method_for` uses `spawn` for MPS devices.
- **SAHI pin:** `sahi==0.11.36` stays exact. Any SAHI bump must pass the Phase 2 equivalence
  suite first.

---

## Phase 0: Correctness (prerequisite for all parity work)

### Task 0.1: Feed BGR to Ultralytics, matching SAHI's contract

**Files:**
- Modify: `scoutbot/tile_batched/main.py` (`perform_inference`)
- Test: `tests/test_tile_batched.py`

- [ ] **Step 1: Failing test.** In the style of `TestPerformInferenceConfKwarg`, build a
  `MagicMock(spec=Yolov8DetectionModel)` and pass an RGB tile with distinct channel values. Then
  assert that `model.predict` received the channel-reversed array, for both `_coreml=False` and
  `_coreml=True`.

  ```python
  def test_predict_receives_bgr_tiles(self):
      tile = np.zeros((512, 512, 3), dtype=np.uint8)
      tile[..., 0], tile[..., 1], tile[..., 2] = 10, 20, 30  # R, G, B
      ...
      Yolov8DetectionModel.perform_inference(instance, [tile])
      sent = instance.model.predict.call_args.kwargs['source'][0]
      assert tuple(sent[0, 0]) == (30, 20, 10)
  ```
- [ ] **Step 2:** run it red.
- [ ] **Step 3: Implement.** Reverse the channels once per tile, before the predict loop, with
  a WHY comment: Ultralytics treats numpy input as BGR, and SAHI hands over RGB.
- [ ] **Step 4:** run the fast suite green, plus the quality gates.

### Task 0.2: Raise when inference returns fewer results than tiles

**Files:**
- Modify: `scoutbot/tile_batched/main.py` (`perform_inference`)
- Test: `tests/test_tile_batched.py`

The Ultralytics Core ML path silently drops every tile but the first in a list. Phase 2 starts
sending lists, so this must raise before that lands.

- [ ] **Step 1: Failing test:** a mocked `model.predict` returns one result for three tiles, and
  `perform_inference` raises `RuntimeError` naming both counts.
- [ ] **Step 2:** run red. **Step 3:** after the predict loop, check
  `len(all_preds) == len(images)` and raise otherwise, with a WHY comment citing the Core ML
  `im[0]` behaviour. **Step 4:** run green, plus the quality gates.

### Task 0.3: Validate the accuracy change before accepting it (decision gate)

This task produces evidence, not code. The fix changes detection output, so the user must
accept it explicitly.

- [ ] **Pre-fix cross-backend baseline:** before applying Task 0.1, diff `v3` (`.pt`) against
  `v3-coreml` on the same images. This records any existing `.pt`/Core ML discrepancy, so the
  fix can't hide or be blamed for one.
- [ ] Run `batch-resumable` before the fix (`git stash` the Task 0.1 change, or use `main`) and
  after it, over one BB25 transect folder and `~/.osw/examples/scout.example.jpg`. Use `v3`,
  `v3-coreml` and **`v3-cls`** at the default threshold. Swapped channels may affect species
  classification more than single-class detection.
- [ ] Report per-image detection-count deltas, confidence distributions, and for `v3-cls`, label
  changes.
- [ ] Render a sample of the gained and lost detections with `tools/visualise.py` for the user
  to review by eye.
- [ ] If `SCOUTBOT_TEST_CORPUS` baselines exist, record that they need re-freezing
  (`tests/test_corpus_regression.py` will flag the drift by design). Note that existing CUDA
  survey outputs were produced with swapped channels.
- [ ] **Gate:** the user confirms that the new detections are real animals before any parity
  work uses the fixed path as its reference.

**Review checkpoint:** suggested commit message: `Fix tile channel order passed to Ultralytics
(RGB tiles were inferred as BGR); raise on dropped tiles`.

---

## Phase 1: `--processes` for `batch` (all backends)

### Task 1.1: `scoutbot.batch(processes=N)`

**Files:**
- Modify: `scoutbot/__init__.py` (`batch`)
- Test: `tests/test_batch.py`

**Design:** `processes=1` keeps the current loop. For `processes > 1`:
1. Clamp the count with `_batch_mp._effective_processes`.
2. Resolve the model once in the parent, with the same code as `batch_resumable`'s
   multiprocess branch.
3. Build `submit` with `_batch_mp.make_mp_submit` and consume `submit(unique_filepaths)` inside
   `contextlib.closing(...)`. An exception in the consumer then closes the generator at once,
   which exits the `with ctx.Pool(...)` block and terminates the workers, instead of waiting for
   garbage collection.
4. Results arrive in completion order, so collect them into a dict keyed by filepath. Then emit
   `wic_list` / `detects_list` in **input order**, including any duplicate paths. `batch()`
   already returns full lists, so the dict adds no new memory concern.
5. The first error record raises `RuntimeError(f'Failed to process {filepath}: {error}')`,
   keeping `batch()`'s existing raise-on-failure contract.

A tqdm bar advances per completed image. Emit the `batch` observer event in both modes.

- [ ] **Step 1: Failing tests** (monkeypatch `scoutbot._batch_mp.make_mp_submit` to return a fake
  generator, and `model_store.fetch` to return a dummy path):
  - out-of-order completion is returned in input order
  - duplicate input paths each get a result, and each unique path is submitted once
  - an error record raises `RuntimeError` naming the file, **and the fake generator's `close()`
    has run** (record `GeneratorExit` in the fake)
  - `processes=0` raises `ValueError`
  - when forkserver is unavailable (monkeypatched `get_all_start_methods`), the call falls back
    to the sequential path with a warning
- [ ] **Step 2:** run red. **Step 3:** implement. **Step 4:** run green, plus the quality gates.

### Task 1.2: CLI `scoutbot batch --processes N`

**Files:**
- Modify: `scoutbot/scoutbot.py` (`batch` command), `scoutbot/_batch_mp.py` (warning text)
- Test: `tests/test_cli.py`

- [ ] Failing test, mirroring `test_batch_resumable_cli_passes_processes_and_summary_json`:
  `batch --processes 4` forwards `processes=4`, and `--processes 0` is rejected by
  `click.IntRange(min=1)`.
- [ ] Implement. Reword the help text from "(Linux/CUDA)" to name Linux and macOS (CUDA, MPS and
  Core ML), keeping the note that each worker loads its own model copy. Reword the
  `_effective_processes` warning ("Linux/CUDA-first") to say forkserver platforms (Linux, macOS).

### Task 1.3: Multiprocess end-to-end and teardown tests

**Files:**
- Test: `tests/test_batch_mp.py`; modify `.github/workflows/cuda.yml`

- [ ] Add a `slow`, darwin-only sibling of `test_mp_submit_end_to_end_over_examples` that runs
  `make_mp_submit` with `v3-coreml` and `processes=2` over a real image. Skip if the image is a
  Git LFS pointer or the model is absent. Assert no error records and a well-formed record shape.
- [ ] Add a `slow` teardown test: start `submit` with `processes=2`, take one result, close the
  generator, then assert that no child processes of the test process remain
  (`multiprocessing.active_children()` is empty after a short join).
- [ ] Add a `scoutbot batch --processes 2` smoke step to `cuda.yml`, next to the existing
  `batch-resumable --processes 2` smoke.

**Review checkpoint:** suggested commit message: `Add --processes to batch; validate forkserver
multiprocess mode on macOS and CUDA`.

---

## Phase 2: Batched sliced prediction (within-image, all `.pt` backends)

### Task 2.1: `sliced_predict`

**Files:**
- Create: `scoutbot/tile_batched/sliced.py`
- Modify: `scoutbot/__init__.py` (`pipeline` calls `sliced_predict` instead of `sahi.predict.get_sliced_prediction`)
- Test: `tests/test_sliced.py`

**Design:** `sliced_predict(image, detection_model, *, slice_height, slice_width,
overlap_height_ratio, overlap_width_ratio, perform_standard_pred, postprocess_class_agnostic,
batch_size)` mirrors SAHI 0.11.36's `get_sliced_prediction` semantics for the arguments
scoutbot uses:
- `slice_image`, including its `read_image_as_pil` EXIF transpose
- the `GREEDYNMM` / `IOS` / `0.5` postprocess. **No** switch to `NMS` below
  `LOW_MODEL_CONFIDENCE`: that switch lives in SAHI's `predict()` CLI function
  (`predict.py:514`), not in `get_sliced_prediction`, so adding it would break parity.
- `perform_standard_pred`
- `merge_buffer_length=None`

It reuses SAHI's own slice geometry, conversion and merge functions, and replaces only the
one-tile-at-a-time loop.

**Memory** (corrected 2026-12-01 against SAHI 0.11.36 source): `slice_image` stores numpy
*views* into the decoded image, so it does not copy tiles up front. The per-tile copy happens
later, in `get_prediction` (`read_image_as_pil` + `np.ascontiguousarray`), one tile at a time.
`sliced_predict` keeps tiles as views and lets each chunk be copied only as it is inferred, so
the extra memory per image grows with `batch_size`, not with the tile count. The equivalence
suite proves the boxes and the output are identical.

It sends tiles in chunks of `batch_size`:
1. `detection_model.perform_inference(list_of_tiles)`
2. `detection_model.convert_original_predictions(shift_amount=[...], full_shape=[...])`. SAHI's
   Ultralytics model already accepts per-image `shift_amount_list` and `full_shape_list`.
3. `get_shifted_object_prediction()` on each prediction, then the postprocess.

**Core ML stays at batch size 1** in this phase (`sliced_predict` passes `batch_size=1` when
`detection_model._coreml` is true). Batching through Ultralytics would hit the `im[0]` drop. Task
0.2's guard turns any mistake here into an error, not lost tiles. Phase 3 lifts this.

**Letterbox caveat for `.pt`:** Ultralytics letterboxes a batch of same-size tiles exactly as it
does one tile. A batch with mixed shapes is padded to a square instead, which changes boxes
slightly. In practice one image's tiles always share a shape: SAHI shifts edge tiles inward, and
when the image is smaller than a slice it clips *every* tile to the image. `sliced_predict`
therefore raises if shapes ever differ (a SAHI change) rather than grouping by shape.

- [ ] **Step 1: Failing equivalence test (no model):** a small fake `DetectionModel` subclass
  emits deterministic boxes per tile, keyed by tile content. Assert that
  `sliced_predict(batch_size=7)` produces exactly the same object predictions as SAHI's
  `get_sliced_prediction` for:
  - boxes that straddle tile overlaps
  - `perform_standard_pred=True`
  - a below-0.1 confidence threshold (still `GREEDYNMM`, as SAHI does)
  - an image with zero detections
  - an image smaller than one slice (shape grouping)
  - a non-square image whose tile count isn't a multiple of `batch_size`
  - the tile boxes from `get_slice_bboxes` match the ones from `slice_image`, and no more than
    `batch_size` tiles exist as separate arrays at once (count copies via a spy on the crop
    helper)
- [ ] **Step 2:** run red. **Step 3:** implement. **Step 4:** run green, plus the quality gates.
- [ ] **Step 5 (slow) real-image parity:** compare `pipeline()` before and after for `v3` on CPU,
  on MPS (darwin), and on CUDA (`cuda.yml`), plus `v3-coreml` at batch size 1 on darwin. Require
  the same detection count, every detection matched at IoU ≥ 0.9, and |Δconf| ≤ 0.01.

### Task 2.2: Measure throughput and per-worker memory cost

`DETECTOR_BATCH_SIZE` (default 128) takes effect for the first time here. A CUDA user running
`--processes 8` would suddenly send 128 tiles per call per worker. That could exhaust a 12 GB
card, and certainly a 6 GB one, a failure mode that doesn't exist today. Task 2.3 needs measured
memory costs to choose safe values, so this task records them alongside throughput.

- [ ] On the RTX 5070 machine (CUDA) and the M5 Pro (MPS and Core ML), measure over the benchmark
  image set for batch sizes {1, 8, 16, 32, 64, 128} × processes {1, 2, 4, 8}:
  - throughput (img/s)
  - peak resident memory (RSS) per worker (`psutil`), split into a fixed per-worker cost (model
    loaded, no image) and a per-image working set
  - on CUDA, peak GPU memory per worker (`torch.cuda.max_memory_allocated`), split into fixed
    and per-tile-in-batch costs

  Extend `benchmarks/benchmark_concurrency.py` with `--batch-size` and memory columns rather than
  writing scratch code.
- [ ] Use at least two image sizes (BB25 9504×6336 and Matetsi 8000×5320), so the per-image
  working set can be expressed per megapixel, not as one constant.
- [ ] Record the costs as a small per-backend table in code (`scoutbot/_resources.py`, Task 2.3),
  with the measurement date and hardware in a comment.
- [ ] Record whether the best `--processes` value moved on CUDA. If the CPU share now dominates,
  note JPEG decode prefetch as the next CUDA lever (see Out of scope).

### Task 2.3: Resource probe and planner

**Files:**
- Create: `scoutbot/_resources.py`
- Modify: `scoutbot/tile_batched/main.py` (default batch size), `scoutbot/__init__.py` (`batch`, `batch_resumable`), `scoutbot/scoutbot.py` (`--processes auto`), `scoutbot/_observability.py` (summary), `pyproject.toml` (declare `psutil`, today only an Ultralytics dependency)
- Test: `tests/test_resources.py`, `tests/test_batch.py`, `tests/test_cli.py`

**Design:**

`probe(device) -> Resources` reports what this run can actually use:
- **Memory:** the smaller of `psutil.virtual_memory().available` and, on Linux, the cgroup
  limit minus current usage (`/sys/fs/cgroup/memory.max` for cgroup v2,
  `memory.limit_in_bytes` for v1). Slurm and containers set the cgroup limit, while `psutil`
  reports the whole node's memory.
- **Cores:** `os.process_cpu_count()`, which respects the CPU affinity Slurm sets.
- **CUDA free memory:** `torch.cuda.mem_get_info(device)`, queried in a short-lived child process
  from the same forkserver context, so the parent never holds a CUDA context (and its memory) for
  the whole run.
- **Apple Silicon:** GPU and ANE share system memory, so the memory figure covers them; there is no
  separate GPU budget.

`plan(resources, backend, image_megapixels, requested_processes, requested_batch_size)` returns
the chosen `processes` and `batch_size`, plus the reasons. `image_megapixels` comes from the
first image's header (`PIL.Image.open` reads the size without decoding). The planner:
- keeps ~20% headroom on memory and GPU memory (a constant, documented)
- **batch size, when not set explicitly:** the largest measured-good value from Task 2.2 that
  fits the per-worker GPU memory budget (CUDA) or memory budget (MPS, Core ML, CPU). This replaces
  the fixed 128 and becomes the default on every backend.
- **`--processes auto`:** the smallest of the memory cap (fixed worker cost + per-image working
  set + batch cost, per worker), the GPU memory cap on CUDA, cores − 1, and the per-backend
  accelerator cap measured in Task 2.2 (more workers stopped helping beyond it). Phase 4 adds the
  Core ML cap (ANE saturation; higher for `mixed`).
- **explicit `--processes N` or `DETECTOR_BATCH_SIZE`:** used exactly. If the estimate says they
  won't fit, log a warning naming the estimate and the probed resources, and continue.
- never goes below 1 process or a batch size of 1. If even that doesn't fit, it warns that the
  run is likely to swap, and continues; a hard refusal would block small machines that run fine
  today.

`--processes` stays `1` by default, so `processes=1` paths keep today's behaviour; `auto` is
opt-in. The run summary gains a `resources` block: the probed values, the chosen values, the
reasons, and the change in swap use over the run (`psutil.swap_memory()` at start and end). The
swap figure shows when an estimate was too optimistic.

- [ ] **Step 1: Failing tests** (pure functions; fake `Resources`, no hardware):
  - an 8 GB machine gets fewer `auto` workers and a smaller batch size than a 48 GB machine
  - a cgroup limit below host memory wins (fake `/sys/fs/cgroup/memory.max` via `tmp_path`;
    covers v1, v2 and `max` = unlimited)
  - a 6 GB GPU gets a smaller CUDA batch size than a 12 GB one
  - CPU affinity caps `auto` below the host's core count
  - an explicit `processes` or `batch_size` above the estimate is kept, with a warning
  - the floor case (nothing fits) returns 1 / 1 with a warning
  - `batch --processes auto` and `batch-resumable --processes auto` reach the planner; `0` is
    still rejected
  - the summary carries the `resources` block, including the swap delta
- [ ] **Step 2:** run red. **Step 3:** implement. **Step 4:** run green, plus the quality gates.

### Task 2.4: Recover from GPU out-of-memory by shrinking the batch

The estimates can be wrong: other programs use GPU memory, and a 6 GB laptop GPU is also driving
the display. Batched and unbatched results are identical (Task 2.1), so shrinking the batch costs
speed, not correctness.

**Files:**
- Modify: `scoutbot/tile_batched/main.py` (`perform_inference`)
- Test: `tests/test_tile_batched.py`

**Design:** on `torch.cuda.OutOfMemoryError`, or an MPS out-of-memory `RuntimeError`, halve the
worker's batch size, free cached memory (`torch.cuda.empty_cache()` /
`torch.mps.empty_cache()`), and retry the same chunk. The worker keeps the smaller batch size for
the rest of the run. Halving is deliberate: it is simple, settles within a few steps (128 → 1
in at most seven), and is easy to reason about from the warnings. Each step down logs a warning
and emits a `batch_size_reduced` event, which the run summary counts per worker. The event
records the old and new batch size, so finer adaptation can later be tuned from real runs (see
Out of scope). If a batch size of 1 still fails, re-raise the original error.
Other exceptions are never caught here.

- [ ] **Step 1: Failing tests** (mocked `model.predict` raising an out-of-memory error for chunks
  larger than 16):
  - inference completes and returns one result per tile, in order
  - the batch size settles at 16 and stays there for the next call
  - an event is emitted for each step down
  - a failure at batch size 1 re-raises the original error
  - a non-memory `RuntimeError` is not caught
- [ ] **Step 2:** run red. **Step 3:** implement. **Step 4:** run green, plus the quality gates.

**Review checkpoint:** suggested commit message: `Batch tiles through sliced prediction; adapt
batch size and worker count to available memory`.

---

## Phase 3: Scoutbot-owned Core ML runner (Apple Silicon)

### Task 3.1: Spike: does the Core ML batch API beat a loop on this model?

The model was exported with a static batch of 1. coremltools' batch API
(`model.predict([dict, ...])`) accepts a list for such models, but whether it is faster than a
Python loop is unmeasured.

- [ ] On 425 real tiles, on the ANE and on the GPU, time a loop of single `predict` calls against
  one batch-API call. Record tiles/s.
- [ ] **Decision:** if the batch API is not faster, the runner loops internally. It still removes
  the Ultralytics per-tile overhead (~45%). Whether to re-export with a dynamic or larger batch
  stays out of scope here (see Out of scope).

### Task 3.2: `CoreMLTileRunner`

**Files:**
- Create: `scoutbot/tile_batched/coreml_runner.py`
- Modify: `scoutbot/tile_batched/main.py` (Core ML branches of `load_model` / `perform_inference`), `scoutbot/model_store.py` (`CONFIGS`)
- Test: `tests/test_coreml_runner.py`, `tests/test_tile_batched.py`

**Design:** `CoreMLTileRunner(model_path, compute_units=None, conf=..., iou=0.7, max_det=300)`
owns `ct.models.MLModel(path, compute_units=...)`. From the spec it reads:
- the image input name and size
- the single multi-array output name; raise if there is not exactly one, or if its shape is not
  `[1, 4+nc, A]`
- `names` from metadata; raise if `len(names)` differs from `nc` in the output shape
- `nms` from the metadata `args`; raise if it is true, because NMS is already built into the
  model and running Ultralytics' NMS on its output would corrupt boxes

Accepted `compute_units` values are `'cpu_and_ne'`, `'cpu_and_gpu'`, `'all'` and
`'cpu_only'`; `None` means `cpu_and_ne`, today's behaviour. An unknown value raises
`ValueError`. Passing `compute_units` with a `.pt` model raises `ValueError`, so a no-op is never
silent.

`predict(tiles: list[np.ndarray]) -> list[torch.Tensor]` takes RGB `uint8` HWC tiles and returns
one `(n, 6)` tensor of `[x1, y1, x2, y2, conf, cls]` per tile:
1. Pad any tile smaller than `imgsz` at the bottom and right with value 114.
2. Convert each tile to a PIL RGB image. The model's input colour space is RGB, so this path needs
   **no** channel flip. It takes SAHI's RGB tiles directly, unlike the Ultralytics path fixed in
   Phase 0.
3. Run inference with the batch API or a loop, per Task 3.1.
4. Stack the raw outputs into `(N, 4+nc, A)` and run
   `ultralytics.utils.nms.non_max_suppression(pred, conf, iou, max_det=max_det)` once for all
   tiles, with the same `agnostic` and `classes` arguments Ultralytics' `predict()` uses by
   default. That reuses Ultralytics' NMS for parity instead of reimplementing it.
5. Clip the boxes to the unpadded tile extent.

`Yolov8DetectionModel` uses the runner for `.mlpackage` models. It:
- sets `category_mapping` from the runner's `names` (SAHI needs this)
- sets `_original_predictions` from `runner.predict`
- reports the requested unit in `compute_units_requested` on `perform_inference` events

`sliced_predict` drops the Core ML batch-size-1 pin from Phase 2.
`CONFIGS['v3-coreml' | 'v3-cls-coreml']['compute_units_requested']` changes from `'all'` to
`'cpu_and_ne'`, so the metadata matches what runs.

- [ ] **Step 1: Failing tests** (mocked `MLModel` with a synthetic spec and raw outputs; mock
  `coremltools` with `patch.dict(sys.modules, ...)`, as `TestCoremlInputSize` does):
  - **output count equals input count for N > 1.** This guards against the Ultralytics `im[0]`
    drop.
  - input and output names come from the spec (use a non-`var_1137` name in the fixture)
  - a spec with two outputs, a `names`/`nc` mismatch, or `nms: True` raises
  - a box decoded from a known synthetic anchor lands at the expected xyxy
  - `conf` filtering applies
  - a small tile is padded and its boxes clipped
  - each `compute_units` value maps to the matching `ct.ComputeUnit` member; unknown values
    and `.pt` + `compute_units` raise `ValueError`
  - the inference event carries the requested unit
- [ ] **Step 2:** run red. **Step 3:** implement. **Step 4:** run green, plus the quality gates.
- [ ] **Step 5 (slow, darwin):** load `v3-coreml` with `'cpu_and_gpu'` and assert that the runner's
  `MLModel` reports `ComputeUnit.CPU_AND_GPU`.
- [ ] **Step 6 (slow, darwin) parity gate:** on `scout.example.jpg` and three BB25 images,
  compare the runner path with the Phase 0-fixed Ultralytics path, both run one tile at a time,
  then the runner batched against the runner unbatched. Require the same detection count, every
  detection matched at IoU ≥ 0.9, and |Δconf| ≤ 0.01.

**Review checkpoint:** suggested commit message: `Run Core ML tiles through a scoutbot-owned
runner with native compute units`.

---

## Phase 4: Per-worker settings and the public surface

### Task 4.1: Per-worker overrides in the multiprocess submitter

**Files:**
- Modify: `scoutbot/_batch_mp.py` (`make_mp_submit`, `_mp_init`), `scoutbot/_observability.py`
- Test: `tests/test_batch_mp.py`

**Design:** `make_mp_submit(..., worker_overrides: list[dict] | None = None)`. Each dict holds
model keyword arguments for one worker slot, such as `{'compute_units': 'cpu_and_gpu'}`. The
mechanism also fits `{'device': 'cuda:1'}` for multi-GPU nodes, though only compute units are
exposed in this plan.
- The Pool initializer receives the same `initargs` in every worker, so create a
  `ctx.Value('i', 0)` **from the same `ctx` that builds the Pool**, inside `submit`, and pass it
  in.
- Each `_mp_init` increments the counter under the Value's lock and applies
  `worker_overrides[idx % len(worker_overrides)]`.
- Store the applied overrides in `_WORKER` and stamp them on every event the worker emits, as
  `worker_pid` is today.

- [ ] Failing tests: call `_mp_init` directly with a fake counter and a patched
  `Yolov8DetectionModel`. Assert that successive inits cycle through the overrides, that `None`
  passes no extra arguments, and that `submit` creates the `Value` and `Pool` from one context
  (patch `get_context` and assert both calls hit the same object).
- [ ] Implement. `build_batch_summary` adds `per_worker_overrides` (pid → overrides) when present.

### Task 4.2: Public and CLI surface

**Files:**
- Modify: `scoutbot/__init__.py` (`pipeline`, `batch`, `batch_resumable`), `scoutbot/scoutbot.py`
- Test: `tests/test_batch.py`, `tests/test_cli.py`

**Design:** a CLI option `--compute-units [ane|gpu|all|cpu|mixed]` on `pipeline`, `batch` and
`batch-resumable`, mapping to `compute_units=` in the Python API. `mixed` expands to
`worker_overrides=[{'compute_units': 'cpu_and_ne'}, {'compute_units': 'cpu_and_gpu'}]` and
needs `--processes ≥ 2`. Usage errors:
- any `--compute-units` value with a non-Core ML config
- `mixed` with `--processes 1`

With no option, behaviour is unchanged.

`--processes auto` on a Core ML config also applies the measured accelerator cap: ANE saturation
(~4 workers on the M5 Pro) for `ane`, and the combined cap for `mixed`. On a 16 GB Mac, the
memory cap from Task 2.3 will usually be lower than either.

- [ ] Failing tests for forwarding, `mixed` expansion, both usage errors, and `auto` respecting
  the Core ML cap and the memory cap. Then implement.

**Review checkpoint:** suggested commit message: `Add Core ML compute-unit control and mixed
ANE+GPU multiprocess workers`.

---

## Phase 5: Re-benchmark every backend and set defaults

- [ ] **Core ML (M5 Pro, 48-image BB25 set):** sequential; `--processes N` (ANE);
  `--processes N --compute-units mixed`; runner batch sizes 16/32/64/128. Report img/s against
  the ~1.66 img/s raw ceiling.
- [ ] **MPS (M5 Pro):** `v3` with the Phase 2 defaults at the best `--processes`, so macOS users
  without Core ML exports get a recommendation.
- [ ] **CUDA (RTX 5070):** confirm the Phase 2 defaults over a larger survey sample, and compare
  against the ~2× `--processes 8` baseline.
- [ ] **Constrained memory:** run `--processes auto` over the same images with limited memory, and
  confirm there is no swapping (`psutil.swap_memory()` before and after) and no out-of-memory
  failures:
  - Linux: an 8 GB cgroup (`systemd-run --scope -p MemoryMax=8G ...`, or a Slurm job with
    `--mem=8G`)
  - CUDA: a smaller card if one is available; otherwise check with a `torch.cuda.set_per_process_memory_fraction`
    limit that Task 2.4's back-off engages and the run completes
  - macOS: a 16 GB Mac if one is available. macOS can't cap a process group's memory, so
    otherwise record the planner's choices for a faked 16 GB probe and flag it as unverified on
    hardware.
- [ ] Add the Core ML runner's per-worker memory to the cost table from Task 2.2, and set the
  Core ML default batch size from the data (keep `DETECTOR_BATCH_SIZE` as the override).
- [ ] Record all results in `docs/performance.rst`.

**Review checkpoint:** suggested commit message: `Re-benchmark tile throughput on CUDA, MPS and
Core ML; set defaults`.

---

## Final task: Documentation pass

Review each doc against the change set, and update it or record why no update is needed:

- `CHANGELOG.rst`:
  - the channel-order fix: a user-visible change in detection output **on every backend**,
    with a note to re-freeze corpus baselines and that earlier survey outputs used swapped
    channels
  - the dropped-tile guard
  - `batch --processes`
  - batched tile inference, `DETECTOR_BATCH_SIZE` now taking effect, and the memory-based
    default replacing the fixed 128
  - `--processes auto`, and batch-size reduction after GPU out-of-memory
  - `psutil` declared as a direct dependency
  - `--compute-units`
- `docs/usage.rst`: `batch --processes`, `--processes auto`, `--compute-units mixed`, the
  nondeterminism caveat for mixed units, recommended settings for CUDA, MPS and Core ML, and
  guidance for small machines (8–16 GB, small GPUs, HPC jobs).
- `docs/configuration.rst`:
  - the parallel-execution wording (Linux and macOS, not only "Linux/CUDA-first")
  - compute-unit values
  - `DETECTOR_BATCH_SIZE` semantics, the memory-based default, and the memory trade-off with
    `--processes`
  - what the resource probe reads (available memory, cgroup limit, CPU affinity, free GPU
    memory), the headroom it keeps, and how to read the summary's `resources` block
  - `YOLO_AUTOINSTALL=false`, which stops Ultralytics' failing `pip` retry on every model load
    (it runs fine on numpy 2.5.1)
- `docs/coreml.rst`:
  - compute units are now honoured
  - the GPU path and the MPSGraph-crash caveat on other hosts (a worker death is fail-fast in
    multiprocess mode)
  - the runner architecture and the model-spec contract it checks (one raw output, `nms: False`)
  - `compute_units_requested` is now accurate
- `docs/performance.rst`: the M5 Pro and CUDA measurements; within-image batching moves from
  "deferred" to measured; the bottleneck explanation (serial orchestration, ANE saturation, CPU
  share after batching on CUDA); how to read `per_worker_overrides`.
- `docs/roadmap.rst`:
  - "Linux / CUDA multiprocess batch mode": within-image batching done; per-GPU `processes`
    guidance from Phase 2/5 data
  - "macOS parallel execution": forkserver works on darwin and was measured, so replace the
    spawn-spike framing
  - adaptive batch sizing beyond halving, and making `--processes auto` the default (both
    follow-ups)
  - follow-ups from Out of scope
- `docs/development.rst`: the darwin-only and CUDA slow tests, the `cuda.yml` additions, how to
  run them, and how to re-measure the per-worker cost table in `scoutbot/_resources.py`.
- `docs/installation.rst`: minimum memory guidance for each backend, from the Task 2.2 cost table.
- `docs/security.rst`: confirm whether declaring `psutil` directly needs a note in the
  dependency posture.
- `docs/cli.rst` / `docs/api.rst`: generated, so confirm the new options render.
- `README.md`: update only if a quick-start command changes.

**Review checkpoint:** suggested commit message: `Document tile throughput options and
measurements across backends`.

---

## Out of scope

- **CUDA cost measurement (deferred 2026-12-01).** `scoutbot/_resources.py` has no `cuda` entry,
  so CUDA keeps SAHI's one tile per call and `--processes auto` gives one worker until the Task 2.2
  sweep is run on the RTX 5070 (and the CUDA rows of Task 2.1 Step 5 and Phase 5). Explicit
  `--processes N` and `DETECTOR_BATCH_SIZE` work on CUDA meanwhile. Plain CPU runs are likewise
  unmeasured.
- JPEG decode prefetch or threaded image loading. On the M5 Pro, decode is ~0.19 s/img and slicing
  ~0.04 s. On CUDA the CPU share is ~45% and grows after batching, so this is the most likely next
  CUDA lever; revisit with Task 2.2's data.
- FP16 inference on CUDA (`half=True`). Likely faster, but it changes results slightly, like the
  ANE, so it needs its own parity gate.
- TensorRT export, the CUDA counterpart of the Core ML runner.
- Re-exporting the Core ML model with a dynamic or larger batch (only if Task 3.1 shows the
  batch-1 model limits throughput).
- A multi-GPU CLI option (`--devices cuda:0,cuda:1`). Phase 4's `worker_overrides` supports it;
  add it when multi-GPU hardware is in use.
- Mixing `.pt` MPS workers with Core ML ANE workers (Core ML on the GPU is likely faster than
  PyTorch MPS; unmeasured), Windows parallel execution, and `compute_units_actual` (still not
  exposed by coremltools).
- Changing the default Core ML compute units, or enabling mixed units by default.
- Making `--processes auto` the default. Revisit after Phase 5 shows it behaves on small
  machines; until then the default stays `1`, matching today.
- Adjusting the worker count during a run (starting or stopping workers as memory pressure
  changes). The plan adapts before the run starts and, on GPU out-of-memory, shrinks the batch
  inside a worker.
- Finer batch-size adaptation than halving, to use more of the hardware. Halving can overshoot:
  a batch of 96 might fit, but 128 → 64 leaves it unused. Options to evaluate:
  - smaller steps (for example, down by 25%)
  - sizing the next batch from the free GPU memory reported at the failure
  - stepping back up after a period without errors, to recover from a one-off spike caused by
    another program

  Use the `batch_size_reduced` events from real runs to choose. Record this in
  `docs/roadmap.rst` during the documentation pass.
- Resolving the Ultralytics `numpy<=2.3.5` requirement conflict (documented only; tracked in the
  roadmap dependency policy).
- The `device` field reading `cuda:0` in Core ML run summaries (a cosmetic label; the CLI default
  leaks through).
- The 45-entry `names` list on the one-class model. The runner handles it by reading `nc` from the
  output shape; whether the export or the training config should change is a model question.
- Any change to the JSONL or `batch` JSON result schemas.

## Risks

- **Phase 0 changes results on every backend:** gated on the user's review of visualised
  detections, including `v3-cls` label changes (Task 0.3). Existing CUDA survey outputs were
  produced with swapped channels.
- **Running out of memory on small machines once batching takes effect (Phase 2):** the default
  batch size and `auto` worker count come from measured per-worker costs and the probed resources
  (Tasks 2.2–2.3), and GPU out-of-memory shrinks the batch instead of failing (Task 2.4).
- **Wrong memory estimates:** the cost table is measured on two machines and two image sizes. On
  other hardware the estimate may be off, so the planner keeps headroom, the summary records what
  it chose and why, and Phase 5 checks it under real memory limits. On macOS, where swapping
  slows a run rather than failing it, the summary's swap delta shows when the estimate was too
  optimistic.
- **Parity drift from the batched loop (Phase 2):** gated by the synthetic equivalence suite
  (including zero-detection, sub-slice and uneven-chunk cases) and real-image parity on CPU, MPS,
  CUDA and Core ML. SAHI stays pinned exactly; a bump must pass the suite.
- **Core ML output contract (Phase 3):** the runner checks the spec (one raw output,
  `nms: False`, `names` matching `nc`) and raises rather than decoding an unexpected layout.
- **MPSGraph crash with GPU compute units on other macOS hosts:** the crash is a process abort,
  so it can't be caught in-process. GPU units are opt-in, and in multiprocess mode a dead worker
  triggers the existing fail-fast and resume path.
- **Leaked workers on error (Phase 1):** `batch()` closes the submit generator explicitly, and a
  slow test checks that no child processes remain.
- **Throughput targets:** stated as hypotheses against a measured ceiling, not as acceptance
  criteria.
