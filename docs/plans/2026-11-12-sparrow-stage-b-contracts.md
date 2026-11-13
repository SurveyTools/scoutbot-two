# SPARROW Investigation Stage B Implementation Plan

> **For agentic workers:** Use superpowers:executing-plans for inline execution.
> Checkboxes track execution, not planning. The user handles staging/commits.
> Stop at each task's review checkpoint; do not advance without review.

**Date:** 2026-11-12
**Status:** Tasks 1–4 closed 2026-11-12 within the bounded DMD-only investigation. Low-floor contract failed; paired comparison blocked; adoption gate not passed. Evidence frozen/verified; Stage B backup unverified and workstation-only. Stage C unstarted.
**Goal:** Establish the prepared DMD/SPARROW route's execution, box-coordinate,
failure-accounting and proposed outer-tiling contracts on a small frozen fixture set.
**Architecture:** Standalone private investigation harness; read frozen Stage A,
copy its verified DMD package into a new evidence root, and reuse the existing
CPU interpreter without installing into it. No Scoutbot backend/registry changes.
**Tech Stack:** SPARROW 0.1.32, ORT 1.25.1, Python 3.11.15; existing project Python
for Pillow fixture preparation and pytest, always `uv run --no-sync`.
**Spec:** [Investigation design](../specs/2026-11-11-sparrow-backend-investigation-design.md),
§4 Stage B and Appendix A; [completed Stage A](../specs/2026-11-11-sparrow-backend-investigation-design.md#7-stage-a-findings--2026-11-12).

## Scope and decisions

Follow the Stage A handoff: DMD alone on the prepared macOS CPU runtime. A native
RF-DETR environment is still unavailable; building it here would expand this
stage into Stage C setup. Native-model numerical comparison and native tiling
equivalence therefore remain explicitly **untested** in this first Stage B pass.
Production worker/CLI integration belongs to Stage D and a later ownership decision.

Available local hardware (user-reported): Apple Silicon M4 with 48 GB unified
memory and MPS access. This does not yet establish RF-DETR 1.11.2 compatibility
or usable throughput. Native-environment preparation should start in a separate
locked environment with CPU, unoptimized FP32 and batch size one; time a public
fixture before committing to tiled runs. MPS is an optional, separately recorded
acceleration probe after compatibility and numerical behavior are checked. Do
not silently switch the CPU baseline to MPS. This native setup remains a Stage C
prerequisite, outside Stage B's existing allocation; no Linux/CUDA host is needed
to attempt the initial CPU reference.

Exercise both the unmodified single-image package and an experimental, externally
managed tile route. Synthetic box oracles validate coordinate/merge code; real
inference demonstrates execution and observed behavior. Neither establishes
animal detection quality, zero-shot transfer, native parity or production support.
Point-model semantics remain unsupported/unexercised in this DMD-only stage.

Initial allocation: **one focused day**, approximately 90/90/150/90 minutes for
Tasks 1–4, plus review. Frame selection assumes the held dataset is accessible;
geometry reconstruction, native environment setup and label production are outside
that allocation. Timeouts/CPU cost yield explicit untested/blocked work, not upgrades
to a different model/provider or an unbounded benchmark.
Closing evidence uses one checksum manifest and one closing receipt, rather than
repeating Stage A's archive/transfer routine. Backup/transfer time is additional.

## Global constraints

- Externally reproducible work must stand on synthetic fixtures or public data
  with established reuse/redistribution rights. Matetsi is an optional internal
  validation lane, never a dependency of published tests, benchmarks, examples,
  upstream reproductions or reproducibility claims. Sanitization alone does not
  grant permission to share Matetsi derivatives or outputs.
- Planning authorizes no inference. Execution needs user review of this plan.
- Never modify frozen `2026-11-11-stage-a-r1`, its inventory/report/manifests,
  supplied model package, or the Stage A receipts. Its inventory SHA-256 is
  `d0451a35f78e1763b53c2abe7d1f9fcb3de05c70f428acffca6757183c0c3b9e`.
  Consult the later completion receipt, not its historical pending-storage flag.
- No changes to Scoutbot code, `.venv`, dependency files, registry, default caches,
  upstream checkouts or the Stage A environment. No new weights/dependencies by
  default. Missing runtime/tooling is a setup blocker for review.
- Set `SPARROW_ENGINE_MODEL_DIR` to the **Stage B copy** for every engine command;
  pass the same model root explicitly. Set `UV_CACHE_DIR` inside Stage B and
  `PYTHONDONTWRITEBYTECODE=1` when using the existing Stage A interpreter. Never
  invoke its mutating collectors or pre-freeze audit again.
- Explicit model `DroneMegaDetector`, `device="cpu"`, one active engine process,
  sequential files/tiles, explicit threshold and `max_detections=None`.
  `None` does not remove the graph's declared top-300 cap.
- Preserve raw results before conversion/filtering/global merge. Never substitute
  `BBox.to_pixels()` integer rounding for original normalized floating geometry.
- The package's `no_checksum` remains a finding. Independently recheck archive/
  provenance/file hashes; do not add checksum fields to the manifest or silently
  follow the wheel's different default zoo record.
- Matetsi and all derived images/results/mappings stay private. Retain original
  full-frame bytes for Stage C; private EXIF may be retained for orientation tests.
  Public summaries contain no source paths, filenames, GPS, imagery or detections.
  No upload or remote transfer is automatic.
- Prior Scoutbot detections are selection hints, never truth. A zero-count record
  does not prove an empty scene. No independent animal labels are required here.
- Requested/selected device and registered providers are recorded separately from
  measured execution evidence. Provider availability alone is not an actual-provider claim.

## Files and evidence interfaces

During execution create a fresh `notes/sparrow-investigation/<date>-stage-b/`
root, called `<B>` below; fail if it exists. `<A>` denotes frozen Stage A.
Only this plan and a sanitized findings subsection of the existing spec are tracked edits.
Use `SCOUTBOT_A_ROOT` and `SCOUTBOT_B_ROOT` for those roots in commands. Each
executable private script takes the Stage B root as its single argument and
reads the inventory/fixture files there; `geometry.py` is an import-only helper.

| Path beneath `<B>` | Responsibility |
| --- | --- |
| `inventory.json`, `fixtures.json` | Local `format_version: 1`, input identities, source provenance/permissions, runtime/configs, fixture roles and unknowns; no new canonical schema |
| `models/DroneMegaDetector/` | Unmodified verified copy of Stage A package |
| `fixtures/originals/`, `fixtures/derived/`, `fixtures/synthetic/` | Opaque IDs; originals, separately hashed transformations and generated controls |
| `private-source-map.json` | Full source-relative paths and any foreign JSONL root mapping; never published |
| `scripts/{prepare_fixtures,geometry,inspect_graph,probe_engine,analyse,verify}.py` | Small throwaway fixture, arithmetic, inspection, inference and reporting helpers |
| `tests/test_geometry.py`, `tests/test_accounting.py` | Independent known-answer checks for arithmetic/merge and request accounting |
| `raw/`, `normalized/`, `tiles/`, `checks/` | Unrounded engine records, conversions, tile origins/transforms, commands/logs/hashes/tests |
| `contract-report.md`, `capabilities.json` | Evidence-linked capability verdicts and Stage C/D handoff |

`fixtures.json` records per fixture: opaque ID, relative path/SHA-256, role,
stored dimensions, EXIF orientation, expected upright dimensions, original/derivative
link and transform, camera side/flight selection coverage privately, angle/mask
tier and source/uncertainty, empty-scene review status, and unknown reasons.

Raw records contain request ID/path, model/runtime/config identity, returned path,
`image_size`, model ID, timing and every label/ID/confidence/normalized box.
Record model type from the manifest as provenance: the pinned Python binding
does not expose `DetectResult.model_type` as a readable attribute.
Reconciled requests are exactly one of `success_nonempty`, `success_empty`,
`failed`, or `untested`; a setup/call failure is not an empty result.
`capabilities.json` uses `verified`, `failed`, `unsupported`, or `untested`, with
evidence references and the inference/synthetic/source-inspection scope of each claim.

## Review focus

1. EXIF 90-degree rotations/non-square frames: preserve the observed engine frame
   and explicit transforms; never normalize with guessed width/height.
2. Missing/corrupt/duplicate-basename inputs: every requested ID must reconcile;
   shorter result lists and warnings are not silent success.
3. Edge tiles and dense/overlapping boxes: offsets, last-row/column coverage,
   clipping and global merging must have independent synthetic expected answers.
4. Empty/control imagery and old model counts: distinguish model-empty from
   reviewed scene-empty; synthetic objects need not be detected by DMD.
5. Runtime/package/CPU budgets: no silent version/provider/config substitution,
   fake native parity, inferred actual provider, or incomplete tiled frame called complete.

---

## Task 1: Freeze fixtures and confirm the prepared lane

**Files:** Create `<B>` inventory/fixtures/private mapping/model copy and
`scripts/prepare_fixtures.py`; record preflight checks.
**Interfaces:** Consumes Stage A inventory plus external completion receipt;
produces immutable fixture IDs/bytes/transforms and explicit runtime/model paths.

- [x] Record execution approval and this plan/spec digests. Verify Stage A inventory,
  portable file hashes and completion receipt. Capture current project dependency,
  package, registry/cache and upstream states for the closing comparison.
  Set `SCOUTBOT_A_ROOT="$PWD/notes/sparrow-investigation/2026-11-11-stage-a"` and
  choose a fresh dated `SCOUTBOT_B_ROOT` under the same parent. Use plain `mkdir`
  for the new run root; never overwrite a previous run. Before any Python/uv command,
  export `UV_CACHE_DIR="$SCOUTBOT_B_ROOT/checks/uv-cache"` and
  `PYTHONDONTWRITEBYTECODE=1`; create the private checks/cache directories first.
- [x] Record the supplied Matetsi root, optional detection JSONL/source-root prefix
  and mount/orientation records privately. The held-data note permits internal
  work; document use scope. If location/access is unavailable, mark real-frame
  coverage blocked and do not claim full Stage B completion from synthetic controls.
  The temporary source is recorded in ignored `notes/sparrow-investigation/stage-b-inputs.md`.
  Copy only the selected subset to `<B>/fixtures/originals/` on local storage,
  verify source/copy hashes and ensure later probes need no mounted source.
  Matetsi provides **no nadir stratum**; keep any public nadir controls separate.
- [x] Select **at most six** full frames before looking at DMD output: aim for both
  camera sides across the three documented flights, with sparse/dense/empty hints
  from an existing index if supplied. Exact filenames need not be public. A genuine
  empty control needs visual confirmation; otherwise keep that requirement untested.
  Missing strata are recorded, not replaced with a broader survey sweep.
  Day 1 flight 1's `Left_examples`/`Right_examples` contain curated copies, not
  independent acquisition groups. Hash candidate files before finalizing selection;
  deduplicate identical bytes across examples/main folders and preserve aliases
  privately so copies cannot inflate fixture or group coverage.
- [x] Keep a separately runnable distributable fixture lane. Synthetic controls
  support geometry/accounting claims only. Before claiming externally reproducible
  real-image inference or tiling findings, identify public fixtures, record their
  source/licence and run the relevant probes on them. If none are ready, mark
  those findings internal-only and the public inference reproduction untested;
  public fixture sourcing is a prerequisite, not presumed within this allocation.
- [x] Reuse the corpus builder's full-relative-suffix mapping rule if using JSONL:
  explicit foreign prefix, no traversal, exact existing target. Do not import/run
  `tools/build_test_corpus.py`: it initializes Scoutbot and freezes v3 baselines.
  Basename lookup is forbidden because Matetsi names collide across flights/sides.
- [x] Copy selected original files unchanged to opaque private IDs, hash them, and
  record metadata. Create asymmetric landscape/portrait synthetic PNG/JPEG controls,
  EXIF orientations 1/6/8, seam/corner and close-neighbor geometry oracles,
  blank/sub-tile images and deliberately corrupt/missing
  inputs. Derivatives/crops get their own hashes/transforms, never overwrite originals.
  Run fixture preparation with the existing project interpreter:
  `uv run --no-sync python "$SCOUTBOT_B_ROOT/scripts/prepare_fixtures.py" "$SCOUTBOT_B_ROOT"`.
- [x] Assign geometry tiers: measured, documented-mount/orientation approximate,
  or unavailable. Only justified tiers receive masks/crops. Record unknown local
  GSD/attitude and regional breakdown untested where needed; no reconstruction.
  Start with source `images/matetsi_all_images_with_agl.csv` and the linked-events
  CSV (discover and record its exact path privately). Preserve their hashes,
  frame-join provenance and missing/ambiguous matches. Both contain GPS and stay
  private. AGL/GPS alone do not establish camera attitude or justify depth masks.
- [x] Copy DMD package; compare every file to Stage A hashes. Confirm the prepared
  Python/SPARROW/ORT identity; record existing project Pillow/pytest versions without
  syncing. Keep the graph-verifier `no_checksum` distinct from independent hashes.
  Before importing the reused runtime, verify installed files against frozen
  `runtime/*-RECORD.txt` hashed entries (including sizes and URL-safe base64
  digest decoding), and native-library sizes/SHA-256 against `runtime/inspection.json`.
  Record unhashed entries and coverage gaps; these checks do not fingerprint the
  whole interpreter or dependencies without frozen RECORDs. Missing/mismatched
  covered files block reuse; do not repair the frozen environment in place.

**Expected/review:** fixed private fixture manifest, exact model/runtime selection,
explicit gaps and geometry tiers. No prediction yet. Suggested commit message:
`Record Stage B fixture and runtime contract inputs`.

## Task 2: Prove the geometry and request-accounting helpers

**Files:** `<B>/scripts/geometry.py`, `tests/test_geometry.py`, `tests/test_accounting.py`.
**Interfaces:** Consumes fixture dimensions/transforms; produces these private helpers:

- `tile_grid(width: int, height: int, size: int = 1280, overlap: int = 100)` returns
  ordered `(x, y, actual_width, actual_height)` integer tuples, row-major.
- `lift_box(box_xyxy_normalized, tile_xywh, full_wh)` accepts float/int tuples and
  returns a dict with `global_xyxy_px` and `global_xyxy_normalized` float lists.
  Use continuous image-edge coordinates `[0,W] × [0,H]`, without integer rounding.
- `orient_point(point, stored_wh, orientation, inverse=False)` handles continuous
  edges for EXIF 1/6/8; `stored_wh` always denotes the original stored dimensions.
- `merge_boxes(records: list[dict], iou: float = .5)` returns retained candidate
  records. Each has fixture/tile ID, within-tile index, label ID, confidence and
  `global_xyxy_px`; preserve links to every original candidate.
- `reconcile(requests, returned, call_error)` accepts lists of request/result dicts
  and a nullable call-error dict, and returns `{outcomes: [...], call_error: ...}`
  with one outcome per request ID and the original error retained at call scope. Requests
  have unique IDs and exact full paths. Reject duplicate full request paths and
  unexpected/duplicate returned paths; distinct paths sharing a basename are valid.
  Missing mixed-batch results are failed with `no_result_returned`, not an invented
  per-file exception. Setup failures remain separate from file outcomes.

No Scoutbot or engine import occurs in pure tests.

- [x] Write and run failing known-answer tests before the helpers. Include:

  | Test | Independent expected answer |
  | --- | --- |
  | `test_non_square_pixel_roundtrip` | On `(4000,2000)`, box `(.1,.2,.3,.6)` gives pixel corners `(400,400,1200,1200)` and returns to its input |
  | `test_tile_offset_not_normalized_offset` | Full `(4000,3000)`, tile `(1180,700,1280,1280)`, same box gives global pixel corners `(1308,956,1564,1468)` |
  | `test_subtile_and_edge_coverage` | For length 2500, origins are `[0,1180,1220]`; smaller-than-tile starts at zero with actual dimensions; full coverage and no duplicate origins |
  | `test_invalid_grid_dimensions` | Nonpositive width/height/size or overlap outside `[0,size)` raises `ValueError` rather than generating missing/infinite tiles |
  | `test_corner_and_invalid_values` | Edge/corner coordinates preserved; nonfinite/reversed/zero-area boxes fail explicitly; out-of-range values remain visible before any declared clipping |
  | `test_orientation_edge_transform` | Orientation 6 maps continuous edges `(x,y)` to `(H-y,x)` and swaps width/height; inverse maps corners back without pixel-center off-by-one assumptions |
  | `test_class_aware_merge` | Same-class IoU .9 keeps higher score; IoU .3 keeps both; different-class IoU .9 keeps both; deterministic ties |
  | `test_accounting_empty_failure_and_missing` | One valid zero-detection response is `success_empty`; missing response under mixed failure is `failed`; no duplicate basename collapse |

- [x] Use a declared experimental edge-aligned grid: stride 1180, include origin
  zero and final `max(length-size,0)`, unique/sorted origins in each direction.
  Deduplicate coincident origins. This follows the reference's stated edge policy;
  exact versioned Supervision grid/operator equivalence is still untested.
  Class-aware NMS suppresses IoU **greater than** .5; stable ties sort by score,
  label ID, tile ID and within-tile index. Record these choices for Stage C.
- [x] Implement the minimal helpers and rerun. Keep arithmetic floating-point;
  known-answer tolerance is `1e-6` normalized / `1e-3` pixels for these synthetic
  transformations only. These are not model/export parity tolerances.
- [x] Run `uv run --no-sync pytest "$SCOUTBOT_B_ROOT/tests" -q -o addopts='' -o "pythonpath=$SCOUTBOT_B_ROOT/scripts" -o "cache_dir=$SCOUTBOT_B_ROOT/checks/pytest-cache"`.
  Retain results; tests must not run model inference or the existing corpus builder.

**Expected/review:** known-answer geometry/accounting tests pass; raw versus clipped
boxes and intermediate tile candidates remain inspectable. Suggested commit:
`Specify Stage B coordinate and accounting checks`.

## Task 3: Exercise the actual DMD engine contracts

**Files:** `<B>/scripts/{inspect_graph,probe_engine}.py`, raw/normalized/tiles/checks.
**Interfaces:** Consumes verified fixtures, copied package and tested helpers;
produces raw records, explicit outcomes and observed graph/device contracts.

- [x] Inspect ONNX I/O with the existing ORT using explicit
  `InferenceSession(model_path, providers=['CPUExecutionProvider'])`, `get_inputs()`
  and `get_outputs()`, then release that session before the engine probe. Compare
  declared `images [1,3,1280,1280] tensor(float)` and output `[1,300,6]` with observed
  metadata. Record discrepancies rather than patching the model. Float32 I/O alone
  does not independently prove every internal graph weight/operator is FP32.
- [x] Engine runner uses the existing Stage A interpreter explicitly:

  ```bash
  export SPARROW_ENGINE_MODEL_DIR="$SCOUTBOT_B_ROOT/models"
  export UV_CACHE_DIR="$SCOUTBOT_B_ROOT/checks/uv-cache"
  export PYTHONDONTWRITEBYTECODE=1
  uv run --no-project --no-sync --offline --python "$SCOUTBOT_A_ROOT/runtime/venv/bin/python" \
    python "$SCOUTBOT_B_ROOT/scripts/probe_engine.py" "$SCOUTBOT_B_ROOT"
  ```

  `--offline` constrains uv only; this is **not** the Stage D network-disabled
  inference test. Use `init(device="cpu", model_dir=...)`, then
  `detect(paths, model="DroneMegaDetector", threshold=..., max_detections=None)`.
  Record selected device/provider evidence honestly; do not infer node execution
  from provider lists. Do not implement a supervised production worker/protocol.
  Invoke `inspect_graph.py` through the same explicit isolated interpreter and
  environment before `probe_engine.py`; its output is `checks/graph-inspection.json`.
- [x] First run one synthetic control and one full frame, retaining initialization
  and inference time. Use an outer subprocess deadline of 300 seconds for the
  initial probe. On failure preserve logs/setup status; no retries that change
  model/runtime. Estimate remaining CPU cost before launching tiled probes.
- [x] Run selected frames/controls once at explicit threshold .2, preserving all
  returned attributes before conversion. Check finite/ordered geometry, dimensions,
  label-file mapping and score range. Link the graph/manifest score transformation
  to its source; a returned confidence is not a calibrated animal probability.
  Record observed raw/upright EXIF behavior and
  its explicit mapping. Reported dimensions alone cannot prove pixel orientation:
  if decoder behavior cannot be established, mark that part untested and use
  separately hashed, explicitly upright derivatives for downstream geometry.
  Unexplained orientation/coordinate mismatch fails that capability; never guess a transform.
- [x] Test valid-zero-detection accounting independently with the helper oracle;
  record live empty outputs if observed. A reviewed empty frame producing detections
  is not a transport failure or a Stage B accuracy estimate. No synthetic animal
  detection is required to pass arithmetic tests.
- [x] Exercise mixed valid/corrupt/missing requests and all-failed requests. Capture
  short result lists, errors and warnings, reconcile every request ID, preserve a
  global setup failure separately, and never classify an omission as empty.
- [x] Freeze up to **two** chosen real full frames for the outer-tile probe before
  its predictions. Match pinned native `load_image`: `Image.open`, then
  `ImageOps.exif_transpose`, then `convert('RGB')` if needed. Record Pillow version
  and any EXIF exception (native warns and continues); retain that decode status.
  Save a full-frame PNG plus tiles from that same decoded pixel matrix, reusable
  unchanged by native RF-DETR in Stage C.
  Run both full PNG and its tiles at explicit .005, sequentially in one engine
  process. Retain decoded-pixel identity, full-PNG and each tile hash,
  dimensions/origin, raw boxes, lifted candidates and post-merge results. The
  generated PNG pipeline is a distinct configuration from original-JPEG full resize.
  Cap tiled execution at 30 minutes within this task; if exceeded, mark partial
  frames untested/incomplete, never report a complete merged frame from a subset.
- [ ] Compare paired full-PNG resize versus outer-PNG-tile outputs at the same
  .005 floor descriptively, including
  seam/edge duplicates, graph-cap encounters, count differences and dimensions.
  Keep the original-JPEG/.2 smoke results separate. The paired probes have the
  same source decode/floor but different processing strategies, not native parity or quality
  metrics. No threshold calibration, model ranking or regional accuracy scoring.
  Record returned candidates per call and the frequency of exactly 300 candidates
  separately for full frames and tiles: thresholded counts below 300 cannot rule
  out internal top-k truncation. Post-filter stored .005 records at .2 and .5,
  rerunning the declared merge for each floor without additional inference.
  Raw .005 count differences are cap/strategy-confounded, not evidence of quality.
  Full-frame stretching to 1280 is expected to lose small-animal detail; observations
  concern this processing strategy and do not establish a weakness of DMD itself.

  **Blocked after attempt:** both full-PNG calls and each frame's first tile fail
  the decoder at .005. No complete frame/candidates exist to compare or postfilter;
  no partial merge or higher-floor substitute was produced. See the Task 3 checkpoint.

**Expected/review:** actual engine evidence for input/output/error contracts and
candidate tiling execution; failures/unsupported/untested capabilities remain explicit.
No native RF-DETR comparison or production integration. Suggested commit:
`Record DMD Stage B execution and tiling contract findings`.

## Task 4: Finalize the contract report and Stage C handoff

**Files:** `<B>/scripts/{analyse,verify}.py`, report/capabilities/inventory/checks;
sanitized dated Stage B findings in the existing spec and completed plan checkboxes.
**Interfaces:** Consumes all evidence; produces an independently checkable report,
fixture/input identities and named later-stage blockers, without starting Stage C.

- [x] Give each capability a verdict and evidence scope. Cover model I/O, labels,
  dimensions/EXIF, coordinate arithmetic, live output geometry, empty/failure
  accounting, external tiling/coverage/merge, masks/region availability and CPU setup.
  Native equivalence, point contracts, detector quality, offline inference and
  recovery remain untested/unsupported as appropriate. A failed core coordinate
  or accounting contract blocks recommending integration; cosmetic source differences
  and missing angle metadata are not silently converted into passes or universal failures.
- [x] Hand Stage C the exact original/derived fixture hashes, configurations,
  source/checkpoint/ONNX identities, raw engine records and fixed geometry tests.
  Native environment setup is still required. Stage C derives export/model-effect
  tolerances on these unlabelled fixtures; Stage E retains its separate labelled
  calibration/held-out split. No model tolerance is borrowed from pure arithmetic
  tests, upstream model-card parity figures or an accuracy-selected threshold.
  Separate distributable evidence from Matetsi-only findings in every handoff.
  Stage C and later externally reproducible experiments must run independently
  of Matetsi; upstream issue reproductions must use distributable inputs.
  Pin `supervision` (native requirements only specify `>=0.30.6`) and establish
  its actual suppression/tie ordering before claiming native tiling equivalence.
- [x] Draft, do not send, short upstream issue reproductions for the manifest's
  `no_checksum`, wheel/source catalogue-record mismatch, and any observed EXIF/
  coordinate problems. Include versions, commands, expected/actual results and
  public/synthetic inputs only; metadata-only issues need no image. Record
  unresolved or unreproduced cases explicitly; never attach Matetsi evidence.
- [x] Recheck Stage A immutable hashes and current project/registry/default-cache
  before-state coverage. Finalize inventory/report, then one `checks/files.sha256`
  manifest excluding itself and a single closing receipt outside its coverage;
  the receipt anchors the manifest digest, verification and actual backup state.
  Later corrections are new revisions. No Stage A-style tar/transfer ceremony is
  required here; any backup/transfer is separate from the seven-hour allocation. Do not claim
  Stage A's backup also covers new private images or automatically transfer them.
- [x] Documentation pass: update this plan/spec with verified sanitized findings;
  review README, installation, usage, configuration, models, performance, development,
  security, roadmap and changelog. With private harness work only, record why
  product docs/changelog stay unchanged. Leave the independent resume-identity
  roadmap item open; Sphinx only if RST changes.
- [x] Verify JSON/references/file hashes, run the focused pure tests and
  `git diff --check`. Seek a fresh final review of evidence/claims. Report partial
  execution honestly; no green-check requirement should force widening scope.

**Expected/final review:** capability table, fixture/inventory digests, raw-output
locations, failures and next-stage prerequisites. Stop before Stage C. Suggested
commit: `Document SPARROW Stage B contract results and limitations`.

## Planning self-review

Stage B requirements map to fixture preparation (Task 1), independent arithmetic/
accounting checks (Task 2), real execution/tiling/error evidence (Task 3), and
verdicts/freeze/docs/handoff (Task 4). Exact native parity and point models are
explicitly untested in this reduced DMD pass. Source location is supplied; local
copy verification, real-frame selection and
geometry evidence remain execution prerequisites; they are not filled from code
defaults. Planning created no production code, native environment, inference or
fixture set; Task 1 subsequently prepared the local fixtures as recorded below.

## Task 1 execution checkpoint — 2026-11-12

User authorization: “Proceed with task 1.” Evidence and the private report are
under ignored `notes/sparrow-investigation/2026-11-12-stage-b/`.
Six unchanged, hash-distinct full-resolution originals cover the six acquisition
groups. Seven readable synthetic controls plus corrupt/missing inputs are ready;
the nine model-package files match Stage A. Verification rechecked 171 frozen
Stage A files, 331 hashed wheel entries and three native-library fingerprints.
Project dependencies/environments, registry/default caches and upstream checkouts
match the recorded before-state coverage. No inference or new dependencies.

Two private geometry tables are copied with positional headers and join provenance.
Five frames join uniquely in each; one exact key is missing. Attitude column names
do not establish calibrated camera geometry: masks/angle/local GSD remain untested.
Scene-empty review and public real-image fixtures are also untested; no nadir
stratum. Task 2's synthetic checks can proceed independently of these gaps.

Task 1 inventory SHA-256 (preserved in `checks/task2-before-inventory.json`):
`c58a4b4be4ddd6fd07249b85b723e764827e8c4f3a2ecd86ee8c337148a0a5d8`.
Fixture manifest SHA-256: `7be2a6669bc2757564233c132f504390c2a94e6d20c1e2706c9849f0048277d4`.
Task 1 handoff hashes are private; final Stage B freeze/backup remains Task 4.
No product docs/changelog or RST changed because this is private fixture preparation.
Stop at the requested Task 1 review checkpoint; Task 2 is unstarted.

## Task 2 execution checkpoint — 2026-11-12

User authorized Task 2 after confirming source-drive independence. All selected
fixtures and geometry tables are verified regular local files; the external source
drive can be ejected normally. This does not assert a backup of the complete source.
The pre-task Task 1 recheck passed 28/29 checks; only its historical Git HEAD
invariant failed because the user committed plan/spec in `fc48f70`. That transition
was inspected and recorded; input/runtime checks passed without source-volume access.

The private helper suite failed 46 tests at unimplemented signatures, then passed
all 46 after implementation. Pure coordinate/EXIF/grid/NMS and request-accounting
tests use synthetic numeric inputs only. No model/engine imports or inference.
The candidate grid and tie order are declared experimental choices; native
Supervision equivalence and actual engine behavior remain untested.

Private `task2-report.md`, RED/GREEN logs and `checks/task2-handoff.json` record
evidence and interface clarifications. All 11 closing checks passed, including
protected state, local input hashes, frozen Stage A and no Task 3 execution.
Task 2 inventory SHA-256 (preserved in `checks/task3-before-inventory.json`):
`e5ed11ef6647b023f612639389d50a7b62257270b72fa8a9c5a947b755f06e63`.
The Task 1 handoff remains historical; its exact inventory snapshot is preserved.
Product docs/changelog and RST remain unchanged: only private investigation helpers
were added. Stop for Task 2 review; Task 3 is unstarted.

## Task 3 execution checkpoint — 2026-11-12

User confirmed the external drive was ejected and authorized Task 3. All probes
used local inputs, the unmodified DMD package and the prepared CPU runtime.
Graph inspection matches the declared FP32 input/output shapes. Thirteen ordinary
image calls at .2 succeeded; exposed geometry/labels/scores and stored dimensions
validated. Live empty results, skipped corrupt/missing inputs with captured logging,
and an all-failed exception are distinguished by request accounting.

**Failed contract:** the .005 lane rejects both tested full PNGs and each first
tile with `rtdetr_topk output contains degenerate normalized boxes`, surfaced by
the facade as `All files failed processing.` Each sweep stopped after one of 35
tiles. No complete merged frame, cap frequency for failed calls, .2/.5 postfilter
comparison or seam/quality result is available. A successful process exit is not
a passing capability. Integration at this floor cannot be recommended from this run.

Three independently generated synthetic images reproduce the failure without
Matetsi inputs; Task 4 can draft a distributable upstream reproduction. A uniform
synthetic blank succeeds at .005 and returns 300 detections, postfiltering to zero
at .2/.5. A separate constant-tensor graph control is also valid. The pinned decoder
rejects any retained box that is degenerate after conversion/clamping; the exact
offending graph rows on failing inputs remain unidentified. No engine/model patch,
threshold workaround, native comparison or detector-quality conclusion was made.

EXIF 6/8 returns stored dimensions; empty synthetic predictions cannot establish
pixel orientation end to end. That capability stays untested. Two full PNGs and
70 tiles were prepared with the exact native EXIF/RGB policy, with lossless pixel
roundtrips and hashes, for later native comparisons. All derived Matetsi inputs
and actual survey results stay private.

Private `task3-report.md`, raw calls, normalized/accounted outputs, phase logs,
`tiles/paired-summary.json` and `checks/task3-handoff.json` preserve evidence.
The verifier's initial package-discovery mismatch was traced to duplicate editable
Scoutbot metadata discovered by stdin; identity sets and protected environment
files match. The failed check and correction are recorded. No dependencies or
protected state changed. Pure geometry/accounting tests still pass (46/46).

Task 3 inventory SHA-256 (preserved in `checks/task4-before-inventory.json`):
`61a6591af35be14395d19b3aea096d24ac88edd15f7e935132d5328d1dc4a1a3`.
Task 2's exact inventory is preserved as historical evidence. Product docs/changelog
and RST remain unchanged because no supported product behavior changed. Task 4's
final report, upstream drafts, final manifest/receipt and backup are unstarted.
Stop for Task 3 review; a blocked probe is not a completed Stage B adoption gate.

## Task 4 closeout — 2026-11-12

The private final `contract-report.md` recommends **do not adopt DMD/SPARROW yet**.
`capabilities.json` separates 20 evidence-scoped capabilities: verified ordinary
execution/arithmetic/accounting, failed .005 execution, and untested complete
tiling, EXIF pixel orientation, native parity, quality, offline inference and recovery.
The investigation closes within this bounded scope; its adoption gate does not pass.

`handoff/stage-c.json` records exact artifact/config/fixture identities and native
setup prerequisites, including pinned Supervision/tie ordering and separate public
fixtures. Scoutbot retains its external-cli/model-selection boundary; shared worker
and reusable engine logic are recommended for `workflow-modules`; generic package/
decoder fixes belong upstream. Canonical schema decisions remain in pipeline-design.
These are recommendations; no production ownership or implementation is approved.

Four unsent drafts in `upstream-drafts/` cover low-floor failure, manifest
`no_checksum`, wheel/source catalogue mapping and EXIF-frame documentation. Their
inputs/observations are generated synthetic or metadata only. EXIF is an unresolved
contract question; the catalogue comparison spans wheel/source versions, so it does
not establish a same-release packaging bug. Standalone drafts are syntax/help
checked, not inference-reexecuted in Task 4. Nothing is submitted or uploaded.

Ten new known-answer manifest tests cover corrupted/extra/missing files, external
manifest anchoring, duplicate/unsafe paths and symlinks; they failed before
implementation, then the complete private suite passed 56/56. Product tests,
dependencies and RST are unchanged; no product docs/changelog or Sphinx update is
warranted. The independent resume-identity roadmap item stays open.

Fresh read-only review found no critical/important issues. One minor is deferred:
the private helper's reason for a hypothetical partial-results-plus-call-error
combination differs from the intended mixed-omission reason; recorded calls do not
exercise it. The full review and experiment-scope rulings are in
`checks/task4-review.md`. The final report does not promote this helper as production code.

Frozen revision: `2026-11-12-stage-b-r1`. All **280** manifest-covered files passed
independent `shasum -a 256 -c checks/files.sha256`; the final read-only verifier
passed **25/25**. These are evidence-integrity results; the .005 contract still fails.

- Inventory SHA-256: `3e6f2cc565084610d3440246a02378282dfb839fe7ee0bb4767511053afc80dd`.
- File-manifest SHA-256: `eb73509cc8b6385cedc15755136f0821f732edc22b28283b8fedd91bc74d1777`.
- Report SHA-256: `0c9a3c4617fdec8dc874fa0b02aaa8036a31d5934ec8c2e0e6d0f3a25b898e05`.

One external closing receipt lives at
`notes/sparrow-investigation/transfers/2026-11-12-stage-b-r1.receipt.json`;
post-freeze verification is recorded beside it. Keep the receipt independently
when copying private evidence. The manifest excludes itself (anchored by receipt),
tool caches and bytecode; no tar or transfer was performed. No environment is
bundled; runtime reconstruction remains separate. Backup destination is pending,
backup remains unverified/workstation-only, and Stage A's backup does not cover B.
Corrections to frozen evidence require a new revision. Task 4 and this bounded
investigation are complete; the live paired-comparison step above stays blocked.
Stop before Stage C or any upstream fix/submission/production work.

API references checked during planning: pinned SPARROW source
`a04627eb92bd10ddc7e9e236ec5a2b575655e455` and its Stage A installed-API inspection;
[ORT Python API](https://onnxruntime.ai/docs/api/python/api_summary.html), accessed
2026-11-12. Context7 has no matching SPARROW-Engine documentation; unrelated
packages named Sparrow are not references for this engine.
