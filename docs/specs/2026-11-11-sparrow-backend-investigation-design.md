# Investigating SPARROW-Engine as a Scoutbot backend

**Date:** 2026-11-11
**Status:** Closed diagnostic investigation by user choice 2026-11-13: retain direct adapters. A/B and bounded C evidence frozen/verified; B/C backups unverified. Low-floor SPARROW gate failed. Native/export comparison and D/E not run; no direct-ONNX follow-up or production work approved.
**Topic:** Evaluate Scoutbot as a convenience layer over SPARROW-Engine, including
runtime equivalence, transfer to oblique surveys, licensing, and adapter ownership.

**Purpose:** Determine whether Scoutbot can provide an OSW convenience layer over
SPARROW-Engine while retaining its existing KAZA inference path.

**Decision to inform:** Adopt a SPARROW backend for a defined set of models, adopt it
with documented limitations, or retain direct adapters / consider a separate OSW runner.
Successful inference alone does not establish deployment suitability.

## 1. Context and ownership

**Path 2** means Scoutbot delegates supported model execution to an upstream runtime
and supplies consistent local operation, resumable processing, provenance, and
outputs, while retaining direct execution where needed. The user selected this
approach for investigation. Permanent package ownership remains open.

Scoutbot owns its runtime integration and local model registry implementation.
Canonical survey schemas, point representation, and compatibility policy remain in
`pipeline-design/docs/design/schema-family.md` and
`pipeline-design/docs/design/stage-3-ai-detection.md`. This proposal does not settle
those contracts. Any reusable orchestration extracted later must respect
`workflow-modules` package conventions.

Related work in `pipeline-design`:

- `docs/specs/2026-07-10-model-registry-fixture-adapter-breadth-design.md`
- `docs/specs/2026-07-10-point-output-normalization-design.md`
- `docs/specs/2026-07-10-stage3-baseline-fixture-evaluation-design.md`
- `docs/specs/2026-07-14-module-registry-and-adapter-contract-design.md`
- `docs/research/stage3-and-models/stage3-evaluation-protocol-review.md`
- `docs/research/stage3-and-models/scoutbot-kaza-training-scope.md`

These remain the source for existing experiment and evaluation requirements. This
document defines a smaller runtime investigation, not a replacement benchmark program.
The July 14 module-registry/adapter-contract draft treats Scoutbot as an
`external-cli` module; it does not establish Scoutbot as the owner of shared runners.
The final report must recommend a permanent owner for each proposed adapter/worker
and justify any reusable orchestration remaining outside `workflow-modules`.

## 2. Evidence reviewed

### DroneMegaDetector paper

Elchik et al. (2026), *DroneMegaDetector, a generalised model for detecting large
mammals in aerial imagery*, bioRxiv, DOI
<https://doi.org/10.64898/2026.10.12.758430>. Reviewed the supplied local file
`references/2026.10.12.758430v2.full.pdf` under the surveying workspace; its header
identifies the October 14, 2026 version. It is a preprint, not peer-reviewed evidence.
The reviewed PDF's SHA-256 is
`22e05009e84ac5572cbe04130ec45cd3523c60a1b331a65fc1ae47051b17dc98`.

Findings relevant to this investigation:

- The detector provides boxes for animal/person/vehicle categories, rather than
  species identities. Its heterogeneous training data support testing transfer,
  not assuming transfer to fixed-wing survey conditions.
- Viewing angle is the primary transfer question for this investigation; optics
  and local ground resolution are the next breakdown. The paper mentions mixed
  camera angles and one crewed-aircraft study, and cites Delplanque/Linchant data,
  but its location table omits Côte d'Ivoire. The amount and exact identity of
  oblique crewed-aircraft training imagery remain unverified; do not infer them
  from the source citation alone.
- The internal random split is explicitly acknowledged as vulnerable to spatial
  and temporal leakage (pp. 5–6). Only about 1% of internal images are empty
  (Table 2, p. 8), making empty survey frames an important independent check.
- External evaluation uses RF-DETR tiles of 1280×1280 with **400-pixel overlap**,
  a prediction floor of 0.01, and OWL tiles of 512×512 with 160-pixel overlap
  (p. 12). The reviewed inference repository defaults to 100-pixel RF-DETR
  overlap and a batch threshold of 0.005. Paper and packaged defaults are
  separate experimental configurations. The native reference is
  `DroneMegaDetector/src/inference-batch.py` at
  `2c12b77959224a2b866a75e22ca9beb6da083259` (`2c12b77`): default overlap 100,
  threshold 0.005, and tile NMS IoU 0.5. Its `src/inference.py --tiled` is not an
  interchangeable reference: it omits the explicit overlap argument, with a
  comment saying it was removed, leaving behavior to the slicer library default.
- Boxes are reduced to centers for cross-model point evaluation; box quality is
  not established by point AP. The fixed 40-pixel and density-adaptive matching
  rules are paper-specific, not universal OSW tolerances (pp. 12–14).
- Counting thresholds minimize MAE on the evaluated images (p. 14). Treat these
  results as test-selected descriptive optima, not independent deployment
  calibration. Cattle is explicitly an overlapping-training-data control (p. 11).
- Results vary materially: DroneMegaDetector and OWL have similar Caribou point
  AP, while the reported Hippo total-count errors differ substantially. All
  evaluated methods degrade severely on high-altitude SAVMAP (Tables 7–8,
  pp. 18–19). An aggregate count can also hide compensating FP/FN errors.
- The paper lists vehicle category ID 3 (p. 5), while the repository README
  lists ID 2. Read labels from the actual checkpoint/package and record mappings;
  do not copy category IDs from prose.

The paper license, repository code license, weight license, and source-data terms
are distinct records. The paper's CC BY-NC-ND notice does not determine model rights.

### Camera-angle and optics evidence

`pipeline-design/docs/research/systems-and-implementations/related-systems.md` §6
and `docs/research/open-questions.md` RQ5 summarize the Tsavo nadir/45° oblique
comparison. They report nadir undercounts and approximately 44% antelope
misidentification as rocks/logs. This is interpretation/acquisition evidence from
a preprint, not a measured error rate for any detector here. It motivates testing
viewing geometry and landscape confusions; parity tests and aggregate counts
cannot establish transfer, visibility, or identification quality.

| Candidate | Training-viewpoint evidence to establish in Stage A | Evidence limit |
| --- | --- | --- |
| Scoutbot v3 / KAZA | Training camera angle, sensor/resolution, lens, height, and GSD remain undocumented in the reviewed training-scope note. | Request facts from a project/model contact; Matetsi's rig is not evidence of KAZA training conditions. |
| DroneMegaDetector | Paper describes mixed angles and one crewed-aircraft source; precise oblique share and source identity are unverified. | Verify the cited ULiège contribution and actual training inventory rather than assuming Comoé inclusion. |
| OWL / OWL-D | Earlier OSW notes associate OWL with WildMe; current general OWL-D documentation describes public overhead datasets. | Resolve exact checkpoint provenance; neither family label establishes its training angle or optics. |
| HerdNet | Uganda and Comoé publications report use on oblique imagery, including area-specific training/fine-tuning. | Published oblique results do not establish that the released general checkpoint is the same model or transfers zero-shot. |
| WildlifeMapper | Nadir aerial context in the literature; retain as a literature comparator. | Executable artifact availability is unverified and the nadir setting does not establish oblique transfer. |

The OWL-D training statement comes from the upstream
[MegaDetector-Overhead model zoo](https://github.com/microsoft/MegaDetector-Overhead/blob/main/docs/model_zoo.md),
*Pretrained weights*, accessed 2026-11-11. It describes the general OWL-C/T/D
checkpoints as trained on public overhead datasets. This source is separate from
the local SPARROW catalog and does not establish training camera angles or optics.

Oblique perspective changes ground resolution within a frame. Near-field and
far-field behavior are therefore separate investigation targets even with
identical tile settings. If geometry is unavailable, full-frame results leave
that regional transfer question untested. Optics, occlusion, habitat, and species
mix can confound an angle difference; this pilot does not isolate angle causally.

### SPARROW-Engine source snapshot

Reviewed `microsoft/SPARROW-Engine` at commit
`a04627eb92bd10ddc7e9e236ec5a2b575655e455` (November 9, 2026), plus Scoutbot
`5c59a1e`. The source changelog describes runtime v0.1.32; model-zoo v0.33.0 is
a separate version. Installed binary/wheel identity and downloaded package hashes
must be established independently during execution.

| Observation | Local SPARROW source | Consequence |
| --- | --- | --- |
| Catalog includes HerdNet, OWL, OWL-D, and DroneMegaDetector | `docs/model-zoo-catalogue.md` | Feasible candidates; catalog inclusion does not prove full-image parity. |
| Public detection exposes normalized boxes, a label, and one confidence | `sparrow-engine/sparrow-engine-types/src/types.rs`; Python `src/lib.rs` | Native points and dual scores are not preserved as explicit public fields. |
| LMDS points become fixed-size boxes clipped to image bounds | `sparrow-engine/sparrow-engine-core/src/heatmap_lmds.rs`, `lmds_detections` | Recovering points from box centers is lossy near image edges. |
| CPU tiled dispatch accepts heatmap postprocessors and rejects others | `sparrow-engine/sparrow-engine-cpu/src/detect.rs`, `detect_tiled` | Setting a tiled manifest does not provide DroneMegaDetector tiling. Inspect GPU separately. |
| The older heatmap route finds peaks per tile and deduplicates; LMDS route mean-stitches maps before peak extraction | CPU `detect.rs`; core `heatmap_lmds.rs` | Verify the exact packaged model route against its native reference. |
| HerdNet's older CPU route combines localization and class scores | CPU `detect.rs`, `detect_tiled` | One engine confidence is not equivalent to upstream separate detection/classification scores and thresholds. |
| Python `detect` logs and omits individual failures; all failures raise | `sparrow-engine/sparrow-engine-python/src/lib.rs`, `PyEngine.detect` | Match by path, reconcile every request, and preserve explicit failure records. |
| Per-call detection options expose threshold and maximum detections | types `DetectOpts`; Python `PyEngine.detect` | Tiling/normalization/postprocessing must be pinned in model manifests or provided elsewhere. |
| Template manifests and catalog IDs differ | `sparrow-engine/models/{herdnet,owlt}.toml` | Inspect downloaded production packages; templates are not evidence of their effective settings. |

Concrete edge example: a point at x=2 with display half-width 10 becomes a
clipped interval [0,12]. Its midpoint is 6, not 2. No amount of output coordinate
rescaling recovers the original point from that midpoint alone.

Scoutbot also needs investigation: model registration records an architecture
string, but inference still constructs its YOLO implementation. Existing resume
filtering uses filepath rather than a full model/configuration identity.
This is already a Scoutbot bug, independent of SPARROW: a completed `v3` run can
cause a subsequent `v3-cls` run using the same output to skip the same images.
Track the production fix separately in [Run identity for resumable batches](../roadmap.rst#run-identity-for-resumable-batches).

### Restricted hosting and offline access

The reviewed catalog labels OWL, OWL-D, and HerdNet general as CC BY-NC-SA 4.0,
`hosted_restricted`, with `commercial_use = false`. It defines restricted hosting
as preserving usage conditions, not necessarily requiring authentication. The
Python downloader selects these packages and uses ordinary HTTPS requests with a
User-Agent and no login/token flow (`python/sparrow_engine/zoo.py`).

Anonymous HEAD requests on November 11, 2026 returned HTTP 200 and attachment
headers for `overhead__detector__OWL.zip`, `overhead__detector__OWL-D.zip`, and
`overhead__detector__HerdNet_General_Dataset_2022.zip` at Zenodo record `23992557`.
No login or click-through appeared on those routes. These header checks did not
download or verify the artifacts; a fresh download, authorized transfer, and
network-disabled cached-package verification remain Stage A requirements.
Network-disabled inference belongs to Stage D. A one-time authenticated
download would not by itself prevent offline pre-staging; inference-time
authorization or prohibited transfer would.

For the native HerdNet general checkpoint, the multi-model
[Zenodo record 13899852](https://zenodo.org/records/13899852) metadata declares
CC BY 4.0 (record API checked 2026-11-11), whereas the HerdNet README and
SPARROW's model-specific catalog entry declare CC BY-NC-SA 4.0/noncommercial
conditions. Stage A must preserve and seek clarification of this conflict, not
infer broader rights from the collection-level label. The plan records the
publisher filename, size, and MD5 without acquiring the checkpoint.

### Earlier HerdNet-to-SAHI integration prototype

[WildMeOrg/scoutbot PR #30](https://github.com/WildMeOrg/scoutbot/pull/30), by
`idchacon28`, was opened July 10, 2025 and remained open/unmerged when reviewed
on 2026-11-11. Pin its head
`a6d3a48b0e63cd5d403e7b2a4353f944cfffc7d3` when retaining evidence. The six-file
diff adds a SAHI `HerdNetDetectionModel` plus vendored DLA, HerdNet, and LMDS code.
It is a useful direct-adapter reference, not an accepted native inference baseline.

Useful details include checkpoint `classes`/`mean`/`std`, wrapped state-dict
loading, explicit RGB input, `(y,x)` to `(x,y)` conversion, and separate detection
and classification scores/filters. However, its adapter hardcodes both filters
to 0.2, retains only classification confidence in the exported prediction, leaves
category-name mapping as a TODO, and represents points as clipped 4×4 display
boxes. Its normal pipeline still constructs YOLO; model selection, fetch/registry
integration, and tests are not supplied by this PR.

The prototype runs LMDS separately on each tile and then uses SAHI box merging.
The reviewed native HerdNet runner can stitch/reduce heatmaps before LMDS; these
are different algorithms, not equivalent wrappers by construction. Any later
prototype-derived lane must name its tiling/merging method and preserve original
points and both scores before transport conversion. Do not use synthetic-box IoU
as a substitute for the canonical point semantics or claim native parity without
comparison. Scoutbot Two already passes image paths to SAHI, so the old global
OpenCV-to-PIL input change is not a patch to copy mechanically.

Stage A records this source and its limitations only. It does not add another
execution lane, replace the native HerdNet comparator, or change the DMD-first
budget. If a direct adapter is needed later, assess a small wrapper around a
maintained upstream implementation before adopting the PR's roughly 1,000 lines
of vendored architecture/postprocessing code.

## 3. Approaches and proposed scope

| Approach within path 2 | Benefit | Cost / limitation |
| --- | --- | --- |
| Call the engine Python API in Scoutbot's environment | Smallest adapter and direct result objects | Couples installation/native runtime failures to Scoutbot; a native crash affects the caller. |
| Use a persistent Python worker in a separate environment | Isolates dependencies/crashes; direct structured API; keeps model loaded | Requires a small request/result boundary and worker lifecycle handling. |
| Call the engine CLI or local HTTP server | Reuses packaged interfaces; HTTP can serve several clients | CLI streaming/failure semantics need verification; HTTP adds service operation. Neither restores fields absent from the engine. |

**Recommendation for the investigation:** start with standalone native and engine
runs in separate environments; only after contract checks pass, prototype a
persistent Python worker under Scoutbot supervision. Use explicit sequential
per-image calls initially so failures are attributable. Keep CLI as a fallback
consumption route. Defer HTTP unless a concrete multi-client need emerges.

These are proposed implementation choices, not decisions already approved by the
user. A throwaway worker is an investigation artifact, not a production plugin system.

### Candidate order

1. **Scoutbot v3 native:** reference baseline for useful survey comparisons and
   preservation of existing behavior.
2. **DroneMegaDetector through Stages A–D first:** compare the pinned native batch
   runner against SPARROW before spending the primary budget on another backend.
3. **Native HerdNet as a Stage E comparator:** prioritize its oblique-survey
   precedent, subject to permitted use and an identifiable available checkpoint.
   Name whether it is the general or an oblique-study/fine-tuned checkpoint and
   keep those results distinct. This comparison does not depend on adopting its
   SPARROW package. If unavailable, report the missing oblique comparator explicitly.
4. **General OWL-D, conditional second engine backend:** start execution only after
   DroneMegaDetector A–D and only if suitable Linux/CUDA hardware, compatible use
   rights, and budget remain. Use the checkpoint's exact architecture identity,
   not the ambiguous catalog label `OWL`. ViT-H+/16 on macOS CPU is not a viable
   planned execution lane here. A smaller point model may test wiring, but cannot
   stand in as evidence of OWL-D equivalence.
5. **HerdNet SPARROW packaging audit, optional:** inspect species output, scores,
   and stitching separately from the native Stage E comparison. OWL-D results do
   not validate this route.

**Optional controlled v3 lane:** export the trusted Scoutbot v3 checkpoint to
FP32 ONNX and run it through SPARROW on the same Stage B inputs, including
Scoutbot-managed tiles. Compare native PyTorch, ONNX reference, and SPARROW outputs
to separate engine effects from model differences. Record export tool/settings,
hashes, input layout, normalization, tile grid, global merge/NMS, and precision;
reuse the existing model rather than retrain it. Schedule only within remaining
budget, with adoption rights checked first. This is an investigation of whether
*all* execution could be delegated, not approval to migrate v3 or replace its
native baseline. A pass for v3 does not establish RF-DETR or point-model parity.

### Stage A exclusions

| Candidate | Disposition and rationale |
| --- | --- |
| WildlifeMapper | Exclude executable integration; retain literature comparison. No usable released detector checkpoint or downloadable dataset is verified in the reviewed repository; its README still advertises availability/approval work. On November 11 the upstream GitHub release list was empty and the detector directory contained only a README. Nadir provenance is a further transfer risk. Do not assert no release exists anywhere without additional evidence. |
| MMLA | Out of scope despite SPARROW catalog coverage; avoids expanding this focused box/point investigation into a broad model comparison. |
| DuckNet | Out of scope; waterfowl specialization is outside the current oblique mammal pilot. |
| DeepForest-bird | Out of scope; aerial bird specialization is outside the current pilot. |

## 4. Investigation stages and stop conditions

### A. Freeze inputs and inspect packages

Record source commits, runtime version/build, provider/device, precision, model-zoo
record/version, package IDs, ONNX/source-checkpoint hashes, manifests, label files,
pre/postprocessing, and package rights/attribution records. Keep downloads separate
from offline inference. Do not mirror or redistribute model weights in this repo.

Complete the candidate training-metadata inventory in Appendix A and the
intended-use/licensing inventory in Appendix B. Unknown training facts remain
explicit and do not block engineering checks. Request Scoutbot's training values
from a project/model contact during the investigation; record the request rather
than substituting Matetsi rig facts. Do not contact third parties automatically.

Inspect the actual installed packages before adopting catalog/template settings.
Record whether each source checkpoint can be mapped to the engine export. Establish
what verification the engine performs and independently hash all effective inputs.

**Deliverable:** candidate matrix and immutable run-input inventory.
**Gate:** exclude candidates whose artifact identity, labels, terms, or required
hardware cannot be established. Incompatible rights block adoption for the stated
users; a separately permitted research-only comparator may remain explicitly
restricted. Check actual anonymous or authorized download and transfer once,
record any interaction required, and verify the cached package without an account
or network using file/integrity inspection only. Stage A makes no predictions;
network-disabled inference is a separate Stage D gate. Header availability is
insufficient proof. Do not silently substitute a different checkpoint.

### B. Prove the execution and geometry contract

Use a fixed small fixture set: ordinary landscape/portrait images; a genuine empty
frame; corrupt/unreadable input; an image smaller than a tile; a full image larger
than 1280 pixels; seam/corner targets; and dense close neighbors. Synthetic geometry
fixtures may exercise conversion boundaries but provide no accuracy evidence.

Include authorized full-resolution oblique Matetsi frames and retain full-frame
outputs. Add near/mid/far masks and corresponding source-offset crops using the
measured or explicitly approximate tier in Appendix A. If only a documented mount
angle and image orientation are available, approximate masks are permitted with
their assumptions recorded. If neither tier is defensible, mark the regional
breakdown **untested** and continue full-frame and synthetic seam/edge checks;
do not invent depth masks or assume image top is far field. These images need
no animal labels. Keep any nadir controls in a separate stratum.

Matetsi is restricted to internal use and cannot be shared publicly. It is an
internal validation lane only: externally reproducible tests, benchmarks,
examples, upstream reproductions and published experimental claims must stand
independently on synthetic or suitably licensed public fixtures. Record public
data rights explicitly; sanitizing Matetsi does not authorize redistribution.
Keep Matetsi-only findings distinct throughout subsequent stages.

Check native image dimensions and coordinate conventions, EXIF orientation,
pixel/normalized round trips, category mapping, empty versus failed results, point
edge fidelity, and score meanings. Capture engine-native results before any
normalization. A manifest-tagged point must remain a point in experimental outputs;
never publish its display box as an animal extent.

Investigate DroneMegaDetector full-image handling explicitly. Native source tiling
is the reference. If the engine cannot supply equivalent tiling, compare:

- engine execution of Scoutbot-managed source-sized tiles with documented global
  coordinate reconstruction and duplicate suppression; and
- a native RF-DETR runner retained as a direct-backend exception.

Do not layer Scoutbot tiling around models already stitching their own heatmaps.

**Deliverable:** contract report with one status per capability: verified, failed,
unsupported, or untested; minimal reproductions for upstream issues.
**Gate:** unresolved point-coordinate loss blocks first-class point support.
An inability to recover both HerdNet scores blocks claims of equivalent score
semantics. A reduced-scope exploratory lane may proceed only if labeled accordingly.
Missing full-image tiling blocks DroneMegaDetector survey-scale equivalence claims.

### C. Measure runtime equivalence, separately from detector quality

Compare each model's source implementation against its engine export using the same
image bytes, category mapping, precision, inference floor, and effective settings.
Separate three effects: checkpoint-to-ONNX export, engine preprocessing/postprocessing,
and any added outer tiling. Identify the OWL variant used in the DMD paper before
attempting paper reproduction; the proposed OWL-D lane is otherwise independent.

Start with source FP32 and engine FP32 where available; test default FP16 separately.
For DMD, use `src/inference-batch.py` at `2c12b77` as the native reference. Keep
its source-default and paper-style 400-pixel-overlap configurations distinct.
Do not raise the prediction floor to a convenient demo threshold before PR analysis.

Record matched/unmatched detections, box/point displacement, score differences,
class differences, per-image counts, seam/edge duplicates, and threshold crossings.
Use deterministic geometry tests with explicit expected answers. Stage C does not
require independently labeled imagery or Stage E's calibration/held-out split.
For FP32 checkpoint versus FP32 ONNX, derive spatial/score tolerances from
repeatable export differences on the fixed Stage B image bytes, with deterministic
execution controls recorded. Freeze those tolerances and the export settings
before inspecting engine discrepancies; never widen them to make SPARROW pass.
An export that cannot establish a defensible reference is itself a failed gate.
Report threshold-sensitive outputs and run-to-run instability separately, then
compare ONNX reference versus engine using matched preprocessing/postprocessing.
Record counts outside tolerance and inspect every systematic discrepancy; do not
hide them behind mean error or equal total counts. FP16 needs a separately
justified error envelope; it cannot inherit the FP32 tolerance by assumption.

**Deliverable:** source-versus-engine discrepancy bundle and candidate-specific
tolerance rationale. A tolerance not yet justified is an unresolved result, not a pass.
**Gate:** systematic lost/moved/duplicated animals or unexplainable score changes
require an upstream fix or an explicit direct-backend exception.

The [proposed Stage C plan](../plans/2026-11-13-sparrow-stage-c-equivalence.md)
caps a synthetic-only direct-ORT row diagnosis/current-upstream check at two hours,
without native setup; verified independent Stage B backup is required before any
Matetsi copying/processing in conditional later tasks. An explicit
go/no-go and remaining-five-day-budget decision follows: close the diagnostic lane,
wait for upstream, propose direct ONNX, or authorize conditional native/export
comparison. Direct ONNX avoids SPARROW's decoder but requires its own validated
preprocessing/invalid-box/tiling policies. A .2 engine diagnostic cannot pass the
.005 gate. Native resize antialias/defaults and engine non-antialiased resize must
be recorded separately; publisher .2 parity at unstated image sizes does not
validate low-floor or heavy-downscaling equivalence. Task 1 subsequently completed
synthetic-only diagnosis: zero-size rows above .005 were identified in saved direct
ORT output; current upstream main retains the pinned rejection rule. Reconstructed
input tensors are not bit-verified historical engine tensors. See the plan's
execution checkpoint and private report for exact rows, scope and hashes. Task 2
has prepared a recommendation to stop the current SPARROW lane, retain direct
adapters and scope any direct-ONNX fidelity follow-up separately. Actual remaining
focused-effort budget is unknown; conditional C+D+E exceeds the original remaining
allocation. The user selected closing the current SPARROW lane and retaining direct
adapters, authorizing Task 5 closeout only. No direct-ONNX/native follow-up, decoder
fix, submission or budget expansion is approved; conditional comparison and D/E
remain untested.

### D. Demonstrate Scoutbot's operational value

Only for candidates passing the relevant gates, exercise the proposed worker boundary
with a single output writer, explicit per-image success/empty/error records, bounded
worker waits, clean cancellation, and restart/resume. Reconcile requested paths with
returned paths; upstream logging alone is insufficient failure accounting.

Use an experimental output envelope alongside preserved raw results. Box models may
also emit Scoutbot's legacy detection shape for comparison. Point models need an
explicit experimental point representation until the canonical contract is settled.
Record missing capabilities rather than inventing scores or geometry.

Each output run must be bound to input identity plus model/package, engine version,
manifest, precision, thresholds, and tiling hashes. Reject reuse of the same resume
output when these differ. This avoids existing filepath-only resume behavior mixing
different models or experiments. The production defect and its compatibility
policy are tracked separately in the roadmap item linked in §2; the spike must
not depend on that fix already having landed. Until then, enforce a distinct
fingerprinted output directory for every run and validate its inventory before
resuming. Retry failed images and preserve attempt history.

Pre-stage runtime and model assets, disable network access, and run again. Test a
missing model offline, corrupt input, mixed success/failure, killed or hung worker,
and a changed-configuration resume attempt. Verify conservation of input accounting:
every requested image is successful, empty, failed, or explicitly pending.

**Deliverable:** throwaway integration demonstration, failure/recovery records, and
an inventory of Scoutbot changes a production adapter would actually require.
**Gate:** silent missing images, mixed-configuration resumes, or inference-time
network requirements prevent adoption for OSW batch processing.

### E. Assess usefulness on survey imagery

Engineering parity and ecological usefulness are separate decisions. **Camera
angle is the primary breakdown**: evaluate oblique Matetsi survey imagery first
and report nadir-sourced controls separately. Consume the prepared metadata and
masks from the separately scoped geometry prerequisite G (Appendix A); estimating
camera geometry or constructing that package is not part of Stage E's 1.5 days.
For available masks, report near/mid/far regions separately, distinguishing
measured from approximate tiers. If unavailable, report full-frame metrics and
mark regional metrics untested. Use identical masks across candidates; assign
each point or true-box center consistently and preserve the parent image as the
unit for splits and image-level uncertainty estimates. Do not pool crops from
one frame into different calibration/held-out groups.

Use an authorized sample spanning sparse/dense animals, genuine empty frames,
small targets, habitat variation, and animal-like rocks/logs/shadows. Proposed
starting size: 100–200 images with reviewed independent labels, with calibration
and held-out groups separated by flight/spatial block where possible. Include
native HerdNet as the oblique-literature comparator subject to Stage A rights
and checkpoint availability, independently of its SPARROW audit. This is a pilot,
not a powered deployment study; record absent strata/comparators as evidence gaps.

Use Appendix A's per-frame inventory; record unsupported geometry as unknown.
Unresolved KAZA training geometry prevents calling these comparisons demonstrably
in-domain for Scoutbot. Check masks and metadata consistency before analysis;
missing or inconsistent preparation returns to G or reduces the reported scope,
rather than silently consuming the Stage E analysis allocation. That allocation
covers running the prepared sample with established runners, existing evaluation
tools, and reporting; it does not fund new geometry or evaluator infrastructure.

Add a resampled condition only when the measured/estimated local resolution
and documented training-scale information demonstrate a specific mismatch.
Retain the original images as the primary condition, predeclare interpolation,
scale, and the hypothesis on calibration data, and record what resampling cannot
change (occlusion, perspective, species visibility). Do not resample merely to
equalize detector input dimensions. Unknown training scale is not evidence for
an arbitrary correction.

If only Scoutbot-generated Matetsi regression baselines exist, they can test
drift, never accuracy. Missing independent labels pauses Stage E only; Stages
A–D and optional same-model export comparisons can use unlabeled Stage B fixtures.

Use the existing Stage 3 evaluation requirements: native box metrics where box GT
exists; point-distance evaluation for native points; documented box-to-center
projection for common localization comparisons; and per-image count error, MAE/RMSE,
signed total error, precision/recall, FP per empty image, and review workload.
Matching tolerances must fit the fixture. Paper-specific 40-pixel metrics are optional
reproduction results, not the primary universal metric. Select operating thresholds
on calibration data and freeze them for the held-out group. Show FP and FN separately.
Report these metrics by camera-angle stratum and, where supported by the declared
mask tier, near/mid/far region as well as per frame. Include regional recall,
FP on confusable background, species-confusion
results where supported, and sample/animal counts for each breakdown; flag tiny
groups as descriptive. Aggregate counts must not hide compensating false positives
and missed animals or near/far failures. A clean empty-image result or high recall
at one viewing angle does not validate another angle.

Measure cold model loading, steady-state end-to-end time, decode/tiling/inference/
serialization where observable, peak RAM/VRAM, and output size. Record unobservable
phases as unavailable. Compare single-process native and engine runs before tuning
concurrency. macOS CPU may measure DroneMegaDetector portability; Linux/CUDA is
a separate survey-throughput lane and an effective prerequisite for the proposed
OWL-D ViT-H+/16 execution. Do not advertise MPS/Core ML acceleration for SPARROW
without evidence.

Record disagreements and potential review savings. Do not combine predictions into
an ensemble or skip images based on one model's negative result.

**Deliverable:** pilot utility report scoped to the sampled conditions, with no
universal winner or population-estimation readiness claim.

## 5. Scope, budget, and final decision

Proposed cap: **five focused engineering days for A–E execution/analysis**,
excluding dataset annotation, hardware scheduling, upstream fixes, and geometry/
metadata preparation G. This is not a five-day end-to-end estimate with those
prerequisites included. Stop at gates rather than expanding scope.
The allocation below funds DroneMegaDetector A–D first, then a bounded pilot/report.
It is not five days per candidate or a commitment to complete every optional lane.
Run OWL-D only after that primary lane, with Linux/CUDA and budget remaining;
otherwise mark it untested and propose a separately budgeted follow-up. Optional
v3 export and HerdNet packaging work must also fit the remaining cap or be deferred.
Stage E's 1.5 days assumes a prepared labeled sample, metadata/mask package or
explicit unavailable flags, and ready native/reference runners for at most the
three primary families (Scoutbot v3, DroneMegaDetector, native HerdNet). Extra
candidates, geometry reconstruction, or new evaluator machinery require deferral
or a revised budget; they are not absorbed into that allocation.

| Stage | Initial allocation | Required for decision |
| --- | --- | --- |
| G: geometry/metadata preparation | Separate prerequisite: up to half a day to audit available metadata, then estimate and scope preparation separately | Required for quantitative regional claims; approximate/unavailable tiers may reduce scope without blocking A–D |
| A: package/input inventory | Half day | Yes |
| B: contract checks | One day | Yes |
| C: native/export/engine comparison | One day | DroneMegaDetector first; other backends consume remaining budget |
| D: integration/recovery demonstration | One day | Yes for adoption |
| E: prepared-sample inference, analysis, and report | One and a half days | Assumes labels, metadata/masks or unavailable flags, runners, and existing evaluation tools are ready; at most three primary families |

**Licensing gate:** adoption must be **compatible with intended OSW users** and
their documented use cases, including commercial survey work where intended.
An unresolved permission or a noncommercial-only grant cannot be waived by a
successful engineering or accuracy result. A research-only evaluation is not
production adoption; specify any narrower audience and permitted distribution.

The final decision is per model, not all-or-nothing:

- **Adopt:** licensing is compatible with the intended users, contract, parity,
  offline/recovery, and required hardware checks pass;
  enough survey evidence exists for a clearly stated supported scope.
- **Conditional engineering adoption:** licensing is compatible and execution
  checks pass, but survey evidence or a platform lane is pending. Support is
  experimental and claims remain limited; this category does not bypass rights.
- **Hybrid:** delegate suitable models to SPARROW and keep specific models native
  when geometry, scores, or full-image behavior cannot be preserved economically.
- **Do not adopt yet:** required semantics/reliability cannot be preserved, or the
  integration duplicates upstream facilities without a useful OSW benefit, or
  licensing is incompatible with the intended audience. Retain a permitted
  restricted model as a literature/research comparator if appropriate.

Deliver one evidence directory containing input inventory, raw/normalized outputs,
effective manifests, discrepancies, metrics, timings, failure records, and a concise
decision report. Keep restricted images/weights and machine-specific environments
outside public source control. Store minimal distributable reproductions separately.
Ignored local evidence is not backed up by Git. Stage A must record a user-selected
private backup destination, produce a checksum-verified portable evidence bundle,
and verify a restore before treating evidence as backed up or ready for another
machine. The destination was **pending** at freeze, as requested. The user has
since reported that notes are backed up and copied to a remote. Their terminal
listing confirms the frozen bundle's byte size and its checksum command returned
`OK`. Their subsequent extraction/checksum output passed for all 171 expected
files, closing the independent backup/restore gate. The agent matched that output
to the frozen manifest; remote operations were performed by the user.
The completion receipt is outside the frozen root, preserving its
as-of-freeze pending-storage snapshot. Their
instructions to proceed with Tasks 1–4 authorize source/metadata inspection,
DMD-only acquisition, isolated CPU inspection and unsent provenance/rights drafts
and Task 4 local freeze/bundle/restore rehearsal with workstation-only evidence;
they do not authorize agent-initiated external transfers. Any future agent remote
access/transfer still requires a specified target and scope. Execution records and the candidate/rights findings
are in the [Stage A plan](../plans/2026-11-11-sparrow-stage-a-inventory.md#task-4-local-handoff--2026-11-12).
Exclude virtual environments, downloaded interpreters and tool caches from the bundle; reconstruct the target
runtime separately from recorded locks and platform information.

The report must also make an **ownership recommendation**, even if a backend is
rejected: for each adapter, worker, orchestration component, and artifact conversion,
identify the proposed owning repo/package, external-cli versus package boundary,
tests/docs owner, and rationale. Compare Scoutbot-specific backend code against
shared runners in `workflow-modules` using the July 14 adapter-contract draft and
current package/conformance rules. The throwaway worker's directory is not a
precedent for permanent ownership. Any unresolved ownership decision blocks a
production implementation plan, not completion of this investigation report.

Before production work, resolve canonical point/schema decisions in `pipeline-design`,
decide adapter ownership, and write a separate approved implementation plan.
Also resolve the **WISDAM interop constraint**: its generic AI CSV accepts
`image_path,type,probability,xmin,ymin,xmax,ymax` rectangles, and the supplied
manual requires imported AI objects to be reviewed before dataset export.
A point model would need a labeled display box for that UI; it must not become
an asserted animal extent or lose its original point/provenance on round trip.
This is a future interface decision, not added WISDAM implementation scope.
Update Scoutbot usage/configuration/models/performance docs, roadmap, and changelog only for
capabilities actually accepted; update stale ecosystem summaries in their owning repo.

### Follow-ups owned by pipeline-design

Record these as a documentation handoff; this Scoutbot change does not edit that repo:

- `docs/research/systems-and-implementations/related-systems.md` §7: replace the
  private/beta PW-Engine description with current public MIT SPARROW-Engine
  interfaces, and distinguish engine licensing from restricted weight licenses.
- Replace stale `rw:model-registry` references with the canonical `osw:` identity;
  distinguish the local model registry from survey model provenance.
- Explain the CameraTraps/Biodiversity split and separate model repositories,
  and PyTorch-Wildlife's final-release/migration notice. The latter is an upstream
  claim from the [PyTorch-Wildlife README](https://github.com/microsoft/Pytorch-Wildlife/blob/main/README.md),
  accessed 2026-11-11: its opening notice identifies 1.3.1 as the final release
  and directs inference users to SPARROW-Engine/Playground. The local CameraTraps
  README documents the repository split, not this maintenance-status notice.
- Add DroneMegaDetector, OWL-D, MMLA, and DuckNet coverage to appropriate model
  summaries/shortlists, with evidence limits and the exclusions in §3.
- Update WISDAM application status to 1.1.0 and qualify AI-launch claims: the
  supplied manual's cover says Version 1.1.0, September 2026, but page footers
  still say v1.0.9, so content may lag the release. Its AI workflow section
  explicitly says no AI model can currently be started within WISDAM. Distinguish
  available file import, source extension hooks, and verified launch support.
- Extend `scoutbot-kaza-training-scope.md` with contact-verified angle and optics
  facts when available; keep unknown values explicit until then.

### Deliberately out of scope

- A production plugin framework, permanent dependency changes, PyPI release, or
  production migration of KAZA models to a new runtime. The optional v3 ONNX
  experiment in §3 is explicitly permitted within the investigation scope.
- A local HTTP service, UI, WISDAM integration, video/tracking, classification
  cascades, automatic ensembles, model routing, retraining, or a broad leaderboard.
- Replacing OSW's registry with the SPARROW catalog. Preserve OSW identity and
  reference engine package IDs/manifests; do not maintain a competing weight mirror.
- Defining new canonical schema IDs or changing Stage 8 population-bias methods.

## 6. Approval and unresolved prerequisites

The user's explicit instructions to proceed authorized Stage A Tasks 1–4 in turn;
the approved text/revision digests and instruction dates are preserved in private
evidence. Task 2 acquired only DMD artifacts and installed a separate CPU runtime;
Task 3 inspected candidate metadata/terms and prepared unsent requests. No model
inference/export or production adoption is authorized by those instructions.
Task 4 is complete: local evidence is frozen and the user supplied successful
remote bundle checksum and all restored-file checks, matched to the frozen manifest.
An untracked/staged file alone is not approval or backup; the user handles staging
and commits. Initial proposal preparation itself did not acquire model artifacts
or change inference dependencies.

Task 3 found a v3 registry entry whose configured file is absent, and no verified
artifact-specific KAZA weight grant; both remain explicit prerequisites. The native
HerdNet general file is identifiable by publisher metadata, but its competing
license records and relationship to study-specific oblique weights remain
unresolved. These findings limit the comparator lanes without changing the
DMD-first scope or authorizing downloads of other models.

Before model execution, establish permitted research use and freeze runtime/model
artifacts and the pinned native reference. Stage B needs authorized imagery but
no independent labels; derive and freeze Stage C export tolerances there.
Independent labels and calibration/held-out splits are Stage E prerequisites only.
Regional claims additionally need prerequisite G's prepared masks/metadata;
otherwise use its declared approximate/unavailable fallback and limit the claims.
Linux/CUDA and remaining budget are prerequisites for OWL-D execution, not for
starting DroneMegaDetector A–D. Unavailable inputs limit the corresponding lane
and claims without blocking other stages. The Stage A contact request for KAZA
training angle/optics remains an explicit follow-up until answered.
Task 4's documentation pass adds a dated findings section and changes the status
to `Approved; Stage A complete YYYY-MM-DD` only when Stage A's completion checks
have passed. If work is incomplete, use `Approved; Stage A partial/blocked` with
the outcome/date instead. Record remaining candidate limitations and do not imply
approval or completion of Stages B–E or production adoption.

## 7. Stage A findings — 2026-11-12

**Outcome:** prepare a separate DMD-only box/geometry contract investigation.
The [Stage B plan](../plans/2026-11-12-sparrow-stage-b-contracts.md)
implements that bounded first pass; Task 1 prepared local fixtures on 2026-11-12,
and Task 2 passed 46 synthetic geometry/accounting tests. Task 3's ordinary .2 CPU
probes succeeded, but .005 calls fail degenerate-box validation, also reproduced
on distributable synthetic controls. The paired tiling comparison is blocked;
no complete merged frame or quality result is claimed. See its execution
checkpoints and private report for evidence and gaps. Native numerical/
tiling equivalence remains explicitly untested until the native reference is run.
Stage A is complete. The user supplied a matching bundle byte size, successful
remote bundle checksum and extraction/verification output for all 171 expected
files. The agent checked complete path coverage against the frozen manifest.
A new external completion receipt records that evidence; the original
pending-storage record remains an unchanged historical snapshot.
Per-route `ready` means prepared for engineering contract checks; it does not
authorize Stage B, establish accuracy/parity or approve production adoption.

The private revision `2026-11-11-stage-a-r1` preserves 66 hashed source records,
five model/archive/manifest/label artifacts and the detailed report. Inventory
SHA-256: `d0451a35f78e1763b53c2abe7d1f9fcb3de05c70f428acffca6757183c0c3b9e`.
The 520478720-byte local TAR has SHA-256
`984558f6c2f1bf02cd9c55c6419dbdc77639ea034beb610fa5b5852869dd7ed4`.
All 171 checksum-covered files plus the checksum manifest were restored and
verified locally. The portable bundle excludes virtual
environments, downloaded interpreters and tool caches. Local restore results and
bundle digest are recorded outside the frozen root; a same-workstation rehearsal
does not alone satisfy independent backup/restore. That gate was subsequently
closed by the user's remote checksum and restore results. Later corrections
require a named new evidence revision; receipts must not alter the frozen files.
A fresh final review found and corrected a manifest-verification gap; a regression
now rejects coordinated source/restore edits, including a rewritten receipt,
against the unchanged TAR. The engine's separate `no_checksum` finding remains.

| Route | Contract-readiness decision | Remaining limitation |
| --- | --- | --- |
| DMD / SPARROW CPU | Ready | Separate plan/imagery authorization remains; no execution/parity/adoption claim |
| Native DMD reference | Blocked | Checkpoint/reference identified; native RF-DETR environment not provisioned/verified |
| Scoutbot v3 native | Blocked | Registered checkpoint file absent; artifact-specific weight rights unresolved |
| Native HerdNet, HerdNet/SPARROW, OWL, OWL-D, v3 ONNX/SPARROW | Deferred | Preserve exact-checkpoint rights, geometry, parent/export, hardware and budget conditions |
| WildlifeMapper, MMLA, DuckNet, DeepForest-bird | Excluded | Scope unchanged; literature comparison only where already recorded |

Verified DMD evidence:

- Zenodo [record 23992557](https://zenodo.org/records/23992557), zoo v0.33.0;
  ZIP SHA-256 `ad9b190dbf73efabb8b830073fa5d9852dac80ecb59b868303eb46a3a958fc58`.
  The acquired native [release v1.1](https://github.com/ConservationDronesAI/DroneMegaDetector/releases/tag/v1.1)
  checkpoint SHA-256 is `a50d654c2c5b2739bf0874450a834bcc2a6190eb72eba31f926294e3d2f44c01`;
  ONNX SHA-256 is `1f8a6d14c438b54f119f32b13f0ba736ade88937c71f70b8fb59a27d5a4b4883`.
  Supplied parent/output provenance matches those bytes; conversion is not reproduced.
- Python 3.11.15, CPU SPARROW 0.1.32 and ORT 1.25.1 installed in isolation.
  The wheel's zoo default is `23492166`, unlike pinned source `23992557`; use the
  explicit record and model directory. No native build-commit attestation was found.
- The unchanged manifest lacks ONNX checksum/size fields: the engine returns
  `no_checksum`, not `ok`. Publisher archive/checkpoint checks, the provenance ONNX
  hash and independent file hashes are separate coverage. A copied package was
  inspected under verified network denial; offline inference remains untested.
- The package declares FP32, static 1280-square ImageNet/RGB input, top 300,
  single-image resize and threshold 0.2. The pinned native batch script's tiled
  mode uses 100-pixel overlap, threshold 0.005 and merge NMS 0.5. Align settings
  and inspect graph contracts before comparing outputs; retain full-frame and
  externally tiled paths as separate configurations.

DMD's identified MIT artifacts permit this investigation under their attribution
terms. KAZA weight permission remains unverified independently of Scoutbot code.
Native HerdNet's collection CC BY versus model-specific noncommercial statements
remain unresolved; the general file is not established as an oblique-study model.
Restricted OWL/HerdNet variants cannot be unrestricted contractor defaults.
The KAZA/HerdNet contact requests remain unsent. Unknown training angle/optics
and the distinction between family/study evidence and exact weights remain explicit.

**Provisional ownership recommendation:** Scoutbot retains backend selection,
local registry binding, native KAZA behavior and CLI compatibility. Reusable
runtime-worker logic belongs in a `workflow-modules` importable package/engine
with a thin runner; wrapper-specific translation belongs in its adapters.
`pipeline-design` retains canonical point/provenance and WISDAM display-box policy.
Generic SPARROW packaging/conversion corrections belong upstream. Exact package
names and production ownership need review after B–E; no worker is implemented here.

The separate Stage B plan should cover authorized unlabelled frames and synthetic
dimensions/EXIF/labels/empty/error/edge/seam/dense-target checks, including DMD
full-frame versus outer-tile reconstruction. Use measured/approximate geometry
only when justified; otherwise mark regional behavior untested. No independent
animal labels are needed for these contract checks. Before native comparison,
provision/pin its environment separately. Point models, numerical tolerances,
offline inference, recovery and ecological transfer remain later-stage work.
The independent resume-identity bug remains open on Scoutbot's roadmap.

## 8. Stage B findings — 2026-11-12

The bounded DMD-only investigation recommends **do not adopt DMD/SPARROW yet**.
Ordinary .2 CPU calls and synthetic geometry/accounting checks pass, but .005
calls fail the entire image on degenerate normalized boxes. Three generated
synthetic controls reproduce this without private survey data. Paired tile sweeps
abort at their first tile; no complete merge, paired postfilter/count comparison,
native parity or accuracy result is claimed. This is an execution-contract blocker,
not a conclusion about the DMD model's detection quality.

The private final report and 20-capability inventory are under ignored
`notes/sparrow-investigation/2026-11-12-stage-b/`. EXIF pixel orientation remains
untested; explicit native-policy RGB derivatives are prepared. Camera geometry,
public real-image fixtures, native setup/parity, network-disabled inference and
recovery remain prerequisites. Matetsi and its derivatives/results stay internal;
externally reproducible experiments must run independently of it.

Ownership recommendation: Scoutbot keeps model selection and its external-cli
boundary; shared worker/engine logic belongs in `workflow-modules`; generic
decoder/export/package fixes belong upstream; canonical schema decisions stay in
`pipeline-design`. No production implementation or ownership approval is implied.
Four unsent synthetic/metadata drafts cover low-floor failure, `no_checksum`,
wheel/source catalogue mapping and EXIF-frame documentation. The latter two are
contract/release-mapping questions, not established current-upstream defects.
See the [Stage B closeout](../plans/2026-11-12-sparrow-stage-b-contracts.md#task-4-closeout--2026-11-12)
for final review, freeze and backup status. Fresh review found no critical/important
issues; 56 pure tests, 25 final evidence checks and all 280 manifest-covered file
checks passed. One minor hypothetical helper error-reason edge is documented and
deferred. The frozen inventory SHA-256 is
`3e6f2cc565084610d3440246a02378282dfb839fe7ee0bb4767511053afc80dd`;
file-manifest SHA-256 is
`eb73509cc8b6385cedc15755136f0821f732edc22b28283b8fedd91bc74d1777`.
An external receipt anchors the manifest; backup remains unverified/workstation-only.
These evidence checks do not pass the failed execution/adoption gate. Stage C
remains unstarted.

## 9. Stage C diagnostic closure — 2026-11-13

The user selected **close the current DMD/SPARROW lane and retain direct adapters**,
then authorized Task 5 closeout. Synthetic row diagnosis is complete; conditional
native/export comparison and diagnostic engine/tiling Tasks 3/4 were not executed.
Direct ONNX remains a possible separately scoped follow-up, not implemented or
approved support. No new backend/native allocation or cap increase was approved;
actual A/B focused effort and remaining budget remain unknown. D/E are deferred.

The private final report is `notes/sparrow-investigation/2026-11-13-stage-c/equivalence-report.md`.
Fresh final review found no critical/important issues; 34 pure tests, a strict
offline Sphinx build, 24 final evidence checks and all 94 covered file checks passed.
Inventory SHA-256: `a378b991bc4d89e3f04e2393b61025ba102dda2b9afa75b88a31811deeb7c32b`.
File-manifest SHA-256: `43dffd47533b441867e75d3f9c0552da69aec37b891d3b888e44b68039936d00`.
The external C receipt anchors its manifest; C backup remains unverified/workstation-only.
No Matetsi payload was processed in C; the Stage B private-backup gate remains.
No transfer, upstream submission, decoder patch, parity, quality or production
approval follows from closure. See the [Task 5 closeout](../plans/2026-11-13-sparrow-stage-c-equivalence.md#task-5-selected-closeout--2026-11-13)
for the selected disposition and evidence identities.

## Appendix A. Metadata and geometry preparation

### Candidate training inventory (Stage A)

For each exact checkpoint, record training angle (degrees off nadir, convention,
range, and source), platform, sensor make/model and physical dimensions, source
pixel dimensions, lens/focal length and distortion model, acquisition height, and
GSD/local-resolution range. Mark undocumented values **unknown**; keep source,
confidence, and inference separate. Record the project-contact request for KAZA
values without treating Matetsi acquisition facts as its training provenance.

### Geometry prerequisite G (outside Stage E's allocation)

First audit available Matetsi events, EXIF, rig/mount records, and attitude/terrain
inputs, with an initial cap of half a day. Select a feasible tier and record the
remaining preparation estimate separately before doing that work. Do not assume
GPS-linked events contain camera attitude. Reconstructing missing attitude,
calibrating optics, or building a new projection pipeline is a separately scoped
task, not an implicit prerequisite funded by the five-day investigation cap.

Prepare one per-frame manifest and any masks/crops before regional analysis.
Record image hashes/dimensions, angle source and uncertainty, AGL, sensor physical
and pixel dimensions, focal length, resizing/cropping, distortion treatment,
habitat/occlusion, label provenance, and training-overlap status per checkpoint.
Estimate near/far local ground resolution in both image directions only where
inputs support it, with projection/terrain assumptions and uncertainty. Missing
values remain unknown, not a nominal whole-image GSD.

| Tier | Available evidence | Permitted analysis |
| --- | --- | --- |
| Measured geometry | Sufficient camera/attitude/height/terrain information for documented projection | Predeclared near/mid/far masks and local-resolution estimates with uncertainty. |
| Approximate geometry | Documented mount angle and confirmed image orientation; incomplete per-frame attitude | Approximate near/mid/far masks with mount/terrain assumptions and limitations recorded. Local resolution may remain unknown. Label regional results approximate; do not claim measured ground distances. |
| Unavailable geometry | Neither tier can be justified | Full-frame metrics and synthetic/image-space seam diagnostics only; depth-region metrics untested and local resolution unknown. |

For each mask, retain its source frame, pixel coordinates, orientation, tier,
assumptions, and crop offsets. A generic image partition without evidence of
viewing/depth orientation is an image-space diagnostic, not a near/far mask.
Compare candidates with identical masks; keep approximate and measured results
distinguishable and avoid precision beyond the input evidence. Stage B can use
approximate masks or the unavailable fallback without waiting for reconstruction.

## Appendix B. Intended use and licensing inventory

Define intended users/use cases, including commercial survey contractors if OSW
is to support them. Separate permission for this research from compatibility
with the production audience. For each code/weight/export/backbone artifact,
record license/source, attribution/share-alike conditions, redistribution and
pre-staging permissions, commercial-use conditions, and login/click-through terms.

CC BY-NC-SA OWL/OWL-D/HerdNet weights (HerdNet: publisher record conflicts;
unresolved) cannot be an unrestricted default for that audience merely because
their code is MIT. Preserve the competing HerdNet statements from §2 and seek
clarification rather than treating either label as resolved. DroneMegaDetector is the permissive
external candidate; verify KAZA weight permissions independently of Scoutbot's
Apache-2.0 code license. Retain any narrower permitted audience in the decision.
The Stage A access checks and §5 adoption gate apply regardless of this inventory's
completeness; successful download or inference does not establish permission.
