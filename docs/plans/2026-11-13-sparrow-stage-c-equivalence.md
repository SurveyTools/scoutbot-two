# Stage C: diagnose first, then decide whether to continue

> **For agentic workers:** Use superpowers:executing-plans inline.
> Stop at every task's user-review gate. User handles all Git mutations.
> This is a proposed runbook; no execution is authorized by its existence.

**Date:** 2026-11-13
**Status:** Closed/frozen 2026-11-13 by user decision: retain direct adapters; no new native/backend budget. Tasks 1/2/5 complete; conditional Tasks 3/4 not run. Evidence verified; backup remains unverified/workstation-only. No further work authorized.
**Topic:** Cheap decoder diagnosis and a budgeted backend decision before native setup.
**Goal:** Identify the rejected ONNX rows, then decide whether further equivalence
work is worth doing for SPARROW, direct ONNX, or native DMD.
**Architecture:** New ignored C evidence root; frozen A/B remain immutable. Task 1
uses the existing CPU ORT runtime and project image tools, with no torch setup.
Native/export validation is conditional on an explicit continuation decision.
**Spec:** [Investigation design §4C/§5](../specs/2026-11-11-sparrow-backend-investigation-design.md),
[Stage B closeout](2026-11-12-sparrow-stage-b-contracts.md#task-4-closeout--2026-11-12).

## Decision and budget

Stage B's failed gate is a reason to stop or pivot, not an automatic mandate to
spend another 1.5–2 days building a native environment. Retaining direct adapters
is the leading provisional outcome. Task 1 supplies a cheap diagnosis; Task 2
chooses the next path. Neither installs torch or starts native/export comparison.

| Path after diagnosis | Benefit | Remaining obligations |
| --- | --- | --- |
| Close C as a diagnostic lane and retain direct adapters | Preserves evidence and avoids an engine layer with a failed required contract | Does not establish native DMD support or numerical equivalence |
| Wait for an upstream invalid-box-policy answer | Avoids owning a divergent engine policy | No automatic issue submission or assumption upstream will change |
| Investigate direct ONNX with ORT | Uses the permissive packaged export without torch at runtime; bypasses SPARROW's decoder | Own preprocessing, invalid-box policy, tiling, merging, accounting and recovery; export fidelity still needs validation |
| Continue native/export comparison | Useful evidence for either SPARROW or direct ONNX, and a possible native fallback | Conditional Tasks 3–5, public/internal scope and budget must be approved |

A patched-engine lane is a separate possible follow-up, not part of this plan.
Direct ONNX is an investigation option, not a production implementation approval.

The original **five focused engineering days across A–E remains the cap**.
Task 1 is capped at **two focused hours**, retaining fresh runtime-file checks;
Task 2 is a short decision/report step.
Before continuing, reconstruct actual A/B effort from available records and user
input. Session timestamps are not reliable focused-effort measurements; record
unknowns instead of claiming a precise overrun or remaining balance.

At Task 2, write an explicit remaining allocation. Conditional native/export work
may still need 1.5–2 days; it cannot be approved implicitly on top of D/E. Defer
D/E or optional lanes, reduce C's scope, or obtain an explicit cap revision.
Public-fixture rights search is capped at 30 minutes in conditional Task 3.
Time exhaustion produces a bounded diagnostic result, not expanded scope.

## Backup gate: before any Matetsi copying or processing

- [ ] Arrange a user-selected independent **private** backup of Stage B portable
  evidence and its external receipt. No target/scope is assumed and no transfer
  is authorized by this plan. The source Matetsi drive is not needed.
- [ ] Verify the copied manifest digest against the external receipt, then all
  280 covered file hashes from that independent copy. Record completion evidence
  in a new receipt outside frozen B; do not rewrite B's workstation-only snapshot.
  Keep that receipt independently. Prefer a copied-root checksum/restore check,
  not merely a successful copy command or backup-service setting.
- [ ] Require that evidence before Tasks 3/4 use, copy or process any Matetsi
  original, derivative, GPS table or private result. Synthetic-only Tasks 1/2 may
  proceed with explicit execution authorization, recording the unresolved backup
  state. They may inspect provenance/receipt metadata but must not copy or process
  Matetsi payloads. This exception does not establish backup completion or allow
  private inputs into the diagnostic lane.

## Global constraints and identities

- Planning performs no installs, export, checkpoint loading or inference.
  Preserve the reduced DMD-only scope, all rights restrictions and unresolved KAZA
  release-weight permissions. Nothing is submitted, deployed or adopted here.
- Frozen B inventory SHA-256:
  `3e6f2cc565084610d3440246a02378282dfb839fe7ee0bb4767511053afc80dd`.
  Manifest SHA-256:
  `eb73509cc8b6385cedc15755136f0821f732edc22b28283b8fedd91bc74d1777`.
  Read its external receipt and `handoff/stage-c.json`; preserve historical handoffs.
- Checkpoint SHA-256:
  `a50d654c2c5b2739bf0874450a834bcc2a6190eb72eba31f926294e3d2f44c01`.
  Packaged ONNX SHA-256:
  `1f8a6d14c438b54f119f32b13f0ba736ade88937c71f70b8fb59a27d5a4b4883`.
  Native script is `src/inference-batch.py` at
  `2c12b77959224a2b866a75e22ca9beb6da083259`. Catalog parent
  `04f7acb0e0ce1df56882c0403228e170b72a50e5` has README-only differences.
- No mutation of product code/dependencies, existing environments, registry,
  upstream checkout, model package or frozen evidence. Use `uv`; reused runtimes
  use `--no-sync`, private cache/model roots and `PYTHONDONTWRITEBYTECODE=1`.
  uv's offline mode is not network-disabled inference evidence.
- Explicit CPU/FP32; no automatic MPS, FP16, compilation or newer-version fallback.
  Local hardware is M4/48 GB. Native APIs/device controls must be inspected at the
  pinned version if Task 3 is approved. No Linux/CUDA host is required initially.
- Required floor is .005. A separately labelled **actual .2 engine run** is allowed
  for diagnostics, not as a substitute for a failed .005 result. Postfilter stored
  candidates at .2/.5 where available; failed calls have no candidates or cap count.
- Matetsi and derivatives/results/metadata are private and optional. Generated
  controls support public row diagnosis; public real-image equivalence needs
  suitable image rights. A tolerance derived from Matetsi is **internal-only** and
  must never become a dependency of public tests, benchmarks or reproducibility.
- Preserve raw tensors/rows before clipping/filtering; retain every request ID.
  Failure is not empty. Do not promote the private B helpers as production code.
  No labels or quality claims; Stage E's calibration/held-out split stays separate.

## Files and interfaces

After execution authorization, create a fresh synthetic-only ignored
`notes/sparrow-investigation/<date>-stage-c/` (`<C>`); no overwrite.
Do not add Matetsi inputs until the backup gate above is satisfied.

| Path beneath C | Responsibility |
| --- | --- |
| `inventory.json`, `fixtures.json`, `decision.md` | Identities, scope, budget and explicit continuation decision |
| `scripts/{diagnose_rows,verify}.py`, `scripts/decoder_rules.py`, `tests/` | Small diagnostic runner, exact decoder predicate and known-answer tests |
| `raw/onnx/`, `diagnostics/`, `sources/` | Saved input tensors/outputs, rejected rows, preprocessing and pinned/current-upstream snapshots |
| Conditional `runtime/native/`, `runtime/*.lock`, `scripts/{native_reference,engine_probe,compare}.py` | Native reference and comparisons only after Task 2 authorization |
| `reference/tolerances.json`, `comparison.json`, `equivalence-report.md` | Frozen scoped reference envelope and discrepancy verdicts |

Executables take C root as their sole argument and read frozen per-run configs.
`decoder_rules.py` exposes `inspect_rows(output: ndarray, threshold: float) -> dict`:
per-row decisions, first fatal row and all independently invalid boxes. Distinguish
the actual short-circuiting engine trace from a diagnostic census of later rows.
Do not invent query IDs missing from packed output.

## Review focus

1. Follow the decoder's exact float32 arithmetic/check order, including checks
   before the threshold; approximate image preprocessing must be labelled.
2. A higher-floor success cannot pass the required floor or eliminate mixed-batch
   image-loss risk. Every input must reconcile against returned results.
3. Backup completion must precede private-data work; the go/no-go budget decision
   must precede native setup and expensive comparison.
4. Rank alignment and tolerances must not conceal top-k membership changes, ties,
   invalid boxes or version drift.
5. Public row diagnosis must be independent of Matetsi; internal-only tolerances
   and unavailable public real-image coverage must be declared before comparison.

## Task 1: Two-hour ONNX row diagnosis and upstream check

**Consumes:** frozen model, three failing generated controls,
existing Stage A CPU ORT/numpy and project Pillow. **No native RF-DETR environment.**

- [x] Record authorization, available backup receipt or pending-backup limitation,
  current protected state and exact
  artifact hashes. Recheck covered runtime files/fingerprints before reuse. Copy
  only generated controls/model inputs needed for this diagnosis into C.
- [x] Snapshot pinned decoder/preprocessing source and tests. Check **current**
  upstream default branch through a read-only API/source fetch, recording URL,
  commit SHA and access date. Diff the invalid-box rule and relevant tests since
  `a04627eb92bd10ddc7e9e236ec5a2b575655e455`; do not pull into the existing checkout.
  Changed source is not proof of a fixed/released wheel; record release mapping
  and compatibility as unknown unless established. No network access means this
  comparison is unverified, not unchanged.
- [x] Test the exact decoder predicate before implementation: finite/score checks
  precede threshold filtering; for retained rows convert cxcywh in float32, clamp
  to [0,1], then reject zero/reversed area. Include fully off-image, zero width/
  height, negative size, boundary-touching, below-floor and invalid-score cases.
  Preserve the later nonnegative/integral class-ID validation and the final sort/
  cap order as well; do not reinterpret every possible failure as a box error.
- [x] Decode each failing synthetic PNG/JPEG and build the configured RGB NCHW
  ImageNet tensor without torch. Reconstruct **non-antialiased** half-pixel float
  bilinear/normalization (`bilinear_2x2_f32` in the pinned snapshot)
  from pinned source with known-answer constant/ramp/border tests; do not substitute
  Pillow's default resize and call it engine-identical. Save bytes, tensor hash,
  operation order and all preprocessing uncertainty. If exact reconstruction is
  unavailable within the two-hour cap, label the trace as approximate/unresolved; do not
  infer exact engine rows from an unvalidated tensor.
- [x] Run the packaged ONNX directly in existing CPU ORT on the three controls,
  with an outer 300-second deadline. Save the full [1,300,6] output and identify
  row/rank, class, score, original centre/size, pre-/post-clamp corners, first fatal
  row and invalid-row counts at .005 and .2. Report fully outside versus zero-size
  cases separately instead of assuming the exact distribution beforehand.
- [x] Explain which rows the .2 filter removes and whether their absence accounts
  for B's observed success. Preserve the production implication: one bad retained
  row can discard an image in a mixed batch; warnings do not replace request/result
  accounting. The blank's 300-count result is one observed control, not evidence
  that every low-floor image saturates the cap.

**Gate:** stop after two hours with a row-level diagnosis or explicit missing evidence.
No torch setup, fix or repeated full-engine failure sweep. Suggested commit:
`Record packaged ONNX invalid-box diagnosis and upstream policy status`.

## Task 2: Go/no-go and remaining-budget decision

- [x] Summarize the failure mechanism, upstream status, production image-loss risk
  and remaining unknowns. Distinguish a cause shown by source from the actual
  offending graph rows established by Task 1.
- [x] Record actual/estimated A/B/C effort and unknowns, remaining five-day budget,
  and what would be deferred. Do not retain full C plus D/E allocations if they
  exceed the cap. No native setup until the user chooses a path and allocation.
- [x] Present the four paths above. Recommend retaining direct adapters unless
  there is a concrete reason to continue engine work. Direct ONNX deserves a
  separate comparison: its torch-free runtime may be useful, but OSW would own
  invalid-box policy, preprocessing, tiling and recovery. Do not silently choose
  skip-invalid behavior before comparing native semantics.
- [x] Write `decision.md` with one of: close diagnostic lane; wait for upstream
  answer; propose direct-ONNX pivot; continue conditional reference comparison.
  Prepare an unsent upstream update if useful; sending requires explicit instruction.
  If stopping/waiting, perform Task 5 closeout now, leaving Tasks 3/4 untested.
  User selected closure and authorized Task 5; choice is recorded in `decision.md`
  and `checks/task2-user-decision.json`. No native/backend allocation was approved.

**Gate:** explicit user path/budget decision. Suggested commit:
`Document Stage C backend go-no-go and remaining investigation budget`.

## Task 3 (conditional): Native/checkpoint-to-ONNX fidelity

**Not executed:** user selected diagnostic closure at Task 2; this task is not authorized.

**Purpose:** reusable evidence for either direct ONNX or SPARROW; not a backend adoption.

- [ ] Before selecting/copying/processing Matetsi inputs, verify the Stage B backup
  gate. Pending backup permits only a synthetic/public lane, not private fallback.
- [ ] Time-box public real-image rights checks to 30 minutes before environment
  work. Freeze at most four suitable images, or explicitly choose a Matetsi-only
  real-image lane with **internal-only tolerance/report**, public real-image parity
  untested. Generated public controls remain a separate diagnostic lane. Do not
  infer image rights from a repository's code licence.
- [ ] Prefer the publisher-recorded stack: RF-DETR **1.11.2**, torch **2.14.1**
  (publisher CUDA build `+cu130`), ONNX **1.23.2**, ORT validation **1.31.0**, opset 17,
  TorchScript exporter `dynamo=False`, constant folding on, no simplification/FP16.
  Check macOS arm64 build availability first. Pin compatible torchvision and
  Supervision (native lower bound `>=0.30.6`) plus the full resolved stack.
  Record every build/version deviation and its effect on attribution; no claim
  that a macOS CPU stack reproduces the CUDA export environment exactly. Keep
  existing SPARROW/ORT **1.25.1** baseline separate. Unavailable required versions
  trigger review rather than an unrecorded fallback.
- [ ] Build only a new C-native environment. Assert CPU/eager/FP32/batch one and
  no checkpoint substitution after loading. Inspect actual 1.11.2 APIs rather than
  current documentation. Record seeds, threads/determinism and a 300-second smoke.
- [ ] Record the native RF-DETR 1.11.2 resize call, backend, interpolation,
  **effective antialias argument/default**, and source location, plus dtype and
  normalization order. Do not infer antialias behavior from the name "bilinear".
  Contrast with the packaged engine's non-antialiased half-pixel resize. Retain
  native defaults as one configuration; any matched-resize variant is separately
  named and hashed, never a silent change to the native reference.
- [ ] Feed the **same saved tensor** to native checkpoint-side wrapper and packaged
  ONNX; preserve pre-decoder outputs and top-k keys where available. Reconstruct
  sigmoid/global query-class top-300 from the pinned implementation; record whether
  the publisher wrapper was obtained or independently reconstructed. A local export
  gets its own identity and never replaces the supplied graph.
- [ ] Compare by rank/class first, using genuine wrapper top-k identities where
  available. Packed ONNX lacks query indices: do not invent them. Mark rank/tie/
  membership mismatches; use class-wise one-to-one Hungarian assignment only on
  the residual rows when needed. Lock SciPy only if used. Flag local ambiguity
  when the two best admissible costs differ by at most a predeclared epsilon;
  this is a heuristic flag, not enumeration of all globally equal assignments.
  Test rank shuffle, changed class, close neighbors, ties and unmatched rows.
- [ ] Run once plus **one repeat** for a determinism check. Extra repeats require
  observed instability, not ritual. Derive spatial/score tolerances from justified
  reference differences, isolate version drift and rank/membership effects, then
  confirm on predeclared untouched fixtures. Reject unexplained systematic errors;
  do not simply accept the largest observed discrepancy. Freeze lane-specific
  tolerance/config/fixture hashes before engine comparison. No positive/reference
  coverage or justified envelope means no parity pass.

**Gate:** scoped fidelity result or failed reference gate, useful to either backend
option. Suggested commit: `Record scoped checkpoint-to-ONNX fidelity evidence`.

## Task 4 (conditional): Diagnostic engine comparison and tiling scope

**Not executed:** user selected diagnostic closure at Task 2; this task is not authorized.

- [ ] Enforce the backup gate before using private images/results in this task.
- [ ] Run a separately labelled **.2 engine diagnostic** on predeclared identical
  file bytes, compared with the reference tensor/direct ORT path. This is new
  information about decoding/resize/postprocessing even while .005 remains broken.
  Track raw results, dimensions, box/score/class changes, unmatched rows and
  threshold crossings. Higher-floor success cannot pass the .005 gate.
- [ ] Separate tensor-identical export differences from file preprocessing effects
  and decoder policy. .2 still filters candidates, so matched-result differences
  localize only the combined file/decoder path unless intermediate tensors are
  captured. Never claim those effects were individually isolated without evidence.
  Include antialias, interpolation/backend, dtype and normalization order in this
  attribution. Heavy full-frame downscaling (roughly 6.5x horizontally for the
  selected 8256-pixel originals) may amplify antialias differences; report tensor
  differences separately from checkpoint/export error. The publisher's .2 parity
  record at unstated image sizes does not validate .005 or this downscaling regime.
- [ ] Reuse B's unchanged .005 failure evidence; repeat only for a new question,
  upstream/version change or reproduction gap. Any changed engine gets a separate
  identity/lane and prior approval, never overwrites the baseline.
- [ ] Only if authorized and within remaining budget: compare native/selected
  candidate source-sized tiles on at most two predeclared frames, 30-minute cap.
  Instrument actual pinned Supervision origins/NMS/tie order at 1280/100/.5;
  B's grid is experimental, not assumed identical. Store candidates before merge,
  postfilter at .2/.5 where .005 records exist, and report every expected tile.
  No complete output from a partial sweep. Paper-style 400 overlap is separate.
- [ ] Direct ONNX, if selected, first needs a documented/tested invalid-box and
  score policy; a diagnostic row filter is not automatically a production decoder.
  Defer adapter/worker implementation, offline/recovery and quality assessment.

Suggested commit: `Document diagnostic engine effects and selected tiling limits`.

## Task 5: Close the chosen lane and preserve evidence

- [x] Report verified/failed/unsupported/untested per effect and public/internal
  lane. Retain B's do-not-adopt-yet verdict unless new evidence passes its gates.
  Distinguish a direct-ONNX proposal from implemented/adopted support.
- [x] Update plan/spec with sanitized findings and the actual budget decision;
  review product docs/roadmap/changelog, recording why unchanged if appropriate.
  Preserve the separate resume-identity item and ownership/point-schema decisions.
- [x] Run focused pure tests, hash/JSON/reference/protected-state checks and
  `git diff --check`; seek one fresh final read-only review. Freeze one manifest
  and one external receipt with actual backup state. No mutation of A/B or claim
  that their backup covers C. No transfers or issue submissions by inference.
- [x] Stop at the chosen gate. Stage D/E, any new engine fix, production decoder,
  external submission and implementation need their own authorization and budget.

Suggested commit: `Close the bounded Stage C investigation and decision`.

## Planning review

This revision addresses the Stage B/Stage C review without new experiments.
Backup blocks private-data work; synthetic-only diagnosis precedes native setup;
Task 2 enforces
the five-day cap. Direct ONNX is explicit. Conditional native fidelity remains
valuable across backend choices; .2 engine diagnostics do not waive the low-floor
gate. Stack targets come from frozen CONVERSION.md/SOURCE_ARTIFACT.json, not
unversioned current docs. Current-upstream checking belongs to Task 1 and has
not yet been performed or claimed. Frozen B's report/cause-unknown snapshot remains
historical: record new row evidence and backup confirmation outside that root.
Re-review restored native/engine antialias attribution and raised Task 1's cap
to two hours without weakening fresh runtime verification. Backup may remain
pending for synthetic-only Tasks 1/2; it remains mandatory for Matetsi work.

## Task 1 execution checkpoint — 2026-11-13

User authorization: “Proceed with the first steps of the plan.” Executed Task 1
only; stopped before Task 2's path/budget decision. Evidence is private under
`notes/sparrow-investigation/2026-11-13-stage-c/`; no Matetsi payload was accessed,
copied or processed. Runtime checks passed for 331 wheel files and three native
fingerprints; no install, torch/native setup, upstream checkout mutation or submission.

Source-compatible NumPy preprocessing and direct ORT expose zero boxes above .005:

| Generated control | First fatal row (zero-based) | Score | Invalid-box independent census |
| --- | ---: | ---: | ---: |
| Landscape PNG | 99 | 0.0050897598 | 1 |
| EXIF-1 JPEG | 53 | 0.0061631203 | 40 |
| Large PNG | 30 | 0.0093699694 | 238 |

All observed invalid boxes are already zero before clamping; no fully-outside case
was found in these runs. At .2 these invalid candidates are filtered and no row is
retained. Later-row census is distinct from the engine's first-error short circuit.
These are exact predicate results on C's saved direct-ORT tensors, **not bit-verified
historical engine input/output**. JPEG decoder differences remain possible.

Read-only upstream `main` at `43ac26978f815b488872c4604babe80cbe5741be` on 2026-11-13
has the same complete decoder/CPU preprocessing source as the pin, ignoring snapshot
terminal-newline formatting. No policy change found; released-wheel fix status
was not established. Twenty-four tests failed before implementation then passed;
protected-state/hash/accounting checks and the raw per-row report are retained.
Total Task 1 wall time was about 457 seconds, not a reconstructed focused-effort
estimate for A/B. C is not finally frozen/backed up. Stage B backup remains pending.

Task 1 inventory SHA-256:
`47868a77638f3ec4aee5c7ea39ae8008b1bc272a83a631f01c4ed25cb3fc9919`.
Report: `task1-report.md`; handoff hashes: `checks/task1-handoff.json`.
Product docs/changelog/RST remain unchanged: only private synthetic diagnostics
and investigation documentation changed. Stop for review before Task 2.

## Task 2 decision checkpoint — 2026-11-13

User authorized Task 2 preparation. Private `decision.md` recommends stopping the
current DMD/SPARROW backend lane and retaining direct adapters, with any further
direct-ONNX/native fidelity work separately scoped and budgeted. This is a
recommendation, not a recorded user choice or implementation approval.

`budget.json` distinguishes original allocations from unknown actual effort.
Expanded conditional C (1.5–2 days) plus D/E (2.5 days) totals 4–4.5 days, exceeding
the original 3.5-day post-A/B allocation before extra diagnosis/closeout. Actual
A/B focused effort and actual remaining balance remain unknown; user estimate
requested. No new native/backend allocation is approved. Deferral of D/E and
optional lanes is recommended rather than a silent cap expansion.

Four concrete options, implications, failure evidence and residual uncertainty
are recorded for review. No new inference, installation, source/engine fix,
private-payload processing, transfer or upstream message occurred. Historical
Task 1 inventory is preserved in `checks/task2-before-inventory.json`.
Decision/invariance verification passed 14/14; product docs/changelog/RST remain
unchanged. Stop at the explicit user path/budget gate before Task 3 or Task 5.

## Task 5 selected closeout — 2026-11-13

User instruction: “record that recommendation and perform Task 5 closeout.”
The selected decision is to close the current DMD/SPARROW lane and retain direct
adapters. Task 2's pending proposal/inventory/budget are preserved as historical
snapshots; the explicit choice is a new record. No direct-ONNX/native follow-up,
decoder fix, cap expansion, submission or transfer is approved. D/E and optional
lanes are deferred; conditional Tasks 3/4 remain untested, not passed.

The private final `equivalence-report.md` distinguishes verified synthetic row
diagnosis, failed pinned low-floor execution, and untested native/export fidelity,
native antialias, actual engine pixel/tensor identity, quality and recovery. No
new inference or private payload work was done in closeout. The full pure suite
passes 34/34, including reused evidence-manifest tampering tests. Ownership,
WISDAM/point-schema constraints, KAZA rights and the resume-identity item remain open.

Actual A/B focused effort and remaining balance remain unknown; no new native/
backend allocation is approved. C evidence is private and backup remains unverified.
Fresh read-only final review found no critical/important issues. One stale pending-
gate phrase was corrected before freeze. The roadmap now records diagnostic closure
while retaining the separate resume bug. A strict offline Sphinx HTML build passed;
the initial ignored CLI dictionary override/inventory-fetch warnings are retained
alongside the corrected successful programmatic build record.

Frozen revision: `2026-11-13-stage-c-r1`. All **94** manifest-covered files passed
independent `shasum -a 256 -c checks/files.sha256`; final read-only verification
passed **24/24**, and the complete private pure suite passed **34/34**.

- Inventory SHA-256: `a378b991bc4d89e3f04e2393b61025ba102dda2b9afa75b88a31811deeb7c32b`.
- File-manifest SHA-256: `43dffd47533b441867e75d3f9c0552da69aec37b891d3b888e44b68039936d00`.
- Report SHA-256: `1c0a74fbbe31807d3295dee8aa8e2a89b2b537e1fd53fc04e3eebae457045a3a`.

One external closing receipt lives at
`notes/sparrow-investigation/transfers/2026-11-13-stage-c-r1.receipt.json`, with
postfreeze verification beside it. Retain that receipt independently when copying
private evidence. Tool caches/bytecode and the manifest itself are excluded from
coverage; the receipt anchors the manifest. No environment, tar, transfer, independent
restore or backup is claimed. Corrections to frozen C require a new revision.
Direct ONNX remains an unapproved follow-up option; parity, D/E and production
gates did not pass. Stop here; no new backend/native work or submission is authorized.
