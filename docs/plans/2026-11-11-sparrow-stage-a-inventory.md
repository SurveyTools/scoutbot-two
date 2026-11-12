# SPARROW Investigation Stage A Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans for
> inline execution, or superpowers:subagent-driven-development if the user chooses
> delegation. Steps use checkbox (`- [ ]`) syntax for tracking.
> Repository rules override template git steps: the user handles staging, commits,
> pushes, and tags. Stop at each task's review checkpoint with a suggested commit
> message; do not proceed to the next task until the user has reviewed the result.

**Status:** Tasks 1–4 and Stage A complete 2026-11-12. Remote bundle checksum and all 171 restored-file checks passed in user-provided terminal evidence, matched against the frozen manifest. Stage B unstarted.

**Execution authorization and completion:** The user authorized Tasks 1–4 in
sequence while backup details remained pending. Those exceptions covered only
the respective inspection/acquisition/local-finalization scopes. The user then
backed up notes remotely and supplied a successful bundle checksum and all 171
restored-file results; these close the completion gate. Approvals/digests and
external completion receipts preserve the history without modifying frozen r1.
No Stage B execution or agent-initiated remote access/transfer is authorized.

**Goal:** Produce an auditable Stage A inventory and a per-candidate readiness
decision, with DroneMegaDetector artifacts prepared for Stage B where available.

**Architecture:** Keep source snapshots, model artifacts, and an isolated CPU
runtime in the repository's already-ignored `notes/` directory. Keep the detailed
report there and summarize verified findings into the investigation spec, using
the existing `docs/specs/` convention. This is an investigation runbook,
not a production adapter, model registry extension, or new tooling package.

**Tech Stack:** Existing Scoutbot environment; separate Python 3.11 environment;
`uv`; pinned `sparrow-engine==0.1.32`; standard-library JSON/TOML/ZIP/hash inspection;
GitHub release metadata; Zenodo model-zoo record `23992557` (v0.33.0).

**Spec:** [Investigating SPARROW-Engine as a Scoutbot backend](../specs/2026-11-11-sparrow-backend-investigation-design.md),
Stage A, candidate order/exclusions, licensing gate, and Appendices A/B.

## Global constraints

- This plan covers Stage A only. No predictions, ONNX export, GPU benchmarking,
  geometry reconstruction, region masks, or Stage B–E implementation.
- Default model acquisition is **DroneMegaDetector only**, source checkpoint and
  SPARROW package. Inspect an existing KAZA cache read-only. Do not fetch all zoo
  models or download the 3 GB OWL-D package as part of the primary lane.
- Do not change `pyproject.toml`, `uv.lock`, Scoutbot's `.venv`, upstream checkouts,
  the user's model registry, or default model caches. No source builds to rescue
  unavailable runtime wheels within this stage.
- Python commands use `uv run`; environment management uses `uv venv` / `uv pip`.
  Every isolated runtime command selects its interpreter explicitly.
- Export `SPARROW_ENGINE_MODEL_DIR="$SCOUTBOT_A_ROOT/models"` for every isolated
  command, including imports and verification, and also pass the model directory
  explicitly where supported. Preserve the prior environment value in private
  before-state evidence; do not let defaults reach `~/.sparrow-engine/models`.
- Runtime, catalog, model-package, and source-reference versions are separate.
  Keep reviewed pins unless a discrepancy is recorded and reviewed; no silent bump.
- Restricted candidates may be documented without being downloaded or run.
  Research permission and production compatibility are separate decisions.
- Unknown training angle/optics must stay unknown. No contact messages are sent
  automatically; prepare a request for the user to route.
- Public evidence contains no credentials, personal contact details, absolute
  workstation paths, survey locations, imagery, or model binaries.
- Private evidence is ignored by Git. Backup details were **pending at freeze**;
  the user has supplied a remote bundle listing and successful checksum output;
  all 171 remote restored-file checks also passed. Preserve the frozen
  `backup_destination: pending` snapshot;
  new agent remote actions require a specified target/scope. The completion
  verification is recorded externally. Tasks 1–4 exceptions are recorded above. Use the
  backup/transfer procedure below,
  never an assumed cloud destination or an implicit copy to another local folder.
- Stage A is provisionally **half a day (four focused hours)**: approximately
  45/90/60/45 minutes for
  Tasks 1–4. Pause for review between tasks. Network/environment failures produce
  an evidence-backed blocked result instead of unbounded setup work.

## File map

Create during execution:

| Path | Responsibility |
| --- | --- |
| `notes/sparrow-investigation/2026-11-11-stage-a/` | Private evidence root; fresh directory, never overwrite an earlier run. Already covered by `notes/` in `.gitignore`. |
| `<root>/inventory.json` | Sources, artifacts, runtime identity, candidate rows, evidence references, unknowns, and decisions. Investigation-local `format_version: 1`; no new OSW schema ID. |
| `<root>/sources/` | Exact source excerpts, upstream notices, release/catalog metadata, license evidence, and acquisition timestamps. |
| `<root>/archives/` | Original downloaded ZIP/checkpoint bytes with acquisition metadata; retain for transfer/reverification. |
| `<root>/models/DroneMegaDetector/` | Extracted SPARROW runtime package, separate from all existing caches. |
| `<root>/runtime/` | Dedicated environment, private downloaded Python, tool cache, hashed dependency lock and inspection results. Interpreter/venv/tool caches are machine-specific and excluded from the portable bundle. |
| `<root>/checks/` | Package inspection, verification and offline metadata-check results; preserve any one-off scripts used to generate evidence. |
| `<root>/contact-request.md` | Draft questions for KAZA training provenance; delivery status remains `not_sent`. |
| `<root>/stage-a-report.md` | Detailed local Stage A findings, evidence levels, per-candidate decisions, and Stage B handoff; sanitized by default. |
| `<root>/storage-plan.json` | User-selected private backup target, owner, approved transfer scope, and restore procedure; destination is pending until selected. |
| `notes/sparrow-investigation/bundles/<run>-<revision>.tar` and `.sha256` | Portable frozen evidence bundle and its digest, outside the evidence root to avoid recursive inclusion. |
| `notes/sparrow-investigation/transfers/<run>-<revision>.json` | Backup/restore receipt, outside the frozen bundle so writing it cannot change the inventory digest. |
| `docs/specs/2026-11-11-sparrow-backend-investigation-design.md` | Durable sanitized summary of verified Stage A findings and the inventory digest, added during the final documentation pass. |

Modify during execution: this plan's checkboxes and, in the final documentation
pass, a sanitized findings summary and supported corrections in the spec. The existing
resume-identity roadmap item is independent and stays open.

## Evidence interfaces

Task outputs use these records inside `inventory.json`:

- `sources[]`: `id`, `repo_or_url`, `commit_or_release`, `accessed_at_utc`,
  `relative_snapshot_path`, `sha256`, `status`, `notes`.
- `artifacts[]`: `id`, `candidate_id`, `relative_path`, `source_id`, `bytes`,
  `sha256`, `publisher_checksum` (algorithm/value/source or null),
  `verification_status`, `role` (checkpoint, archive, manifest, labels, library).
- `runtime`: interpreter/version/platform, distribution versions, environment
  lock hash, module/native-library hashes, available providers, requested provider,
  **`actual_inference_provider: null`**, and inspection result. Do not infer GPU
  execution from provider availability.
- `candidates[]`: `id`, family, route, exact artifact/package identity, optional
  `remote_checkpoint` (publisher record/file URL, filename, license evidence,
  published bytes/checksum, access date; no claimed local fingerprint), native
  geometry and score semantics, effective preprocessing/tiling/postprocessing,
  training inventory (Appendix A), intended use/license assessment (Appendix B),
  source-to-export mapping status/evidence, `stage_b_decision`, `reasons`,
  `evidence_ids`, `unknowns`, and `later_stage_limits`.
- `stage_b_decision`: `ready`, `blocked`, `deferred`, or `excluded`. Every decision
  names evidence; `ready` means ready for contract checks, never accurate or adopted.

Use UTC timestamps with offsets. Missing facts are null with an explicit unknown
reason, not empty strings or guessed defaults. Evidence paths are relative to the
private root; the durable spec summary cites public URLs, source commits, and
artifact hashes. A metadata-only remote checkpoint is not an acquired artifact.

## Review focus

1. A pre-existing package without a checksum stamp must not become verified just
   because the downloader skips it: use a fresh destination and inspect actual bytes.
2. A catalog/template or old source commit must not substitute for the installed
   package's manifest, labels, precision, and postprocessing.
3. MIT framework code must not be treated as permission for restricted weights;
   a restricted research comparator must not become a broadly usable default.
4. Head responses, dependency-manager offline mode, and model-file verification
   must not be described as completed offline inference or export parity.
5. Missing training geometry, unavailable hardware, or missing publisher/parent
   hashes must remain visible; they cannot be filled from a related dataset/model.

This stage is read-only acquisition/inspection plus documentation. Verify the
evidence directly at each task; do not add a production test harness or artificial
TDD cycle for the runbook. Any proposed reusable code needs its own scope and plan.

---

## Task 1: Freeze scope, sources, and the evidence destination

**Files:** Create the private root, `inventory.json`, source snapshots, and report
skeleton. No binaries or environments yet.

**Interfaces:** Consumes the spec; produces `sources[]`, candidate skeletons,
intended-use assumptions, and a source inventory for Tasks 2–3.

- [x] **Preflight: Confirm approval and record the storage exception.** Record the user's
  explicit spec approval, date, and exact approved revision/digest. Preserve the
  approved text before changing its status to `Approved; Stage A not started`;
  record the resulting status-only revision/digest separately. Do not infer
  approval from this plan or an index/staging state.
  Backup remains pending under the user's Task 1 exception; no transfer is
  authorized. The user handles staging/commits for tracked documentation.
- [x] **Step 1: Read the spec and confirm the primary lane.** List these routes:
  Scoutbot v3 native; DroneMegaDetector native/SPARROW; native HerdNet comparator;
  optional HerdNet SPARROW, OWL, OWL-D, and v3 ONNX/SPARROW. Record WildlifeMapper,
  MMLA, DuckNet, and DeepForest-bird as excluded with the spec's reasons.
- [x] **Step 2: Create a fresh evidence directory from the Scoutbot repo root.**
  Set `SCOUTBOT_A_ROOT="$PWD/notes/sparrow-investigation/2026-11-11-stage-a"` and
  export it for the commands below. Create its parent with `mkdir -p`, then create
  the root with plain `mkdir` so an existing run fails rather than being replaced.
  Create `sources`, `archives`, `models`, `runtime`, and `checks` beneath it.
  If the root exists, inspect it and choose a new dated run directory; do not delete it.
  Write `storage-plan.json` with the target pending, owner unknown and transfer
  scope unapproved under the Task 1 exception. A second folder on the same
  workstation is not an independent backup. Never put credentials in the
  inventory or storage plan.
  Capture the original `SPARROW_ENGINE_MODEL_DIR` value before exporting the
  private path from Global constraints. Every later isolated command inherits
  that override; a fresh shell must export it again before importing SPARROW.
- [x] **Step 3: Verify and snapshot the source pins using read-only git commands.**
  Scoutbot baseline `5c59a1e`; SPARROW
  `a04627eb92bd10ddc7e9e236ec5a2b575655e455`; native DMD reference
  `2c12b77959224a2b866a75e22ca9beb6da083259`. Record full resolved commits,
  remotes and dirty status. Use `git show <commit>:<path>` for referenced files;
  preserve the actual spec and its SHA-256 separately because it may be uncommitted.
  Do not check out or reset any source repository.
- [x] **Step 4: Save the SPARROW catalog and relevant implementation evidence.**
  Snapshot `sparrow-engine/scripts/catalog.toml`, the Python project's
  `pyproject.toml`, `python/sparrow_engine/{__init__,zoo}.py`, and core
  `src/catalog.rs` from the pinned SPARROW tree. Snapshot DMD
  `src/inference-batch.py`, `requirements.txt`, README, and LICENSE at its pin.
  Capture dated upstream model-zoo/migration notices cited by the spec. Save the
  Zenodo `23992557` record JSON and published `catalog.toml`; compare the latter
  to the pinned source catalog and record discrepancies before acquiring packages.
  Also snapshot metadata/diff and the six changed files of
  [WildMeOrg/scoutbot PR #30](https://github.com/WildMeOrg/scoutbot/pull/30),
  head `a6d3a48b0e63cd5d403e7b2a4353f944cfffc7d3` in `idchacon28/scoutbot`:
  `scoutbot/__init__.py` and `scoutbot/tile_batched/{__init__,main,dla,herdnet_model,herdnet_lmds}.py`.
  Record it as a historical SAHI adapter prototype, not a new execution candidate
  or the native HerdNet reference. Use pinned URLs rather than the mutable PR head.
- [x] **Step 5: Initialize intended-use assessment.** The proposed broad audience
  includes research, government/NGO survey teams, and paid survey contractors.
  Mark this as an explicit planning assumption for review, not a grant of rights.
  Assess any narrower research-only lane separately before restricted acquisition.
- [x] **Step 6: Verify source completeness and local isolation.** Check that the
  root is ignored with `git check-ignore`, JSON parses with
  `uv run --no-sync python -m json.tool "$SCOUTBOT_A_ROOT/inventory.json"`, and
  each source snapshot has a hash and source identity. Record initial hashes of
  project `pyproject.toml`/`uv.lock` and the existing registry file if present,
  without publishing its contents or path. Record the current environment package
  list without synchronizing it. Add `~/.sparrow-engine` and any previously
  configured SPARROW model-directory override to the before-state: record absence
  or a recursive entry inventory (file type, size, mtime), plus SHA-256 for small
  configuration/manifests/labels. Do not follow symlinks outside those roots.
  Record coverage: this detects entry/metadata changes but is not a full byte
  proof for large cached models. These are the before-state for Task 4.
- [x] **Step 7: Prepare the review checkpoint.** Show scope, source pins, known gaps and audience
  assumptions. Suggested commit message for eventual tracked evidence:
  `Record SPARROW Stage A scope and source provenance`.

### Task 1 execution record — 2026-11-11

This historical record was accepted by the user's instruction to proceed with
Task 2. The evidence root
is the ignored path in the file map. `inventory.json` contains 36 hashed source
snapshots and 12 candidate rows: eight investigation routes and four exclusions.
The inventory remains mutable until Task 4; there is no final Stage A digest yet.

| Reference | Verified identity |
| --- | --- |
| Scoutbot code baseline | `5c59a1e8e90f26ab50849889e869e825cd5cac68` |
| Current checkout, including approved documents | `b53fb26db499efd4edb3d7cb41a9aee78a76748d` |
| SPARROW source | `a04627eb92bd10ddc7e9e236ec5a2b575655e455` |
| DMD native batch reference | `2c12b77959224a2b866a75e22ca9beb6da083259` |
| SPARROW catalog's DMD source | `04f7acb0e0ce1df56882c0403228e170b72a50e5` |
| Zoo | Zenodo `23992557`, v0.33.0; catalog publisher MD5 verified |
| Historical PR #30 head | `a6d3a48b0e63cd5d403e7b2a4353f944cfffc7d3`; all six file Git blob hashes match |

The approved spec SHA-256 is
`3ed15ae79d091df682e4f9a181dd3322bb6c5b0fada00e01e42bc9ac9d706821`;
its separately preserved status-only revision is
`1ff4ba18c505e70085d65126b264302235406f60c668edb3bd398c4047a67ce1`.

The published and source catalogs differ in byte order/comments and one semantic
field: `western-usa-v1.original_source_url` is `https://github.com/conservationtechlab`
in the published catalog versus `https://github.com/conservationtechlab/animl-py`
in source. Both contain 91 models; DMD, HerdNet, OWL and OWL-D entries are equal.
Task 2 must use the preserved published catalog for the selected Zenodo record.

DMD source pins differ only by six added README lines across three commits;
this establishes code equivalence, not checkpoint/export parity. The catalog
records export with `rfdetr 1.11.2`; native requirements specify `rfdetr>=1.11.1`.
No package is acquired or inspected, and no row is marked ready for Stage B.

The broad research/government/NGO/paid-contractor audience remains a planning
assumption, not a grant of rights. KAZA training geometry, HerdNet rights/checkpoint
identity, effective package settings, source-to-export identity, conditional CUDA
hardware/budget and backup destination remain open. The OWL-D catalog also names
the DINOv3 License and its additional restrictions; preserve these for Task 3.

Direct evidence/hash/JSON and before-state checks pass. Project dependencies,
the Scoutbot package inventory, registry, caches and upstream checkouts remain
unchanged at the recorded coverage; large cached model bytes were not fully
hashed. No runtime installation, model acquisition, inference or transfer occurred.
Detailed evidence/report remain workstation-only until independent backup is selected
and verified. Product docs/changelog and the resume-identity roadmap item need no
change for this source-only task.

## Task 2: Acquire and inspect the primary runtime and DMD artifacts

**Files:** Populate `runtime/`, `archives/`, `models/DroneMegaDetector/`,
`checks/`, `sources/`, and the runtime/artifact inventory records.

**Interfaces:** Consumes Task 1 source/catalog pins and permitted DMD use; produces
actual installed-runtime identity, verified package evidence, and the exact native
checkpoint fingerprint. No inference calls.

- [x] **Step 1: Create the isolated CPU runtime and hashed lock.** Write
  `<root>/runtime/requirements.in` containing `sparrow-engine==0.1.32`. Run:

  ```bash
  uv venv --python 3.11 "$SCOUTBOT_A_ROOT/runtime/venv"
  uv pip compile "$SCOUTBOT_A_ROOT/runtime/requirements.in" \
    --python "$SCOUTBOT_A_ROOT/runtime/venv/bin/python" \
    --generate-hashes --only-binary :all: \
    --output-file "$SCOUTBOT_A_ROOT/runtime/requirements.lock"
  uv pip sync "$SCOUTBOT_A_ROOT/runtime/requirements.lock" \
    --python "$SCOUTBOT_A_ROOT/runtime/venv/bin/python" \
    --require-hashes --only-binary :all:
  ```

  Retain tool versions, logs and full Python patch version. A missing compatible
  wheel blocks this runtime lane; do not switch versions or compile from source
  without review. Do not install CPU/GPU flavors into the same environment.
- [x] **Step 2: Inspect the installed distribution without loading a model.** Use
  `uv run --no-project --no-sync --python "$SCOUTBOT_A_ROOT/runtime/venv/bin/python" python ...`
  for inspection scripts. Capture installed distribution/ORT versions, module
  paths as private evidence, hashes of native libraries, platform/architecture,
  and `onnxruntime.get_available_providers()`. Confirm installed version 0.1.32 and
  the explicit download/verify API against the pinned source. Do not call
  `init`, `load_model`, `detect`, or any prediction method. No CUDA device is
  required for this CPU package inspection.
- [x] **Step 3: Acquire the exact DMD package into a fresh destination.** Use
  `https://zenodo.org/records/23992557/files/overhead__detector__DroneMegaDetector.zip`.
  Retain the ZIP in `archives/`; obtain its expected MD5 from the saved record API
  entry for this exact filename, compare the downloaded bytes, and compute SHA-256.
  Abort on a missing publisher checksum or mismatch; never use `verify=False`.
  Before extraction, inspect member paths and reject absolute/traversal paths,
  symlinks, or ambiguous duplicate destinations. Require the upstream expected
  `DroneMegaDetector/` top-level directory and extract beneath `<root>/models`,
  yielding exactly `<root>/models/DroneMegaDetector/manifest.toml`. Unexpected
  layouts are blocked findings, not a reason to move files until verification passes.
- [x] **Step 4: Inspect actual package files.** Record the manifest's model ID,
  ONNX file(s)/precision, declared checksum and size, labels, input dimensions,
  resize/normalization, inference strategy, score threshold, TopK/cap, and
  postprocessor. Preserve all supplied model cards, license/NOTICE, source and
  conversion records; mark an absent record missing instead of inventing a filename.
  Independently hash every extracted file, including labels and manifests.
  Compare actual settings to the source catalog/templates; discrepancies remain
  findings and are not repaired during Stage A.
- [x] **Step 5: Run the engine's file verifier with the explicit evidence model root.**
  Call `sparrow_engine.verify_model("DroneMegaDetector", model_dir=<root>/models)`
  from the isolated interpreter. Save the returned dict and its exit/error state.
  Its `no_checksum` result is not `ok`; an `ok` result can still reflect only a
  declared size check if no model SHA-256 is present. Record the actual coverage.
  Distinguish verified archive bytes,
  independently fingerprinted files, and manifest-declared model verification;
  this API does not automatically verify all labels or auxiliary files.
- [x] **Step 6: Acquire and fingerprint the native source checkpoint.** Use the
  pinned README's v1.1 asset
  `https://github.com/ConservationDronesAI/DroneMegaDetector/releases/download/v1.1/DroneMegaDetector_RFDETRMedium_2026.10.04.pth`.
  Save release/asset metadata, exact filename, size and SHA-256. Compare any
  publisher digest provided by the release; if absent, label the local hash a
  fingerprint, not publisher verification. Do not deserialize the checkpoint.
  Match package conversion/source records against this identity; filename-only
  agreement does not establish identical parent weights or export parity.
  Record the catalog's source commit
  `04f7acb0e0ce1df56882c0403228e170b72a50e5` separately from the native pin
  `2c12b77959224a2b866a75e22ca9beb6da083259`. Save `git diff --stat`, the three
  intervening commits, and the empty code diff: only README changed (+6 lines).
  This establishes source-code equivalence between these references, not identical
  checkpoints, export settings, or predictions. Save the catalog's **rfdetr 1.11.2**
  exporter version as a Stage C input; the native `requirements.txt` lower bound
  `rfdetr>=1.11.1` does not freeze the native environment to that exporter stack.
- [x] **Step 7: Inspect transfer/cache readiness without claiming offline inference.**
  Copy only the verified DMD package into a second fresh private model directory,
  then recompute its file hashes and run `verify_model` against that directory.
  Temporarily set `SPARROW_ENGINE_MODEL_DIR` to this second private directory as
  well as passing it explicitly; restore the primary private override afterward.
  Run the check with a network guard that denies outbound access, and record the
  mechanism and its limits. On macOS, try `/usr/bin/sandbox-exec` with a temporary
  profile `(version 1)(allow default)(deny network*)`, wrapping the explicit
  `uv run --no-project --no-sync --offline --python ... python ...` command.
  The Python path must name the isolated venv, not the project interpreter.
  Use the same isolated interpreter and **Python socket probe to an IP address**
  for both controls. Save this as `<root>/checks/network_probe.py`:

  ```python
  import errno
  import json
  import socket
  import sys

  expected = sys.argv[1]  # connected or eperm
  result = {"target": "1.1.1.1:443", "expected": expected}
  try:
      with socket.create_connection(("1.1.1.1", 443), timeout=5):
          actual = "connected"
  except OSError as exc:
      denied = isinstance(exc, PermissionError) and exc.errno == errno.EPERM
      actual = "eperm" if denied else "unexpected_error"
      result.update(error_type=type(exc).__name__, errno=exc.errno)
  result["actual"] = actual
  print(json.dumps(result, sort_keys=True))
  raise SystemExit(0 if actual == expected else 1)
  ```

  Outside the sandbox, run it with `connected` and require a successful TCP
  connection. Inside the **same** `sandbox-exec` wrapper/profile used for the
  verifier, run it with `eperm` and require `PermissionError` with errno 1
  (`EPERM`); retain both JSON outputs and exit statuses. Both invocations use
  `uv run --no-project --no-sync --offline --python "$SCOUTBOT_A_ROOT/runtime/venv/bin/python" python "$SCOUTBOT_A_ROOT/checks/network_probe.py" <expected>`.
  A successful positive control plus explicit EPERM establishes this guard check;
  hostname/curl DNS errors or generic connection failures do not. If the external
  control also fails, isolation is unverified. Availability of `sandbox-exec` is
  not proof the host permits it. Do not change firewall/system settings to make
  it work; preserve the existing missing/denied sandbox fallback.
  If the sandbox is unavailable/denied, record the limitation. If only
  dependency-manager `--offline` is available,
  mark network isolation unverified; it does not block Python/native network calls.
  Confirm no account prompt is required for this file check. Full network-disabled
  inference remains Stage D, and numerical equivalence remains Stage C.
- [x] **Step 8: Prepare the review checkpoint.** Show exact runtime/package/checkpoint hashes,
  effective settings, verification coverage, lineage gaps, and setup failures.
  If acquisition/setup consumes the task's 90-minute allocation, preserve findings
  and report blocked work rather than expanding into runtime troubleshooting.
  Suggested commit message: `Document DMD package and runtime inspection`.

### Task 2 execution record — 2026-11-12

This historical acquisition/inspection record was accepted by the user's
instruction to proceed with Task 3. There is no final Stage A readiness/adoption decision.
The inventory contains 44 source records and five artifact records; all nine
extracted package files have independent hashes. Provenance/license documents
are recorded as sources. The inventory remains mutable until Task 4.

**Integrity finding:** the unmodified manifest contains neither `onnx_sha256`
nor `onnx_size_bytes`. SPARROW's verifier returns `no_checksum` on both the primary
and copied directories; wrapper exit 1 is retained. This is not `ok` and checks
no model bytes through that API. Separately, the ZIP passes Zenodo's MD5/size,
the native checkpoint passes GitHub's SHA-256/size, and ONNX bytes match the hash
and size in the supplied `SOURCE_ARTIFACT.json`. All nine copied files match
their original SHA-256s. The manifest and wheel were not repaired or patched.

| Acquired artifact | Bytes | SHA-256 |
| --- | --- | --- |
| Zoo ZIP | 118968477 | `ad9b190dbf73efabb8b830073fa5d9852dac80ecb59b868303eb46a3a958fc58` |
| Native v1.1 checkpoint | 141564779 | `a50d654c2c5b2739bf0874450a834bcc2a6190eb72eba31f926294e3d2f44c01` |
| Exported ONNX | 128489649 | `1f8a6d14c438b54f119f32b13f0ba736ade88937c71f70b8fb59a27d5a4b4883` |

The supplied provenance names exactly the acquired native checkpoint and ONNX
hashes. Parent/output identities are therefore stronger than filename-only
agreement; the conversion has not been independently reproduced or tested.
Its exporter record names rfdetr 1.11.2, torch 2.14.1+cu130, onnx 1.23.2,
validation ORT 1.31.0 and opset 17. Preserve these as Stage C inputs, separately
from the installed inference runtime below. Published CPU/GPU fidelity results
are upstream reports; they do not set this investigation's tolerances.

**Runtime:** Python 3.11.15, CPU `sparrow-engine==0.1.32`, ORT 1.25.1,
macOS arm64 wheel `cp311-abi3-macosx_11_0_arm64`. Six binary-only distributions
were installed from a hash-checked lock. The lock SHA-256 is
`203ed95520071143690179748e79658c7e02aa47b5dba6643e549c2e768a81f4`.
Installed native-library hashes and package metadata are private evidence.
CPU/CoreML/Azure providers are listed as available; actual inference provider
remains null. The wheel's native build commit is not established.

**Wheel/source discrepancy:** installed `zoo.py` defaults to record `23492166`;
the pinned source defaults to `23992557`. That constant is the only Python-file
difference found; `__init__.py` matches. All acquisition/verification used explicit
record/model-root choices. Preserve the installed source/diff; do not silently
use its default zoo record in a later worker.

**Declared package settings:** FP32, static input `[1,3,1280,1280]`, NCHW RGB,
ImageNet normalization, stretch resize with torch bilinear interpolation,
`strategy=single`, graph top 300, `rtdetr_topk`, threshold 0.2; labels
`0=person`, `1=animal`, `2=vehicle`. Graph declarations were not independently
parsed or executed. The native batch runner's tiled mode uses 100-pixel overlap,
0.005 threshold and merge NMS 0.5. Align configuration for parity; the engine
package supplies no tiling or cross-tile merge. Model card, source, conversion,
attribution and license records are present; a standalone NOTICE is absent.

**Network-disabled file inspection:** with the isolated interpreter, the IP
socket positive control connected and the same sandbox profile produced explicit
`PermissionError`, errno 1 (`EPERM`). Copied-package verification ran under that
guard with no supplied account and returned the same `no_checksum`; independent
file hashes remained equal. This establishes guarded local file inspection,
not engine-declared integrity, offline inference or a backup. No models were
loaded, no predictions/exports made, and the checkpoint was not deserialized.

Direct evidence/isolation checks pass; dependency files, Scoutbot's environment,
registry, existing caches and upstream checkouts remain unchanged at the original
coverage. Backup remains pending under the user's Task 2 authorization; no
external evidence transfer occurred. Task 3 must still complete candidate
provenance/rights/unknowns, and Task 4 must make the final gate and backup decision.

## Task 3: Complete candidate provenance, rights, and deferrals

**Files:** Complete `inventory.json`, `sources/`, `contact-request.md`, and the
report's candidate matrix. No additional default model downloads.

**Interfaces:** Consumes Task 2 evidence for DMD and Task 1 static source evidence
for all other candidates; produces explicit candidate decisions and open requests.

- [x] **Step 1: Inventory cached Scoutbot v3 read-only.** Use the existing project
  interpreter through `uv run --no-sync python ...`, without dependency syncing.
  Resolve the configured
  OSW registry/models location using `scoutbot.registry.paths` and inspect only
  the existing entry/file. Do not call `fetch`, register, export, or inference.
  If available, record model hash and effective defaults from pinned source;
  distinguish registry declarations from the actual file fingerprint. An absent
  cache is a visible gap, not permission to fetch another default model.
- [x] **Step 2: Complete training-geometry fields for each candidate.** Use the
  spec's Appendix A and exact checkpoint sources. Preserve source URLs/commits,
  dates and unknowns. Native HerdNet general and the Uganda/Comoé fine-tuned study
  models are distinct identities; published oblique results are not attached to
  the general checkpoint without evidence. No per-frame Matetsi work is in scope.
  In the HerdNet evidence notes, distinguish PR #30's per-tile LMDS plus SAHI box
  merging from native heatmap stitching before LMDS. Record its fixed 0.2 score
  filters, dropped detection score, unfinished species-name mapping, and synthetic
  4×4 transport boxes; do not infer method parity or complete integration from it.
  Add a metadata-only `remote_checkpoint` for native HerdNet general:
  publisher record <https://zenodo.org/records/13899852>, record API
  <https://zenodo.org/api/records/13899852>, and filename
  `20220413_HerdNet_General_dataset_2022.pth`. Publisher metadata checked
  2026-11-11 reports **219,941,651 bytes**, MD5
  `fcc301fcb61d57579764891247de4b7b`, and an open download at
  `https://zenodo.org/api/records/13899852/files/20220413_HerdNet_General_dataset_2022.pth/content`.
  Refresh/save only metadata during execution; do not download the checkpoint.
  Preserve conflicting license evidence: the multi-model Zenodo record declares
  CC BY 4.0, whereas the upstream HerdNet README and SPARROW's HerdNet catalog
  entry declare CC BY-NC-SA 4.0/noncommercial restrictions. Mark compatibility
  unresolved and seek owner clarification through the user; do not choose the
  less restrictive label or attach oblique-study provenance to this general model.
- [x] **Step 3: Draft the KAZA provenance request.** Ask for camera angle/range and
  convention, platform/sensor/pixel dimensions, lens/focal length, height/GSD,
  training split/geography, source checkpoint lineage, and weight usage rights.
  Set delivery status `not_sent`; give it to the user to route. Unanswered
  geometry questions limit later transfer claims without blocking DMD inspection.
  Include a separate HerdNet owner-clarification question citing the conflicting
  publisher and model-specific license statements from Step 2; do not send it.
- [x] **Step 4: Apply the licensing gate.** Record DMD's actual package/source
  terms; assess KAZA weights independently of Scoutbot's code license. Record
  CC BY-NC-SA and hosting restrictions for OWL/OWL-D/HerdNet. Classify broad
  commercial-audience compatibility as compatible, incompatible, or unresolved,
  with source evidence; assess research permission separately. Do not resolve an
  ambiguous intended use by assuming that all conservation work is noncommercial.
  Carry the native HerdNet publisher/license conflict from Step 2 into this gate;
  an identifiable available checkpoint does not by itself resolve its permitted use.
- [x] **Step 5: Record access and hardware status for deferred candidates.** Preserve
  the spec's anonymous HEAD evidence as header-only, not completed downloads.
  Inspect the downloader's no-login flow and note any updated access terms.
  OWL-D remains deferred pending permitted use, Linux/CUDA and later budget;
  record no artifact hash or provider measurement for unacquired/unrun models.
  HerdNet's SPARROW audit and v3 ONNX export remain optional later lanes. Record
  exclusions without re-opening WildlifeMapper's artifact search or adding bird
  and livestock benchmarks.
- [x] **Step 6: Verify matrix completeness manually.** Every planned route and
  exclusion appears once; every asserted fact has a source; every null has an
  unknown reason; restricted/deferred rows are not described as ready/adopted.
  A source-checkpoint/export relationship still unknown must explicitly block
  later parity claims even when known engine bytes permit Stage B contract checks.
- [x] **Step 7: Prepare the review checkpoint.** Show the candidate table, permitted-use scope,
  contact draft and blockers. Suggested commit message:
  `Record candidate provenance, licensing gates and deferrals`.

### Task 3 execution record — 2026-11-12

This historical Task 3 record was accepted by the instruction to proceed with
Task 4. The candidate matrix contains 12 routes/exclusions,
66 hashed source records and the same five artifact records as Task 2. No new
model was acquired, loaded, deserialized or exported. Final Stage A readiness,
freeze, backup and Stage B handoff remain Task 4; no candidate is marked adopted.

**KAZA blocker:** `scoutbot-v3` is registered, but its configured checkpoint file
is absent. The entry and pinned config declare MD5
`c4954cd3957b286913c886c4219cd6c5`; neither is an actual-file fingerprint.
No fetch or registration was attempted. The pure registry path resolver was
loaded directly to avoid parent-package logging/runtime initialization; source
defaults were read from the pinned `CONFIGS` literal. Defaults remain 512-pixel
tiles, 25% overlap, threshold 0.45, no standard prediction and class-agnostic merge.

No artifact-specific KAZA weight/data/backbone/export grant was established.
Scoutbot's Apache-2.0 code license and the installed Ultralytics code distribution's
AGPL-3.0 declaration are separate evidence, not a KAZA weight license. Both the
native reference and optional ONNX lane retain missing-parent/rights blockers.

| Route | Broad-audience compatibility | Investigation disposition |
| --- | --- | --- |
| DMD native / SPARROW | Compatible under the identified MIT artifact terms | Primary preparation complete; final Task 4 gate pending; no parity/adoption conclusion |
| Scoutbot v3 native | Unresolved weight rights | Reference blocked by missing configured file and rights evidence |
| Native HerdNet general | Unresolved competing rights records | Identified metadata-only checkpoint; conditional Stage E comparator |
| HerdNet SPARROW | Incompatible with unrestricted paid-contractor default | Optional/restricted; research eligibility and publisher conflict unresolved |
| OWL SPARROW | Incompatible with unrestricted paid-contractor default | Optional/restricted; qualifying noncommercial research use conditional; exact legacy parent unresolved |
| OWL-D SPARROW | Incompatible with unrestricted paid-contractor default | Deferred until DMD A–D, permitted use, verified Linux/CUDA target and budget; additional DINOv3 terms retained |
| v3 ONNX/SPARROW | Unresolved weight/export rights | Optional investigation deferred; no export performed |
| WildlifeMapper, MMLA, DuckNet, DeepForest-bird | Not reassessed; out of scope | Four exclusions retained without reopening artifact searches or benchmarks |

The refreshed native HerdNet record still lists the general checkpoint at
219941651 bytes, MD5 `fcc301fcb61d57579764891247de4b7b`, under collection-level
CC BY 4.0. The upstream README restricts its two listed pretrained models to
CC BY-NC-SA/academic research, and SPARROW explicitly applies those restrictions
to its general model. The README-to-general-file scope and competing terms remain
unresolved; no less restrictive interpretation was selected.

Paper evidence is preserved with PDF hashes/pages: the Uganda study reports 45°
oblique mounting, 24 MP Nikon cameras, 183 m AGL and inner/outer GSD 2.4/5.0 cm
(PDF p. 3); Comoé reports 36.5° inclination, Nikon D5600 and 35 mm focal setting
(PDF p. 3), with study-specific fine-tuning. Angle conventions/uncertainty and
general-checkpoint mapping remain explicit unknowns. These are study records,
not training facts assigned to the released general checkpoint.

The supplied OWL-C/T paper mentions oblique Eikelboom benchmark imagery (PDF
p. 4). Current general OWL-C/T/D release documentation says public overhead
training data; neither identifies acquisition angle/optics for the selected legacy
`OWL` export or establishes a per-source OWL-D camera inventory. Caribou-specific
lens/benchmark facts were not attached to the general models. Native points,
score semantics and PR #30's per-tile/synthetic-box limitations remain recorded.

Each checkpoint has explicit training-angle, platform, sensor/pixels, lens,
distortion, height/GSD and lineage fields, with sources/reasons for unknowns.
The contact draft covers KAZA provenance/rights and separate HerdNet owner
clarification; both requests remain `not_sent` for the user to route. Earlier
restricted-package HEAD checks remain header-only evidence. No Linux/CUDA target
or restricted-model provider execution was verified.

Direct evidence and before-state checks pass at the original coverage. The
registry, dependencies, Scoutbot environment, existing caches and upstream
checkouts remain unchanged. Backup is pending under the user's Task 3 instruction;
Task 4 and all model execution remain unstarted. Only the plan/spec status and
research report change; product docs/changelog and the independent resume bug
remain unchanged.

## Task 4: Freeze the Stage A result and hand off Stage B inputs

**Files:** Finalize the private inventory/checks/report and sanitized spec summary; update this
plan's completed checkboxes and any spec evidence corrections supported by results.

**Interfaces:** Consumes all prior evidence; produces an immutable inventory and
explicit Stage B handoff. Stage B does not begin under this plan.

- [x] **Step 1: Write the per-candidate gate decision.** `ready` requires identified
  engine/runtime assets, verified package bytes, permitted investigation use, and
  no unresolved setup blocker for the declared route. Missing training optics do
  not alone block engineering; missing execution artifacts or unresolved research
  rights do. Use `blocked` for unmet primary prerequisites, `deferred` for later
  budget/hardware lanes, and `excluded` for deliberate scope exclusions. Record
  separately that Stage A readiness is not production-license approval, model
  accuracy, point-contract acceptance, runtime parity, or offline inference proof.
- [x] **Step 2: Finalize the sanitized report.** Include scope/pins, host/runtime
  inspection, DMD effective settings, checksum coverage, native-to-export mapping,
  candidate training/rights matrix, contact request status, exclusions and blockers.
  Stage B handoff names the exact package/source reference and defaults, evidence
  locations by logical ID, permitted use, and all later-stage limitations. Keep
  the detailed report at `<root>/stage-a-report.md`; publish only its verified,
  sanitized conclusions in a dated Stage A findings subsection of the existing spec.
- [x] **Step 3: Freeze the private evidence.** Hash all snapshots, archives,
  extracted assets, runtime requirement/inspection files, check results, and
  one-off inspection scripts into `checks/files.sha256` with
  paths relative to the root, excluding this checksum file, the mutable venv and
  tool caches and private downloaded interpreter (`runtime/python`). Check every
  recorded artifact reference resolves and hashes match.
  Finalize `inventory.json`, compute its separate SHA-256 in
  `checks/inventory.sha256`, and record that digest in the local report and spec
  summary. Corrected inventories become a new revision with a new digest; never silently mutate a
  frozen inventory.
- [x] **Step 4: Verify isolation and documentation.** Compare Task 1 before-state
  hashes/package list: project dependency files, Scoutbot environment, registry,
  upstream checkouts, `~/.sparrow-engine`, and the prior SPARROW directory override
  must remain unchanged at the recorded before-state coverage. Report any directory
  newly created or modified, including an empty default-cache directory; do not
  describe metadata comparison as full cached-model byte verification.
  Validate JSON syntax, hash-file checks, and report/source links.
  Run `git diff --check` for tracked edits and
  check new Markdown files for trailing whitespace. No inference tests or full
  Scoutbot test suite are required because runtime/product code is unchanged.
- [x] **Step 5: Documentation pass.** Review README, installation, usage,
  configuration, models, performance, development, security, roadmap and changelog.
  Stage A produces research evidence only: update the local report, add the
  sanitized spec summary, and correct supported claims; record why user-facing
  docs/changelog need no change. Leave the
  independent resume-identity item open and hand off cross-repo corrections rather
  than editing other repositories. Use a Sphinx build only if an `.rst` page changes.
  Update the spec status with the dated findings: `Approved; Stage A complete
  YYYY-MM-DD` only after all Stage A completion checks, including verified backup,
  pass. Otherwise use `Approved; Stage A partial/blocked` and state the date and
  incomplete work. Never leave completed findings under a `Proposed` status or
  imply approval/completion of later stages.
- [x] **Step 6: Prepare the final review checkpoint.** Present the report, inventory digest,
  `ready`/blocked/deferred decisions, remaining contact/hardware/rights questions,
  and a recommended scope for a separate Stage B plan. Suggested commit message:
  `Document SPARROW Stage A inventory and readiness findings`.

### Private evidence backup and cross-machine handoff

The destination was **pending** at freeze, at the user's request. The user has
since confirmed that notes are backed up and copied to a remote. A new external
receipt records this report; the frozen storage plan/inventory remain unchanged.
The user's subsequent terminal listing and `shasum` output confirm bundle
inclusion, matching byte size and successful stored-copy checksum. Their subsequent
restore output passed all 171 expected files; the agent matched every reported
path against the frozen manifest. Tasks 1–4 proceeded under the
explicitly recorded exceptions above.
Further agent-initiated remote access/transfer needs a specified target and scope.
Record any new destination/scope and verification results in an external receipt;
do not rewrite the frozen `storage-plan.json` snapshot. Verified backup/restore
has now satisfied the completion gate, as recorded in the external completion receipt.

- [x] Record the user's report that notes are backed up and copied to a remote.
- [x] Confirm remote frozen-bundle inclusion and stored-copy checksum from the
  user's matching byte-size listing and successful `shasum` output.
- [x] Verify a restore from that independent stored copy against
  `checks/files.sha256`: user output contains every expected path exactly once,
  all 171 `OK`, with no missing or failed entries.

### Task 4 local handoff — 2026-11-12

Local decisions/report/freeze/bundle checks and the subsequent user-verified
independent-backup gate above are complete. The final inventory and its digest are summarized
in the spec's dated Stage A findings; the detailed report stays private. There
are 66 sources, five artifacts and 12 candidate/exclusion rows. Only DMD/SPARROW
is ready for proposed contract checks. Native DMD needs a verified native
reference environment; native v3 needs its missing file and confirmed rights.
Five optional/restricted routes are deferred; four exclusions remain unchanged.
Readiness does not authorize Stage B or establish parity/accuracy/adoption.

Frozen revision `2026-11-11-stage-a-r1` inventory SHA-256:
`d0451a35f78e1763b53c2abe7d1f9fcb3de05c70f428acffca6757183c0c3b9e`.
The local TAR is 520478720 bytes, SHA-256
`984558f6c2f1bf02cd9c55c6419dbdc77639ea034beb610fa5b5852869dd7ed4`;
171 checksum-covered files plus the checksum manifest passed a fresh local
restore. The receipt is outside the frozen root and explicitly records no
independent copy/restore, no external transfer and no Stage A completion at freeze.
The later external `r1.completion-2026-11-12.json` receipt records the user's
successful remote checksum/restore and current Task 4/Stage A completion; the
frozen as-of-freeze status and original local receipt remain unchanged.
Pre-freeze integrity/isolation checks passed 32/32. Fresh final review's important
manifest-anchor gap was reproduced and fixed: valid bundles pass, coordinated
source/restore/manifest edits (even with a rewritten receipt) fail against the
original TAR. Stale DMD Task 3 unknown text was corrected in the final inventory
pass. The SPARROW package was not repaired; its `no_checksum` finding is intact.

Proposed next scope is a separate DMD-only Stage B plan for authorized unlabelled
imagery plus synthetic contract fixtures, including explicit single-resize versus
outer-tiling handling. Preserve `no_checksum` as an engine finding; use the
independently verified bytes without silently editing the package. All point
semantics, source/export tolerances, offline inference and recovery conclusions
remain later-stage work. Ownership routing is provisional: Scoutbot-specific
bindings in Scoutbot; reusable worker/package and thin runner in workflow-modules;
canonical point/provenance policy in pipeline-design; generic packaging issues
upstream. The investigation directory establishes no permanent ownership.

Freeze dependency order: finalize inventory, compute its digest, put that digest
in the final report, then generate `checks/files.sha256` over the fixed portable
files, including the inventory/digest/report. Do not embed report/manifest hashes
back into the inventory. Freeze receipts, TAR, local restore and subsequent
verification outputs live outside the evidence root; later corrections require
an explicit new revision. Preserve the current frozen pending-storage record;
later destination/transfer/independent-restore results belong in a new external
receipt. No frozen collector/audit is rerun to mutate evidence.

After Task 4 Step 3 freezes the inventory, and before its final status/completion
check, create a revisioned TAR bundle outside the root. Include inventory/digests,
source snapshots, acquired archives, extracted model packages, checks/scripts,
runtime requirements and inspection records, storage plan, contact drafts, and
the detailed report. Exclude the virtual environment, private downloaded Python
(`runtime/python`) and tool caches. Check that
all paths covered by `checks/files.sha256` are included. Model reuse/transfer must
remain within the recorded terms; no extra restricted models or survey imagery
are introduced by this procedure.

Compute the bundle SHA-256, copy the bundle/digest to the user-selected independent
private storage, and compare the checksum on that stored copy. Restore from that
copy into a fresh scratch directory, verify the inventory digest and every path
in `checks/files.sha256`, and confirm the detailed report and source/artifact
records are readable. Save the bundle hash, inventory hash, destination identifier,
timestamp and restore results in the separate transfer receipt. Do not mutate
the frozen inventory to append the receipt. Failure leaves backup unverified and
the investigation status partial; a digest in Git alone is not recoverability.

For a Linux/CUDA handoff, transfer only the same verified bundle to the explicitly
selected recipient/storage. Verify it again before using its model packages.
Rebuild the target runtime separately from the recorded dependency/platform
information under a later stage's plan; do not copy the macOS venv, assume a CPU
lock is a CUDA environment, or reuse the source host's provider measurements.
Set `SPARROW_ENGINE_MODEL_DIR` to the restored model root and retain the original
bundle as the immutable Stage A evidence. Stage B does not start automatically.

## Planning self-review

- Stage A package identity, installed-versus-template settings, rights, training
  unknowns and checksum coverage map to Tasks 1–3.
- Real acquisition and transfer verification are Task 2; inference is explicitly
  left to later stages rather than inferred from import or cache checks.
- All default acquisition is DMD; other candidate statuses remain visible.
- Geometry preparation G, numerical tolerances, model execution, production
  ownership and the resume bug are not implemented by this stage.
- Every task has a concrete evidence deliverable and a review checkpoint; final
  documentation/isolation verification is Task 4. No agent-run git mutations.

## Execution recommendation

Use inline execution with review after each task. The work is sequential, source
and artifact identity carry across tasks, and independent implementation agents
would add little value to this initial acquisition/inspection stage.
