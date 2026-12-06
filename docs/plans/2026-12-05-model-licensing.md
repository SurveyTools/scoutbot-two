# Model Licensing Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development
> (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use
> checkbox (`- [ ]`) syntax for tracking. **Repository rules override the skill:** no `git add` or
> `git commit` steps; pause after every task for the user's review and commit.

**Goal:** License the hosted Scoutbot model weights separately from the Apache-2.0 code, and say
so where users will see it: the docs, the model catalog in code, the model bucket, and the log
when a model is downloaded.

**Architecture:** first, a decision gate settles which license the rights holders can actually
grant (Task 1). Code then records that license per config in `CONFIGS`. Core ML exports inherit it
from their source `.pt` config through one small helper. `fetch()` logs a one-line notice when it
downloads a model. The rest is documentation and one bucket upload.

**Tech Stack:** Python 3.13, `uv`, pytest, Sphinx (reStructuredText).

**Spec:** none. This plan follows from the licensing assessment of 2026-12-05 (summarised under
"Background"). The decision record written in Task 1 is the spec for Tasks 2–4.

## Background

- The code is Apache-2.0 (`LICENSE`, `pyproject.toml`). The weights have no stated license.
- The initial proposal is **CC-BY-SA-4.0**. The assessment's lean is **CC-BY-4.0** unless keeping
  redistributed fine-tunes open is a firm goal. The weights' license must be chosen in Task 1, not
  assumed.
- Ultralytics 8.4.90 (a runtime dependency) is **AGPL-3.0**. The v3 weights are YOLOv8 checkpoints
  trained with Ultralytics, probably from Ultralytics' pretrained COCO weights. Ultralytics' stated
  position is that models trained with its framework fall under AGPL-3.0 unless an Enterprise
  license is held. Whether that holds legally is unsettled, but it limits what Scoutbot can
  credibly grant.
- `docs/models.rst` only says the models were "trained on KAZA aerial survey data". Weight
  ownership and the data's terms of use are not recorded anywhere in the repository.

### Rights holder and approvals (confirmed by the user, 2026-12-06)

- **Licensor: Wild Me / Conservation X Labs.** Wild Me trained the v3 weights and released them
  without a license. This work adds one for them, with their explicit go-ahead. Scoutbot
  maintainers are not the licensor.
- **KAZA Secretariat:** the Secretariat approved the original release. A license that complies
  with the data-sharing agreement needs no new approval, but the Secretariat is told about it as
  a courtesy (Task 3).

### Training-data agreement

Source: "Data Sharing Agreement between Wild Me, Portland, OR USA and Kavango Zambezi
Transfrontier Conservation Area Secretariat, Kasane, Botswana", signed by Wild Me 2022-11-10.
It is kept out of the repository (`notes/` is git-ignored). The terms that bear on the license:

- **Open-source models are expressly allowed (Wild Me clause 4):** the imagery is used "to train
  machine learning models and produce public open-source tools", available to KAZA and
  stakeholders. Nothing requires non-commercial or ShareAlike terms, so the CC-BY / CC-BY-SA
  choice is a policy decision, not a contractual one.
- **No KES data may ship with the models (clause 4):** "the machine learning models will not
  contain or distribute data from the KES data in any way". Nothing published next to the
  weights may include survey imagery, crops or metadata. The same goes for the license file and
  model card.
- **Attribution (clauses 9–11):** credit the KAZA Secretariat and the Partner States (Angola,
  Botswana, Namibia, Zambia, Zimbabwe), the field staff who collected the data, and the funders
  (Vulcan / the Paul G. Allen Family Foundation).
- **No alternative population estimates (clause 5):** no derived count data from the KES may be
  published to produce population estimates for KAZA or any of its strata. Docs and benchmarks
  must not publish counts from KES imagery.
- **Governing law:** Botswana.
- The copy held has no KAZA Secretariat signature or date. Since the Secretariat approved the
  original release, this is noted for the record and does not block this plan.

## Global Constraints

- License identifiers are SPDX identifiers, exactly as SPDX spells them (`CC-BY-4.0`,
  `CC-BY-SA-4.0`, `AGPL-3.0-only`, …).
- The code license (`LICENSE`, `pyproject.toml` `license = "Apache-2.0"`) does not change.
- `MODEL_LICENSE.md` does not go in the wheel: the wheel ships no weights.
- No change to the JSONL result schema, the `pipeline()` return value, or MD5 verification.
- Never claim rights that Task 1 did not confirm. If a question stays open, the docs say so
  plainly rather than implying a clean grant.

## Review Focus

1. **Core ML users:** `v3-coreml` / `v3-cls-coreml` are exported locally and have no hosted file.
   Their license must resolve to the source `.pt` config's. Test in Task 2:
   `test_coreml_configs_inherit_source_license`.
2. **Cache hits:** a model that is already cached must not log the license notice at INFO on
   every run (batch jobs load models thousands of times). Test in Task 2:
   `test_fetch_cache_hit_does_not_log_license_notice`.
3. **A new hosted config added without a license:** it must fail CI, not ship unlicensed. Test in
   Task 2: `test_every_hosted_config_declares_license`.
4. **Direct bucket downloads** (curl, hub tooling) never see the docs or the log. A license file
   must sit next to the weights in both buckets (Task 3).
5. **KES data published next to the weights:** the license file, model card, docs or bucket must
   carry no survey imagery, crops or counts (agreement clause 4). Covered by Task 1's provenance
   check of `examples/` and the content rule in Task 3.

---

## Task 1: Decision gate — confirm rights and choose the license (user and rights holders)

No code. This task produces `docs/specs/2026-12-05-model-licensing-design.md`, which records:

- [ ] **Licensor (settled):** Wild Me / Conservation X Labs, with their go-ahead (see "Rights
  holder and approvals"). Record who gave the go-ahead and when, and ask for it in writing if
  only a verbal go-ahead exists. Wild Me / Conservation X Labs also sign off the final license
  choice and the attribution text below.
- [ ] **Base weights:** whether training started from Ultralytics' pretrained YOLOv8 weights
  (check the training config or `ckpt['train_args']['model']` in the `.pt`).
- [ ] **Ultralytics position:** pick one and record why:
  (a) accept AGPL-3.0 for the weights as the conservative reading;
  (b) hold an Ultralytics Enterprise license that permits relicensing;
  (c) license the weights under CC terms and document the Ultralytics claim as an open risk for
  users; or (d) defer, and retrain on a non-AGPL architecture later (Out of scope here).
- [ ] **Training-data terms (largely settled):** summarise "Training-data agreement" above in
  the decision record, citing the agreement by title and date only. Do not quote it at length.
- [ ] **`examples/` provenance:** find where the seven tracked `examples/*.jpg` images came from.
  If any are KES survey imagery, the KAZA Secretariat must have published or cleared them
  (agreement clauses 2, 6, 8); otherwise flag them to the user. Remediation (removal, history
  rewrite) is a separate decision, outside this plan.
- [ ] **License choice:** the SPDX identifier and canonical URL, and the exact attribution text.
  Starting draft, for Wild Me / Conservation X Labs to confirm:
  "Scoutbot v3 models © Wild Me (now Conservation X Labs). Trained on imagery from the KAZA
  Elephant Survey, provided by the KAZA TFCA Secretariat on behalf of the Partner States (Angola,
  Botswana, Namibia, Zambia, Zimbabwe), with thanks to the survey field teams. Funded by Vulcan /
  the Paul G. Allen Family Foundation." Whether to add use restrictions (for example against poaching),
  which would mean an OpenRAIL-M-style license instead of CC.
- [ ] **Gate:** the user confirms the decision record. Tasks 2–4 use its values wherever this plan
  says `<SPDX>`, `<LICENSE_URL>` or `<ATTRIBUTION>`.

**Review checkpoint:** suggested commit message: `Record the model licensing decision`.

---

## Task 2: Declare the license in the model catalog and log it on download

**Files:**
- Modify: `scoutbot/model_store.py` (`CONFIGS` entries `v3`, `v3-cls`; new helper; `fetch()`)
- Modify: `scoutbot/loc/__init__.py` (re-export the helper, matching the existing re-exports)
- Test: `tests/test_model_store.py`

**Interfaces:**
- Produces: `CONFIGS[<pt config>]['license']: str` (SPDX id) and
  `CONFIGS[<pt config>]['license_url']: str`. Core ML configs carry neither; they inherit through
  `source`.
- Produces: `model_license(config: str | None = DEFAULT_CONFIG) -> dict[str, str]` in
  `scoutbot/model_store.py`, returning `{'license': <SPDX>, 'license_url': <LICENSE_URL>}`. It
  follows `source` for `backend == 'coreml'` configs and raises `KeyError` naming the config when
  neither the config nor its source declares a license.

- [ ] **Step 1: Write the failing tests** in `tests/test_model_store.py`:

```python
def test_every_hosted_config_declares_license():
    for name, cfg in model_store.CONFIGS.items():
        if name is None or cfg.get('backend') == 'coreml':
            continue
        assert cfg['license'] == '<SPDX>'
        assert cfg['license_url'] == '<LICENSE_URL>'

def test_coreml_configs_inherit_source_license():
    assert model_store.model_license('v3-coreml') == model_store.model_license('v3')
    assert model_store.model_license('v3-cls-coreml') == model_store.model_license('v3-cls')

def test_model_license_raises_for_undeclared_config(monkeypatch):
    monkeypatch.setitem(model_store.CONFIGS, 'bare', {'name': 'bare.pt'})
    with pytest.raises(KeyError, match='bare'):
        model_store.model_license('bare')

def test_fetch_logs_license_notice_on_download(isolated_registry, caplog):
    # Reuse the download mocking from test_fetch_registers_model_after_download.
    # Assert one INFO record contains '<SPDX>' and '<LICENSE_URL>'.

def test_fetch_cache_hit_does_not_log_license_notice(isolated_registry, caplog):
    # Reuse the setup from test_fetch_uses_registry_when_model_cached.
    # Assert no record at INFO or above contains '<SPDX>'.

def test_loc_reexports_model_license():
    from scoutbot import loc
    assert loc.model_license is model_store.model_license
```

- [ ] **Step 2: Run red.** `uv run pytest tests/test_model_store.py -v`. Expected: the six new
  tests fail (`KeyError: 'license'` / `AttributeError: model_license`).
- [ ] **Step 3: Implement.** Add `license` and `license_url` to `v3` and `v3-cls`. Add
  `model_license()`. In `fetch()`, after the `log.info(f'Saved: ...')` line on the download path
  only, log one INFO line:
  `f'Model {cfg["name"]} is licensed {lic["license"]} ({lic["license_url"]}), separately from the Apache-2.0 code; see docs/models.rst.'`
  The cache-hit and registry-hit paths stay at their current log levels and add nothing. A short
  WHY comment on the `CONFIGS` fields: the weights' license differs from the code's.
- [ ] **Step 4: Run green**, plus the quality gates:
  `uv run pytest -m "not slow"`, `uv run ruff format --check .`, `uv run ruff check .`,
  `uv run mypy scoutbot`.

**Review checkpoint:** suggested commit message:
`Declare the model weights' license in CONFIGS and log it on download`.

---

## Task 3: Put the license next to the weights (repository file and buckets)

**Files:**
- Create: `MODEL_LICENSE.md` (repository root)

- [ ] **Write `MODEL_LICENSE.md`** with: the licensor (Wild Me / Conservation X Labs); the files it covers (both `.pt` artifacts by name and MD5,
  plus locally exported `.mlpackage` bundles as derivatives); the SPDX id, URL and full
  `<ATTRIBUTION>` text; the training-data credit; and, as Task 1 decided, the Ultralytics AGPL-3.0
  note. Link the license's canonical legal text rather than copying it. Text only: no survey
  imagery, crops, counts or survey metadata (agreement clause 4).
- [ ] **Upload it to both buckets** as `LICENSE.md` next to the weights:
  `gs://osw-public-models/scoutbot/LICENSE.md` and the Azure `localizer` container. This is a
  manual step by the user, since uploads go to a public bucket. If Azure is still unavailable
  (see `docs/models.rst`), note that next to the existing Azure upload item in `docs/roadmap.rst`.
- [ ] **Verify:** `curl -sI https://storage.googleapis.com/osw-public-models/scoutbot/LICENSE.md`
  returns `200`.
- [ ] **Courtesy notice to the KAZA Secretariat** (the user, or Wild Me / Conservation X Labs,
  after the license is live). Say that the already-approved v3 models now carry `<SPDX>`, give
  the attribution wording, and link `MODEL_LICENSE.md`. Record the date sent in the decision
  record.

**Review checkpoint:** suggested commit message: `Add MODEL_LICENSE.md for the hosted weights`.

---

## Final task: Documentation pass

Update each doc below, or record why no update is needed:

- `docs/models.rst`: new "License and attribution" section: the weights' license, how it differs
  from the code's, the attribution text, Core ML exports inheriting it, the bucket `LICENSE.md`,
  and a link to `MODEL_LICENSE.md`. Expand "Model provenance" with the ownership and training-data
  facts from Task 1.
- `README.md`: a short "License" section: code Apache-2.0, models `<SPDX>`, link to
  `docs/models.rst`.
- `docs/security.rst`: the dependency-posture note that Ultralytics is AGPL-3.0, and what that
  means for anyone redistributing an application built on Scoutbot.
- `docs/usage.rst`: one line on the download-time license notice.
- `docs/roadmap.rst`: add the deferred items from Out of scope.
- `CHANGELOG.rst`: model weights now carry a stated license; the download-time notice; the AGPL
  note.
- `docs/configuration.rst`, `docs/installation.rst`, `docs/coreml.rst`, `docs/performance.rst`,
  `docs/development.rst`, `docs/api.rst`, `docs/cli.rst`: expected to need no change. Confirm
  `model_license` renders in `docs/api.rst` if it auto-documents `model_store`.
- [ ] **Verify:** the Sphinx build (as `docs/development.rst` documents it) finishes with no new
  warnings.

**Review checkpoint:** suggested commit message:
`Document the model weights' license separately from the code license`.

---

## Notes for future model work (retraining, YOLO11, removing Ultralytics)

Planned follow-on work includes retraining, moving to YOLO11, and dropping Ultralytics. These
notes carry this investigation's findings forward so that work does not start from scratch. They
are inputs to that work's own spec, not tasks in this plan. Anything marked *(verify)* comes from
memory and was not checked during this investigation.

### Licensing is decided per artifact

- Each new set of weights needs its own license decision and its own `license` / `license_url`
  in `CONFIGS`. Task 2's per-config fields and `model_license()` are built for that, so v3 and
  a future v4 can carry different licenses side by side.
- Write a provenance block for every new model, in `MODEL_LICENSE.md` and `docs/models.rst`:
  - the licensor
  - the training code and its license
  - the base or pretrained weights and their license
  - each training-data source and the agreement that covers it
  - the attribution text
  - the artifact filename and MD5
- The CC-BY vs CC-BY-SA choice made for v3 binds only things derived from the v3 weights. A
  model retrained from scratch or from other base weights can be licensed differently. Picking
  one license family now keeps the model line consistent for users.
- Decide who the licensor of a new model is. If SurveyTools trains it, the licensor may be
  SurveyTools, or SurveyTools jointly with Wild Me / Conservation X Labs, rather than Wild Me /
  Conservation X Labs alone.

### YOLO11 does not remove the AGPL question

- YOLO11 is published by Ultralytics under the same AGPL-3.0 / Enterprise terms as YOLOv8
  *(verify the current terms at decision time)*. Moving to YOLO11 through the `ultralytics`
  package leaves the Task 1 Ultralytics question exactly where it is for v3.
- Only a no-Ultralytics stack changes the answer. That stack needs **all three** under
  permissive terms: the training code, the pretrained base weights (COCO checkpoints carry their
  publisher's license), and the inference and export code.
- Candidates to evaluate, each license to be verified at decision time:
  - RT-DETR (reference implementation)
  - RF-DETR (Roboflow)
  - YOLOX
  - torchvision detection models
  - Note that some YOLO-family research repos (for example YOLOv7, YOLOv9) are GPL-3.0 *(verify)*,
    which is not an improvement for weights distribution.
- Precedent: MegaDetector maintained Ultralytics-based and non-Ultralytics-licensed variants side
  by side for this reason *(verify current state)*.

### Where Scoutbot depends on Ultralytics today (2026-12-06)

A no-Ultralytics move has to replace each of these:

- `scoutbot/tile_batched/main.py`: `Yolov8DetectionModel` subclasses SAHI's
  `UltralyticsDetectionModel` and loads `ultralytics.YOLO`.
- `scoutbot/tile_batched/sliced.py`: imports `UltralyticsDetectionModel`.
- `scoutbot/tile_batched/coreml_runner.py`: uses `LetterBox`, `scale_boxes` and
  `non_max_suppression` from Ultralytics. The runner itself is Scoutbot-owned, and it checks the
  model-spec contract (one raw output, `nms: False`), which a new architecture's outputs may not
  meet.
- `scoutbot/model_store.py` `export_coreml()`: exports through `ultralytics.YOLO(...).export`.
- `scoutbot/_batch_mp.py`: preloads `ultralytics` in the forkserver.
- `pyproject.toml`: `ultralytics>=8.3,<9`. SAHI (`sahi==0.11.36`) stays, with a non-Ultralytics
  `DetectionModel` subclass.
- Registry metadata: `ModelEntry.framework='yolov8'`.

### The KAZA agreement and retraining

- **Purpose limit (Wild Me clause 4):** the KES data may be used "strictly for the purposes of
  the Collaboration". Training "public open-source tools" is within that purpose, so retraining
  for open models fits it.
- **Who may hold the data (clauses 1, 2, 6):** KES data may not go to third parties without the
  KAZA Secretariat's written permission, except Wild Me's disclosed technical and academic
  affiliates. **Before SurveyTools retrains on KES imagery, confirm that SurveyTools is a
  disclosed Wild Me affiliate, or get the Secretariat's written permission.** This is a
  prerequisite, not a courtesy.
- **Approval of new releases (clause 9):** the Secretariat approved the original release. A new
  model trained on KES data is a new Data Output, so plan to seek approval, not just to notify.
  The v3 courtesy notice in Task 3 is a good moment to raise the planned retraining.
- **Nothing ships with the models (clause 4):** new weights, model cards and evaluation reports
  must not contain or distribute KES imagery, crops or metadata. Evaluation sets built from KES
  data stay private.
- **Counts (clause 5):** evaluation write-ups must not publish counts from KES imagery that could
  serve as alternative population estimates for KAZA or its strata.
- **New data sources:** any non-KAZA training imagery brings its own agreement. Record each
  agreement in the model's provenance block before training, since it may constrain the
  license.

---

## Out of scope

- Retraining on a non-AGPL architecture to remove the Ultralytics dependency from the weights
  (see "Notes for future model work").
- Recording the license in the local model registry (`ModelEntry`) or in result JSONL / batch
  summaries.
- A `scoutbot license` CLI command.
- Licensing the `.onnx` exports (`scout.loc.*.onnx`) still in the bucket but outside the catalog.
  Record them as an open item in `docs/roadmap.rst`.
- Re-hosting the weights under new filenames. The license applies to the existing artifacts and
  their MD5s.
