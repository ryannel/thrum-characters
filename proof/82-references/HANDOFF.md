# Phase 2 · private reference studies

Start at the [comparison desk](http://127.0.0.1:5204/references/?study=contour&areas=1). The [roadmap](../../docs/roadmap.md#phase-2-human-reference-generation) tracks completion. Stay within reference evaluation. Sanaa and Lev are reserved until development is demonstrated and a test contract is committed.

## Reopen

From the repository root, use the [installed tools](../../README.md#install-the-tools) and the existing server. Start it only if needed.

```sh
.venv/bin/python proof/80-surface/serve.py --port 5204
```

Choose two sheets and a region. The filmstrip switches both cameras when the angle exists on both sides. Drag and wheel affect both. Hold Shift to change just one. **1∶1** resets the magnification to one display pixel per source pixel. Mark the symptom and record the suspected cause separately, copy the link and open it again in a fresh session. The hash on each side opens its review record. The original source SHA and crop rectangle identify a pixel even when a new set supersedes this one. Native colours are decoded from the archived PNG or JPEG. The skin proxy thresholds warm pixels inside the main silhouette against blue clothing. It can include eyes, mouth or hair. It measures projected coverage only.

## Replay the exploration

Use the reviewed local sources in [sources.json](sources.json). Keep the originals and receipts under `.cache/references82/inputs/<person>/<role>/first/`. The receipts contain private prompts and provider information. Retain the Phase 1 and earlier study inputs at the paths in [bank.py](bank.py). The archived detector is `.cache/face_landmarker.task`. No provider is contacted.

```sh
export THRUM_OFFLINE=1
.venv/bin/python proof/82-references/bank.py orla --plan
.venv/bin/python proof/82-references/bank.py orla
.venv/bin/python proof/82-references/rough.py orla shaded > .cache/references82/shaded.jsonl
.venv/bin/python proof/82-references/rough.py orla orbit --counts 4 6 8 > .cache/references82/orbit.jsonl
node proof/81-sculpt/validate.mjs .cache/references82/orbit.jsonl
```

The local viewer needs `.cache/references82/review` and the [Phase 1 review store](../81-sculpt/HANDOFF.md). Preserve historical review blobs, including colour-only versions before field registration. Missing exact keys must stay missing. Registration checks digests before reuse. Repeating the job restores a damaged derivative. Resolve a missing source by restoring the approved bytes. Never fill gaps by calling the provider.

## Online intake is separate

`capture.py orla shaded` prints a plan with the exact source, model, prompt, forecast and pin. The separate `--submit PIN` makes **one** request on the configured Gemini project. It refuses to overwrite a submitted slot. Review the colour, plan each derivative, and sign off each batch budget before submitting. Refusal ends that request. A failed transfer has unknown billing until reconciled. The [ledger](attempts.json) counts delivered usage at [standard published prices](https://aistudio.google.com/docs/pricing#gemini-nano-banana-3). It excludes prior head creation, historical body studies and unpriced failures. No account balance, licence grant or invoice is implied. Keep raw artwork and fields out of Git and open releases.

## Camera and field checks

The [control](control.py) requires the existing HM08 template and study 78 clothing, including boots. It writes the summary in the study directory and emits validator inputs on stdout. The second command group uses private generated observations. Same-sheet comparisons use common nominal scoring cameras. The measured records retain the original registered export keys. See [field decoding](fields.py) before supplying the maps to any other fitter.

```sh
export THRUM_OFFLINE=1
.venv/bin/python proof/82-references/control.py > .cache/references82/control.jsonl
node proof/81-sculpt/validate.mjs .cache/references82/control.jsonl
.venv/bin/python proof/82-references/garment.py > .cache/references82/garment.json
.venv/bin/python proof/82-references/fields.py orla swim smooth orbit atlas fine
.venv/bin/python proof/82-references/refits.py orla orbit > .cache/references82/orbit.json
.venv/bin/python proof/82-references/refits.py orla fine --counts 4 6 8 front6 rear6 > .cache/references82/fine.json
```

The Antigravity pilot is a private JPEG at `.cache/references82/subscription/sheet.jpg`. Preserve the exact bytes for replay. It used the API text pilot's brief with extra credits disabled. No relay session or CLI is needed to inspect it. The CLI itself was staged outside version control.

## Test the coverage and identity decision

Use **Coverage** in the [V mask comparison](http://127.0.0.1:5204/references/?study=contour&areas=1). The linked windows are defined in fractions of the body bounding height. Front and back show the same windows. Inspect the skin proxy beside colour before interpreting them. Check each side profile separately. A band that disappears in the normal map can still have changed the colour silhouette. Use **Mark a spot** on the exact build to record the disagreement. Compare registration using the matching half-resolution grid, then return to the native sheet for texture.

Run from the root with the archived sources in place. The command with no person on bank.py refreshes the entire *development study*. It does not create new captures. The camera trial takes longer than the image samples.

```sh
export THRUM_OFFLINE=1
.venv/bin/python proof/82-references/bank.py
.venv/bin/python proof/82-references/likeness.py > .cache/references82/identity.json
.venv/bin/python proof/82-references/texture.py orla body subscription ten guided matched orbit shaded-bust atlas fine wide > .cache/references82/samples.json
.venv/bin/python proof/82-references/revision.py beach recut > .cache/references82/revision.json
.venv/bin/python proof/82-references/coverage_study.py multi scan zones beach recut contour core scanmaps zonemaps recutmaps contourslope > .cache/references82/coverage.json
.venv/bin/python proof/82-references/refits.py orla contourslope --counts 4 rear6 8 > .cache/references82/orla-contourslope.json
.venv/bin/python proof/82-references/challenge.py --half > .cache/references82/challenge.json
.venv/bin/python proof/82-references/parts.py orla arun mara ivar ren
.venv/bin/python proof/82-references/ledger.py
```

[Sources](sources.json) is a study registry, including intentionally unsuccessful comparisons. Intake records exact existing bytes after inspection. It never grants production approval. A source from the API has the raw PNG, submission and outcome side by side. The colour half-size grids are local 2 × 2 box reductions. Every field request uses the full parent, transferred as a high-quality JPEG if over 14 MB. Its exact conditioning hash is in the receipt. An unexpected HTTP result stops submission. The first shaped-mask request (local) returned 400 with unknown cause. The V-mask normal pass also returned HTTP 400. Google reported a block for unspecified reasons. These two failures and the two earlier limit responses have no usage data. The registry marks the local slope diagnosis explicitly. No failed request is resubmitted by the replay. Keep failures even when a subsequent plan succeeds.

Set a single subject in the optional private file `.cache/references82/limit-to` to fence submissions during focused experiments. This restriction applies only to paid calls.
