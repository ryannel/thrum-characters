# Sculpting foundation · 20 December 2026

[Roadmap boundary](../../docs/roadmap.md#phase-1-sculpting-foundation) · [Study and decisions](README.md) · [Architecture](../../docs/sculpt-pipeline.md#first-engineering-brief) · [Viewer findings](http://127.0.0.1:5204/sculpt/?guide=1)

Phase 1 ends at a rough unrigged surface. Keep the camera, field, visibility, fitting and export work. Supply structural assumptions explicitly. The hardest case is the [dragon from behind](http://127.0.0.1:5204/sculpt/?a=f8eace34b3b6de7f4627a462a9e75dec85d705feed7ecf799e7fddb399e07ca7&b=28aca7bd1c1511f0064ccde6f6db12ea5c7fb256dec6d4aedb91397f72ff616b&mode=errors&v=5). Its wing fit still has 13 components, misses the end of the tail and loses rear coverage. No human capture recipe or production sculpt was approved. Stop here until the next phase is requested. Reserve Sanaa and Lev under the [holdout rules](../../docs/roadmap.md#five-development-characters-and-two-holdouts).

## Inspect saved work first

From the repository root, start the shared server if needed. No model or rebuild is involved.

```sh
.venv/bin/python proof/80-surface/serve.py --port 5204
```

With the private body turn installed, [Sculpt](http://127.0.0.1:5204/sculpt/) opens the first hollow. The character menu holds **Study archive**, **Phase 1 findings**, the head viewer and the reference gallery. Search the archive for older subjects. Explicit paired links keep their original builds. Without the private turn the original paired viewer remains available. See the [viewer map](../../docs/ux-map.md) and [incoming-view check](../83-body/ORBIT.md#check-the-incoming-view-before-advancing).

Run `.venv/bin/python proof/81-sculpt/workspace_check.py --browser '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'` against the server with Orla’s diagnostics present. It saves screenshots and exact URLs in `.cache/body83/sequence/review`. Use `review_check.py` for historical pairs or add `--public` for the public control.

Start with [Phase 1 findings](http://127.0.0.1:5204/sculpt/?guide=1) for comparisons pinned to the measured records. It lists only pairs available locally. Open [Orla in profile](http://127.0.0.1:5204/sculpt/?v=2&a=7536fcccada19b7327969cbf97c0b930e4a9c6c4b3fb394ee48ed6c6bcc04b8a&b=28273f63ede40469f72f5f4ffcb77ef6400ac97a5702c293bdccd34647e6657f) or [the gatehouse](http://127.0.0.1:5204/sculpt/?v=1&a=79714489f92ae4543a6fc6584a6e74fd42a06c754bbfef68ee105aa43175c837&b=ccc0aa59a2fbb30cf8f8c0eae89fed865779f56ae7fe0f4c9bbaa96ebbd55346). A is the common relaxed fit. B supplies arm sections or replaces the building with a constructed solid. Inspect **Support** for pink supplied regions and **Outline errors** for missing blue and extra orange pixels. An asterisk means at least one build withheld that view. Look below the source to see which.

The history menu selects **Initial**, **Aligned** or **4 fit · 6 withheld**. The A and B menus select intermediate stages. Use **Before alignment** against **Strict outlines** for the matched camera trial. Open either key for exact inputs, settings, parent, camera and GLB. Use **Mark a spot**, separate observation from possible cause and copy the link. Verify a report by reopening the exact keys and checking the neighbouring camera. [Review procedure](../80-surface/thrum-merge-review/SKILL.md)

## Public replay

Use the [repository environment](../../README.md#install-the-tools) with CPython 3.13, the pinned Python and npm packages and a C++17 compiler. The first import of the projection module builds its native library if needed, even for a plan. The public test needs neither Blender authoring nor private data. Run from the repository root.

```sh
export THRUM_OFFLINE=1
mkdir -p .cache/sculpt81
.venv/bin/python proof/81-sculpt/run.py reel --plan
.venv/bin/python proof/81-sculpt/run.py reel > .cache/sculpt81/reel.jsonl
node proof/81-sculpt/validate.mjs .cache/sculpt81/reel.jsonl
.venv/bin/python proof/81-sculpt/controls.py > .cache/sculpt81/control.json
.venv/bin/python proof/81-sculpt/audit.py
```

The first job registers five stages. The controls add a finer grid and a run with the axial view entering the fit. Compare the output with [control.json](control.json). At 17 mm expect about 97.1% overlap for **Depth + normals** at **New angle**, yet zero of the 540 through rays clear from **Axial**. Inspect the [marked defect](http://127.0.0.1:5204/sculpt/?a=fc86040290287691f70b7e179a2759e149274d1e8a7dbc5e59a62bd5332d7cad&b=82f5af91352ca271002fe267cfee043f63aeb7b2d457d76bf92ec2b982c1bfbf&mode=errors&mx=0.5&my=0.5&note=Filled+bore&source=mask&v=11&z=2.2), then the [extra observation](http://127.0.0.1:5204/sculpt/?a=fc86040290287691f70b7e179a2759e149274d1e8a7dbc5e59a62bd5332d7cad&b=d70523c6d18a41f71c864acec7c5248b1e6f6311d6e97e637a80fa47d889905e&mode=errors&source=mask&v=11&z=2.2). The second comparison should leave only 93 through rays blocked. [Protocol and limitations](control.md)

Keys include source and numerical environment fingerprints. On a different machine use [Reel](http://127.0.0.1:5204/sculpt/?subject=reel) and the emitted keys to make a new comparison. A missing historical key remains missing. Do not relabel a new build with an old ID. With the server running and Playwright's Chromium installed, check the fresh links and missing-key behaviour.

```sh
.venv/bin/python proof/81-sculpt/review_check.py --public
```

Use `--browser /path/to/chromium` for another local executable. Browser checks block non-loopback requests. Screenshots stay in `.cache/sculpt81/browser`. A clean Git export of the study, pipeline, server, test files and package metadata at `eb5c32c`, with only installed dependencies linked, reproduced the whole control report byte for byte. It registered 15 records, 19 distinct images and 13 distinct GLB and camera combinations. All 156 projected masks agreed pixel for pixel. A local Chromium session restored the marked bore and matched comparison with only the reel in the picker. This was a scripted clean-room test. The separate fresh-agent onboarding study is still unrun.

## Private replay

The accepted bytes are in `.cache/sculpt81/inputs/<subject>/{sheet,depth,normal}.png`. Check the hashes in [orla.json](orla.json), [gatehouse.json](gatehouse.json) and [dragon.json](dragon.json). Keep the original receipts and raw responses there, failed receipts under `lost`, derived stages under `work` and immutable review assets under `review`. Only the last of these supplies the browser. Preserve the catalogue and blobs together. Neither the gallery nor Git contains a backup of these private inputs.

```sh
export THRUM_OFFLINE=1
mkdir -p .cache/sculpt81
.venv/bin/python proof/81-sculpt/run.py orla gatehouse dragon --plan
.venv/bin/python proof/81-sculpt/run.py orla gatehouse dragon > .cache/sculpt81/results.jsonl
.venv/bin/python proof/81-sculpt/measure.py .cache/sculpt81/results.jsonl > .cache/sculpt81/trials.json
.venv/bin/python proof/81-sculpt/run.py --four-views orla gatehouse dragon > .cache/sculpt81/four.jsonl
.venv/bin/python proof/81-sculpt/measure.py .cache/sculpt81/four.jsonl > .cache/sculpt81/withheld.json
.venv/bin/python proof/81-sculpt/design.py .cache/sculpt81/results.jsonl > .cache/sculpt81/design.json
.venv/bin/python proof/81-sculpt/audit.py
.venv/bin/python proof/81-sculpt/review_check.py --links
```

Compare [24 ten-view exports](trials.json), [nine four-view exports](withheld.json) and [three design comparisons](design.json). The design command additionally needs the matching private `proof/65-body-study/sheet.png`. The last browser command expects the whole saved history, including public controls and original keys. Commit `257aa19` made the first 15 records, `c30e143` added alignment and shape adapters, `159b21e` added the final solver guard, controls and measurements, and `eb5c32c` added pixel error review. With only the current sources, the earliest records require the archived review bank or a separate replay of their revision on its original environment.

A job with missing or different input bytes reports the exact paths, runs independent subjects, returns nonzero and never requests a replacement. Restore the approved bytes and repeat. `run.py orla reel --plan` demonstrates this on a public checkout. Keep `capture.py` separate. The [cost ledger](attempts.json) records the historical batch only. Do not infer new spending approval from it.

## Verification at handoff

- The [bank audit](audit.py) checked 123 saved records across development revisions, 207 distinct images and 64 GLB and camera combinations. The Khronos validator reported zero errors and warnings. All 648 browser masks matched the native projection byte for byte. Historical totals depend on which revisions are retained.
- [Chromium checks](review_check.py) opened 72 comparisons, including every Findings link, the initial builds, all ten angles of each revised trial, withheld predictions and the design check. These include repeated views with different incoming URLs. The script restored a saved camera, zoom, light, orbit, crop, mark, note and suspected cause in a new session. A deliberately missing build was refused. The viewer also opened the rear dragon comparison from the guide at 1280, 834 and 390 CSS pixels wide.
- The [surface review draft](../80-surface/thrum-merge-review/SKILL.md) was exercised on the doubled arm, the rear wing regression and the bore. A routine replay needs no visual judgement. The skill folder passed the skill-creator checker. It remains a draft pending the separate fresh-session comparison.
- The full offline suite passed 1,128 Python and 80 JavaScript tests. The public tests include a round trip through the three PNG atlases and a change to the withheld depth and normal fields that leaves the fitted GLB and support counts identical. See [test commands](../../AGENTS.md#choosing-tests).

## Add a subject

1. Copy a recipe to a new JSON path. Change the task, subject, provenance, source decision, inputs, layout, pixel size, scale, camera list, field range, grid spacing and bounds. Remove all shape hooks and their dependent stages to start. For the atlas adapter supply three registered PNGs in a new subject directory. Run `run.py path/to/recipe.json --inputs path/to/images --plan`, then repeat without `--plan`. Use the usual study root to register with the viewer.
2. Keep the first stage a strict, unassisted volume. Use `fit` to name eligible views. Use only fit cameras as alignment anchors. The atlas decoder assumes a white background, linear near-bright range and camera-space normals. Its range maps 224 grey levels to the specified length. Leave headroom for diagonal views. See the [synthetic PNG round trip](../../tests/test_sculpt_control.py).
3. For an alternative source, follow [reel.observe](reel.py) and pass a callable as `adapter` to [run](../../pipeline/sculpt/job.py). Yield one `(View, rgb, metadata)` tuple per named camera. Supply finite depths, valid pixels, a foreground mask and camera normals. Use `absolute` only for known metric range. Encode dependencies of custom generators in the recipe's `inputs` and camera fields. The runner fingerprints callable source files. It cannot infer unlisted external dependencies.
4. For a structural hypothesis, add a separate seed with a named constraint, settings in `priors` and a matching callable in the runner's registry. [Examples](priors.py) receive the fit observations and recipe and return a function of the grid axes and signed field. Return a positive-inside field and same-shaped part tags, zero where no shape was supplied. Keep the baseline, label the assumption and test a different view. The knowledge belongs outside the generic solver.

Use [the budget and test commands](../../AGENTS.md). No phase here changes the release gates, head selections or character export path.
