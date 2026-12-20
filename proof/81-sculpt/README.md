# Ten views beyond heads

Phase 1 • 20 December 2026 • private research assets

[Open the findings in the shared review](http://127.0.0.1:5204/sculpt/?guide=1) · [Orla](#11--orla) · [Gatehouse](#12--gatehouse) · [Dragon](#13--dragon) · [Independent control](control.md) · [Replay and handoff](HANDOFF.md)

## What generalises

**Keep a shared reconstruction engine for rough surfaces. Give each production domain its own way to supply structure.** The same executable recovered recognisable exterior forms for three very different subjects. It cannot reliably recover one complete object from ten generated first-hit fields. The [reel with two possible interiors](control.md) proves one reason. The [four-view stress test](#predict-six-other-angles) shows how camera and pose errors compound it.

- **Reusable work.** Register and compare observations, optimise camera guesses, carve with strict or relaxed silhouettes, fit visible range and slope, tag supplied shape, export and measure. Even without anatomy a large through passage survives and a torso remains legible. The same operations work with measured-scale renders and a different camera count.
- **Engineering limits.** The local camera search leaves projection and pose errors. Coarse voxels, smoothing, small-component removal and fixed-connectivity displacements can remove thin parts or refill empty rays. More accurate cameras, constraints on confirmed gaps, local refinement and topology changes are reasonable experiments. Finer grids alone failed the hidden-bore test.
- **Information limits.** Matching the first hit in every camera leaves some interior alternatives indistinguishable. A predicted depth scale can drift, a map can copy appearance, and inconsistent masks can demand an impossible surface. There is no unique answer for skin under clothing or for the back of a wing hidden in every view. Ask for a discriminating observation, carry alternatives or flag an assumption.
- **Subject knowledge.** One limb per section, planar construction with rectangular recesses and a membrane of chosen thickness all supply information. Each fixes a local defect and reduces mean silhouette agreement. Only the building example replaces the entire solid. No trial proves that every arm needs an ellipse or every building needs boxes.

For humanoids, carry forward camera and field checks, preserve the unassisted baseline and evaluate the value of a new view on a named failure. Give continuity, anatomical landmarks, joints and editable topology to the character layer. A close-up can add samples to the face and fingers. It cannot by itself decide which overlapping surfaces connect. The [seven neutral heads](../80-surface/HANDOFF.md) remain the detail baseline. Their closure policy and scale assumptions would be inappropriate universal defaults.

## First intersection

Compare the registered colour image to the strict ten-way intersection and to a fit that forgives one miss per voxel.

- [Orla](http://127.0.0.1:5204/sculpt/?a=7896e6ff81c184bd5f50ecb424a1b640d6efa8dd11b30f949a49dd01ac791e30&b=ed4557ce83d8a96849480f5629519daed8c12a4c13396f192fd7bda4f3204a41) loses both wrists and most of the waist. Even the second mesh has pieces floating beside the forearms.
- [Gatehouse](http://127.0.0.1:5204/sculpt/?a=04b337c196a6aa091e1a5027e741107ddd52d128b133031d227f1f171c2bd41e&b=6df5446d8fd78a8b6731b9a0a100717a1c88690f9bfc7f28e1eb26fe15bd524f) retains the passage. The pitched-looking roof, recessed stripe in each pier and almost flat windows are wrong.
- [Dragon](http://127.0.0.1:5204/sculpt/?a=1e7119565d52b908486971bffbcd7fb2e00eabe6a7989562c939b951afe0e368&b=f5c7810f79411d20481d827e2a3f7410eb9c379eeb1e8f510dd0a0925b32737f) loses almost all wing membranes. The second version recovers a broken outline. Look at the floating feet too.

Choose **Depth only** and **Depth + normals** for the paired four-step comparison from exactly the strict seed. **Allow one miss** isolates changing the silhouette rule. The viewer reads the GLB and the same reports as the script. Click either key for its manifest. The thumbnails restore registered cameras. During free orbit the scores refer to the selected source camera.

Use [**Outline errors**](http://127.0.0.1:5204/sculpt/?a=f8eace34b3b6de7f4627a462a9e75dec85d705feed7ecf799e7fddb399e07ca7&b=28aca7bd1c1511f0064ccde6f6db12ea5c7fb256dec6d4aedb91397f72ff616b&mode=errors&v=5) for the clearest view of the lost tail. Blue is missing, orange is extra and grey agrees with the source mask. The overlay uses the recorded camera and the source pixel grid. Drag to pan and scroll to zoom. **Mark a spot** records a zero-based image position. Add an observation, optionally a suspected cause, then **Copy link**. A mark is a screen location at that view. It does not follow a vertex when the model rotates.

### Reproduce this checkpoint

For the initial 15 builds use commit `257aa19`. The current checkout runs the revised trials below. From the repository root with the private observations in `.cache/sculpt81/inputs/{orla,gatehouse,dragon}/{sheet,depth,normal}.png`, exact SHA-256s in the three recipes, Python requirements and local npm dependencies installed, run

```sh
THRUM_OFFLINE=1 .venv/bin/python proof/81-sculpt/run.py orla gatehouse dragon --plan
THRUM_OFFLINE=1 .venv/bin/python proof/81-sculpt/run.py orla gatehouse dragon > .cache/sculpt81/results.jsonl
node proof/81-sculpt/validate.mjs .cache/sculpt81/results.jsonl
THRUM_OFFLINE=1 .venv/bin/python proof/81-sculpt/measure.py .cache/sculpt81/results.jsonl
.venv/bin/python proof/80-surface/serve.py --port 5204
```

[First runs and replay](initial.json) include registration, five surfaces, their GLB checks and the review records. In-process times exclude Python startup. All fifteen record digests matched on reuse. Unrelated head exports and release gates are untouched.

### Input decisions

Nine retained Nano Banana 3 images. Each text-only sheet received one registered near-bright range and one normal pass using the same service. See the [one-shot transport and prompts](capture.py) and [token ledger](attempts.json). Initial estimate US$1.30 for nine outputs. Three initial sheets were lost after delivery because the local receipt writer supplied status twice. After fixing and testing it, one manual replacement per sheet brought the forecast to US$1.95. Actual token estimate US$2.19 across twelve responses, including thinking. No automatic retries, external review calls, switched provider or billing changes. No account balance or invoice is implied.

Automatic approval review blocked sending the local portrait to the provider before submission. Orla uses her fictional adult design description. The feet separate in profile, the gatehouse shows perspective, and the dragon changes pose. Accept for a stress test only. The last two views are visibly shallower than the requested ±45° in several cases. The initial solution deliberately trusts nominal directions and equal projected heights. The maps are predictions. Ten rotations of one generated sheet cannot validate a real subject. See [generated content terms](https://aistudio.google.com/docs/terms#use-generated) and the [release register](../../docs/provenance.md). Inputs, meshes, review images and detailed provider receipts stay private. No open licence is asserted for them.

Including failed receipts, [published token rates](https://aistudio.google.com/docs/pricing#gemini-nano-banana-3) give estimated costs of US$0.69 for Orla, $0.78 for the gatehouse and $0.72 for the dragon. The [calculation](ledger.py) includes input, image and thinking tokens. The twelve request durations sum to 765.7 seconds, with some overlapping. The three accepted study sets average $0.73 each. They required manual choice of the replacement requests, visual selection of inputs, interpretation of defects and hand-authored structural assumptions. No separate human review time was logged. This gives no cost per finished character.

## Revised cameras and shape assumptions

The [numeric record](trials.json) covers the three trials. Each score array is silhouette IoU, fraction of valid depth pixels within 3% of design height, then fraction of valid normal pixels within 25°. Missing geometry fails both map tests. Outside pixels hurt IoU. All cameras count equally in the fit mean. Scores use **reloaded triangles** at the recorded review resolution. The thresholds are rough diagnostics. No production acceptance follows from them.

The original ten-way hull assumes the requested directions and equal heights. The next run fixes the four cardinal views and uses their coarse intersection as a proxy to search yaw, pitch, scale and translation of each remaining camera against its mask. The search is local and can absorb pose changes into the cameras. The fitted dragon high view is only 13.5° above horizontal. That estimate depends on this proxy. The original strict mesh is rescored at the revised cameras as **Before alignment**. Compare it to **Strict outlines** for matched scores. The earlier keys under **Initial** keep their own cameras.

The [existing ray feasibility check](../../pipeline/depth/intervals.py) tests the entire front ray against the nine other masks, independently of grid size, depths and triangle quality. Even with two pixels of allowance on the witnesses, 858 of 53,997 Orla rays, 657 of 63,054 gatehouse rays and 7,593 of 44,613 dragon rays have no possible common point after alignment. These contradictions are conditional on segmentation, orthographic projection and these cameras. They do not prove which input is wrong.

| Trial | Initial strict, rescored | Aligned strict | Relaxed + maps | With assumption |
| --- | ---: | ---: | ---: | ---: |
| Orla | 77.9% | 89.5% | 90.8% | 88.9% |
| Gatehouse | 76.1% | 94.6% | 95.2% | 95.0% |
| Dragon | 43.1% | 76.2% | 79.9% | 78.3% |

Mean fit silhouette IoU. See the [shape adapters](priors.py). Each intervention improves a specific feature while reducing overall silhouette agreement. Select **Support** to see where assumptions supply form. Pink includes an extra grid cell around affected samples. Teal or blue indicates visible incident triangle hits within the depth tolerance. That is evidence of agreement with predictions, never proof of correct shape.

### 1.1 · Orla

[Profile](http://127.0.0.1:5204/sculpt/?v=2&a=7536fcccada19b7327969cbf97c0b930e4a9c6c4b3fb394ee48ed6c6bcc04b8a&b=28273f63ede40469f72f5f4ffcb77ef6400ac97a5702c293bdccd34647e6657f) · [Supplied regions](http://127.0.0.1:5204/sculpt/?v=1&mode=support&a=7536fcccada19b7327969cbf97c0b930e4a9c6c4b3fb394ee48ed6c6bcc04b8a&b=28273f63ede40469f72f5f4ffcb77ef6400ac97a5702c293bdccd34647e6657f) · [Rear oblique normals](http://127.0.0.1:5204/sculpt/?v=3&mode=normal&source=normal&a=7536fcccada19b7327969cbf97c0b930e4a9c6c4b3fb394ee48ed6c6bcc04b8a&b=28273f63ede40469f72f5f4ffcb77ef6400ac97a5702c293bdccd34647e6657f)

The full body introduces long thin limbs, bilateral overlap and hidden sides of the torso. In profile the fitted outline is close while the wrist lies on multiple surfaces. At 41 heights, count front-facing crossings through the outer forearm and hand zone. The relaxed fit shows two or more entries on 971/1,580 sampled rays and misses 143. Assuming one ellipse per arm, guided by frontal spans and near depth in profile, gives zero multiple entries and 36 misses. Fitting maps again gives 6 and 87. The last fit improves profile depth agreement from 63.5% to 79.2%, but the rear oblique silhouette drops from 90.3% to 85.9%. Fingers merge, thighs touch and the face lacks usable detail. At about 544 pixels crown to sole and 9 mm grid spacing, head close-up results cannot transfer directly. The visible surface includes the suit and hair. Hidden anatomy, proportions under the suit and facial identity remain unverified.

### 1.2 · Gatehouse

[Front oblique](http://127.0.0.1:5204/sculpt/?v=1&a=79714489f92ae4543a6fc6584a6e74fd42a06c754bbfef68ee105aa43175c837&b=ccc0aa59a2fbb30cf8f8c0eae89fed865779f56ae7fe0f4c9bbaa96ebbd55346) · [Rear depth](http://127.0.0.1:5204/sculpt/?v=4&mode=depth&source=depth&a=79714489f92ae4543a6fc6584a6e74fd42a06c754bbfef68ee105aa43175c837&b=ccc0aa59a2fbb30cf8f8c0eae89fed865779f56ae7fe0f4c9bbaa96ebbd55346)

All sampled central passage rays stay clear. On two pier patches the relaxed fit already puts 99.1% of triangle normals within 5° of front. The vertical edges still ripple, the roof warps and windows barely register. The alternative builds a new axis-aligned solid from stepped silhouette extents, a manually placed lintel and rectangular cuts around predicted depth steps. It explicitly replaces the entire hull. Median window setback rises from 2.4 to 49.1 model mm on a nominal one-metre building. Recesses agree with the predicted front field by construction. Dark panels, glazing and actual room depth remain ambiguous. From the front oblique, depth agreement falls from 35.6% to 34.7%. The generated roof shows perspective that the shared camera cannot represent exactly.

### 1.3 · Dragon

[Wing thickness alternatives](http://127.0.0.1:5204/sculpt/?a=c02190ebaddf25a50992ddbdae17bc3988a981789a578da4d690ef02e73067f5&b=208fe8ee33f091de6564642763836d958bcfe42d686734338f6fc5c9588434e1) · [Supplied wings](http://127.0.0.1:5204/sculpt/?v=8&mode=support&a=f8eace34b3b6de7f4627a462a9e75dec85d705feed7ecf799e7fddb399e07ca7&b=28aca7bd1c1511f0064ccde6f6db12ea5c7fb256dec6d4aedb91397f72ff616b) · [Rear failure](http://127.0.0.1:5204/sculpt/?v=5&a=f8eace34b3b6de7f4627a462a9e75dec85d705feed7ecf799e7fddb399e07ca7&b=28aca7bd1c1511f0064ccde6f6db12ea5c7fb256dec6d4aedb91397f72ff616b)

The torso and neck survive. Relaxation restores much of the wing silhouette but the front-to-back envelope spans a median 270 model mm in the outer wing zone, including gaps between separate surfaces. The alternative follows the front mask and smoothed range relief over a supplied sweep. Two thickness assumptions, 105 and 30 mm, cover 99.2% and 97.6% of frontal wing pixels. Neither thickness is measured. After map fitting the thin option covers 97.1% versus the shared fit's 92.2%. The rear oblique shows a torn-looking root and loose fragments with a drop from 80.5% to 77.8% overlap. The tail is truncated, the legs run together and there are still 13 connected components. Thinning a surface by assumption cannot resolve where it attaches or passes behind the head.

## What the maps add

Hold the aligned strict seed, four iterations, cameras and depth calibration fixed. Each cell below gives the mean over the ten fitted views. The normal score compares the exported triangle directions with the predicted maps. It cannot certify surface truth.

| Experiment | Outline IoU | Depth within 3% | Normals within 25° |
| --- | ---: | ---: | ---: |
| [Orla](http://127.0.0.1:5204/sculpt/?a=a25005a18f988384d582cdc22660d7d7f3049828b594dfdb62ffee99516c0687&b=673ed45492965828f16064782ff20600cd10e7efaec0652bc2e0cb271aae1fc9&v=1&mode=normal&source=normal), depth → both | 85.4 → 88.9% | 69.8 → 67.8% | 44.1 → 60.6% |
| [Gatehouse](http://127.0.0.1:5204/sculpt/?a=7a7a9f792924ced2a2d42dddec443e6dd271f12c747005df3dc4dd567979f1b1&b=e5a67e9c387119c3fb9b3fa22493163eff2ead1d6048bd0ad0c64fefc8ed1566&mode=normal&source=normal), depth → both | 92.3 → 93.9% | 56.0 → 51.0% | 53.3 → 60.0% |
| [Dragon](http://127.0.0.1:5204/sculpt/?a=ab8736c45c1ec8747b478dd183c0e8f6f1856a3e357e4124b20d182e33264e38&b=4f4596eb687bf231946fe0c8287986ddaa9f945979a2bdb936646fbc09b1a88f&v=5&mode=normal&source=normal), depth → both | 75.5 → 76.3% | 38.7 → 31.4% | 22.1 → 29.9% |

Normals help local direction agreement across the three trials. They cost depth agreement in all three. The [exact reel](control.md) shows a smaller tradeoff and at the finer grid even the unseen normal score goes down. Keep the two terms separable. Direction alone cannot place a surface along a ray. A single range value cannot describe the second surface behind it.

### Predict six other angles

In a separate replay, fit **only** the four cardinal cells from each sheet. Reserve every oblique, high and low cell for evaluation. Each withheld image is centred and scaled by its own outline at the requested angle. No search or range offset is fitted on those six. This gives a deliberately demanding joint test of camera instructions and shape. Depth scores include unknown relative offsets. These cells came from the same provider responses and were already seen during development. They are withheld from this solve only. See [measurements](withheld.json).

| Combined fit | Four fitted silhouettes | Six withheld silhouettes | Six withheld, outlines alone |
| --- | ---: | ---: | ---: |
| [Orla](http://127.0.0.1:5204/sculpt/?a=2eb52ab89a45e342f83415f4948135929fec26c76d10d7a0859cba93a61d5e5b&b=45245a5c92647bf3d8650f534df438f285c49acf94318fdff635e7cda79b3cd1&v=3) | 95.0% | 70.4% | 69.8% |
| [Gatehouse](http://127.0.0.1:5204/sculpt/?a=ef3b50b144377612f5bd913e165c5a2d333d3973771a3bd27048f5998a91fcd2&b=18be209043487b96038534ea88280b5229387f88a0bfbeb1e7c4b474d1bed664&v=1) | 99.8% | 73.9% | 73.9% |
| [Dragon](http://127.0.0.1:5204/sculpt/?a=f52d38c2b700cb539711ccb709468f9b481c586d69a43883332ce0f4e2597444&b=96cfca4723b533a126a3b4a7976b198c55f50e9b9b5fe126c5f7929b01d297b6&v=8) | 88.5% | 48.1% | 48.3% |

At the rear oblique Orla's hands are broad extrusions, the gatehouse roof is seen from a different elevation, and the high view of the dragon shows thick wing slabs. Local map updates barely move the withheld outlines. This comparison cannot say whether the original angles were followed or whether a particular map generator is more accurate.

The four-view gatehouse also exposed a numerical failure. Shrinking just the vertices of each inverted triangle propagated a fold along the wall until the original ten attempts ran out. [Local then whole-step backtracking](../../pipeline/sculpt/fit.py) checks orientation at solve and GLB precision. It took eleven reductions in the hardest step. All nine four-view exports passed, and the 24 ten-view GLBs and all their scores matched the previous revision byte for byte. This check is local. It does not exclude global self-intersections.

### Check the character choice

[Earlier portrait-guided Orla](http://127.0.0.1:5204/sculpt/?a=e1e9edbe4cb2106f2c15c6677bc4113974e2af88c5f92e7b82328060399c5f08&b=bb0853814bffb8cb348c11d33e9dd6baf85a5423093faf65e0dd47ebea82a13e) · [Scores](design.json)

The separate four-view [body study](../65-body-study/README.md) supplies a local design check. Only height and translation change. Neither solver sees that sheet. The arm fit reaches 86.4% overlap from the front and 93.5% in left profile. Even the two source silhouettes agree only 88.1% from the front. Both depict a similar body and pose. Viewers should treat the face and identity as unverified. This check cannot supply missing anatomy.

## Local cost and repeatability

[Benchmark code](benchmark.py) · [Raw samples, stage timings, versions and keys](benchmark.json) · [Reproduction and checks](HANDOFF.md)

```sh
THRUM_OFFLINE=1 .venv/bin/python proof/81-sculpt/benchmark.py > .cache/sculpt81/benchmark.json
```

Measured on an Apple M2 Pro, 12 CPU cores, 32 GiB, arm64, CPython 3.13.17. Three runs from copies of the approved Orla PNGs, each with a fresh derived cache. OpenCV and numerical library thread limits set to one. The child process has no provider credentials and an audit hook blocks Python socket connections and access to the project secret file. Wall times include startup, reading the inputs, checking reusable files, registering evidence images, reloading the exports and publishing the local review records. They exclude experiment setup, provider wait, browser loading and visual review. Apple Clang 21.0.0 compilation into a temporary directory separately took 68, 69 and 63 ms. Timed sculpt jobs had the native library ready. These are cold derived caches on one machine, with potentially warm OS file caches.

| Orla job | Wall time in seconds | Median | Highest process peak |
| --- | --- | ---: | ---: |
| Full eight-stage history | 8.58, 8.48, 8.73 | 8.58 s | 549 MiB |
| Only the three stages needed for the arm fit | 4.92, 4.90, 4.96 | 4.92 s | 523 MiB |
| Unchanged full history | 1.45, 1.70, 1.56 | 1.56 s | 203 MiB |
| Plan changing the last fit from four to three iterations | 0.70, 0.72, 0.76 | 0.72 s | 128 MiB |
| Apply that edit | 1.92, 1.94, 2.07 | 1.94 s | 246 MiB |
| Independent clean rebuild of the edit | 8.32, 8.34, 8.51 | 8.34 s | 545 MiB |
| Resume after restoring a missing depth image | 1.12, 1.20, 1.21 | 1.20 s | 192 MiB |

The shorter run keeps the strict depth reference, the arm seed and its fit. All three record keys match the full run. In the edit, only the last fit and its export check reran. The resulting keys match an independent clean build. Removing the depth image from the disposable copy produced an exact missing-path report in the plan and job. The same job still completed the reel. Restoring the file reused every valid stage. No provider calls, retries or review calls during these runs.

Medians for registration, camera search and the final geometric update were 1.55, 0.30 and 0.81 seconds. Each export check took about 0.16–0.22 seconds. Even an unchanged run verifies about 105 MiB through the cache reader and re-encodes review images. That byte count includes repeat reads and excludes other I/O. It is not physical disk traffic. Skipping diagnostic branches saves more than any single numerical kernel here. Keep the existing NumPy, OpenCV, SciPy and native raster path. Revisit compiled kernels, including Rust, after profiling a higher-resolution workload. No cast throughput or production acceptance target follows from these one-body runs.
