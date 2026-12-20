# Ten views beyond heads

Phase 1 • 20 December 2026 • private research assets

## First intersection

Compare the registered colour image to the strict ten-way intersection and to a fit that forgives one miss per voxel.

- [Orla](http://127.0.0.1:5204/sculpt/?a=7896e6ff81c184bd5f50ecb424a1b640d6efa8dd11b30f949a49dd01ac791e30&b=ed4557ce83d8a96849480f5629519daed8c12a4c13396f192fd7bda4f3204a41) loses both wrists and most of the waist. Even the second mesh has pieces floating beside the forearms.
- [Gatehouse](http://127.0.0.1:5204/sculpt/?a=04b337c196a6aa091e1a5027e741107ddd52d128b133031d227f1f171c2bd41e&b=6df5446d8fd78a8b6731b9a0a100717a1c88690f9bfc7f28e1eb26fe15bd524f) retains the passage. The pitched-looking roof, recessed stripe in each pier and almost flat windows are wrong.
- [Dragon](http://127.0.0.1:5204/sculpt/?a=1e7119565d52b908486971bffbcd7fb2e00eabe6a7989562c939b951afe0e368&b=f5c7810f79411d20481d827e2a3f7410eb9c379eeb1e8f510dd0a0925b32737f) loses almost all wing membranes. The second version recovers a broken outline. Look at the floating feet too.

Choose **Depth only** and **Depth + normals** for the paired four-step comparison from exactly the strict seed. **Allow one miss** isolates changing the silhouette rule. The viewer reads the GLB and the same reports as the script. Click either key for its manifest. The thumbnails restore registered cameras. During free orbit the scores refer to the selected source camera.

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

The original portrait upload was blocked before submission. Orla uses her fictional adult design description. The feet separate in profile, the gatehouse shows perspective, and the dragon changes pose. Accept for a stress test only. The last two views are visibly shallower than the requested ±45° in several cases. The initial solution deliberately trusts nominal directions and equal projected heights. The maps are predictions. Ten rotations of one generated sheet cannot validate a real subject. See [generated content terms](https://aistudio.google.com/docs/terms#use-generated) and the [release register](../../docs/provenance.md). Inputs, meshes, review images and detailed provider receipts stay private. No open licence is asserted for them.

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

[Profile](http://127.0.0.1:5204/sculpt/?v=2&a=3ed94502621c716f7e42441f2122337bca33ca0fb0e34e605326d64140009cf5&b=530fc1803320369ff137dce96628e57b88dab44436bd74cb64874178182ffb05) · [Supplied regions](http://127.0.0.1:5204/sculpt/?v=1&mode=support&a=3ed94502621c716f7e42441f2122337bca33ca0fb0e34e605326d64140009cf5&b=530fc1803320369ff137dce96628e57b88dab44436bd74cb64874178182ffb05) · [Rear oblique normals](http://127.0.0.1:5204/sculpt/?v=3&mode=normal&source=normal&a=3ed94502621c716f7e42441f2122337bca33ca0fb0e34e605326d64140009cf5&b=530fc1803320369ff137dce96628e57b88dab44436bd74cb64874178182ffb05)

The full body introduces long thin limbs, bilateral overlap and hidden sides of the torso. In profile the fitted outline is close while the wrist lies on multiple surfaces. At 41 heights, count front-facing crossings through the outer forearm and hand zone. The relaxed fit shows two or more entries on 971/1,580 sampled rays and misses 143. Assuming one ellipse per arm, guided by frontal spans and near depth in profile, gives zero multiple entries and 36 misses. Fitting maps again gives 6 and 87. The last fit improves profile depth agreement from 63.5% to 79.2%, but the rear oblique silhouette drops from 90.3% to 85.9%. Fingers merge, thighs touch and the face lacks usable detail. At about 544 pixels crown to sole and 9 mm grid spacing, head close-up results cannot transfer directly. The visible surface includes the suit and hair. Hidden anatomy, proportions under the suit and facial identity remain unverified.

### 1.2 · Gatehouse

[Front oblique](http://127.0.0.1:5204/sculpt/?v=1&a=19a08f8950e1b2af3fab80c512ac170471c1067e5a943fd4469e9e91386d29b6&b=d2da17dab95dc7ac68b973e6fb7c81dc523885501611133be0e148445919e4d2) · [Rear depth](http://127.0.0.1:5204/sculpt/?v=4&mode=depth&source=depth&a=19a08f8950e1b2af3fab80c512ac170471c1067e5a943fd4469e9e91386d29b6&b=d2da17dab95dc7ac68b973e6fb7c81dc523885501611133be0e148445919e4d2)

All sampled central passage rays stay clear. On two pier patches the relaxed fit already puts 99.1% of triangle normals within 5° of front. The vertical edges still ripple, the roof warps and windows barely register. The alternative builds a new axis-aligned solid from stepped silhouette extents, a manually placed lintel and rectangular cuts around predicted depth steps. It explicitly replaces the entire hull. Median window setback rises from 2.4 to 49.1 model mm on a nominal one-metre building. Recesses agree with the predicted front field by construction. Dark panels, glazing and actual room depth remain ambiguous. From the front oblique, depth agreement falls from 35.6% to 34.7%. The generated roof shows perspective that the shared camera cannot represent exactly.

### 1.3 · Dragon

[Wing thickness alternatives](http://127.0.0.1:5204/sculpt/?a=bd9aeacb2fe15efcae825f5b29779316b62a01c163e9f3591493314fc63a77d7&b=f34e8d6944fd1f7c4c03bba45228885a9d57083b1586d612e1ff11255a24970b) · [Supplied wings](http://127.0.0.1:5204/sculpt/?v=8&mode=support&a=b62bbd2d11d8c04f32e4b7e0716c263214b264592c806b18eec73c0cc25b235a&b=39f392d06ed680af1b2f24de2d1a8464561f38abbf11fe69a7cc943aded54d21) · [Rear failure](http://127.0.0.1:5204/sculpt/?v=5&a=b62bbd2d11d8c04f32e4b7e0716c263214b264592c806b18eec73c0cc25b235a&b=39f392d06ed680af1b2f24de2d1a8464561f38abbf11fe69a7cc943aded54d21)

The torso and neck survive. Relaxation restores much of the wing silhouette but the front-to-back envelope spans a median 270 model mm in the outer wing zone, including gaps between separate surfaces. The alternative follows the front mask and smoothed range relief over a supplied sweep. Two thickness assumptions, 105 and 30 mm, cover 99.2% and 97.6% of frontal wing pixels. Neither thickness is measured. After map fitting the thin option covers 97.1% versus the shared fit's 92.2%. The rear oblique shows a torn-looking root and loose fragments with a drop from 80.5% to 77.8% overlap. The tail is truncated, the legs run together and there are still 13 connected components. Thinning a surface by assumption cannot resolve where it attaches or passes behind the head.
