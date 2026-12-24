# Which dental detail survives a sheet?

24 December 2026. **A single sheet can retain a useful bite while its relationship to the approved mouth remains uncertain.** We already had four-panel dental captures for Mara, Ivar and Ren. Reusing these older Nano Banana studies gives a comparison, not a head-to-head test against separate edits. No new H3 generation and no decision on the consistency of Nessa's five smiles.

## Paired and mismatched observations

Each character has a source mouth image and one four-panel output containing a front, an oblique, an upper occlusal and a lower occlusal study. Inspect `.cache/review101/sheet2/sheet.jpg` and `regions.jpg` before `identities.jpg`. The original source jaw is open and the lip hides more of the teeth. Only the upper six are compared with the source. We can check both arches in the first two panels of each sheet.

[The study script](dental_sheets.py) verifies the archived pictures against their records, including the three input hashes and the generated colour key. No credentials or raw captures belong in git. The colour key seeds the sampling area and gives a weak indication of arch and order. The existing [local segmenter](CROWNS.md) takes the actual picture and regular point prompts, including a mirror pass. Keep central, lateral and canine pairs only if the upper or lower class sequence is complete. Check extra and missing detections, particularly at the molars. Do not equate these weak labels with an artist's annotation.

For affine cameras, the plane of the two viewing directions has a perpendicular shared by both image planes. Along that common direction, corresponding objects have the same extreme coordinates up to scale and offset when fully exposed. [The evaluator](../../pipeline/inspection/paired_edges.py) searches directions and solves for one common scale and translation along them. Leave a whole crown out of the calibration, then predict the locations of both extreme edges in the second view from the first view. Repeat across every tooth. Report RMS error on the 768 px target panel. Only those two extremes are predicted. No correspondence of canonical 3D points, roll metadata or reconstructed tooth mesh is assumed.

Use all nine pairings including the six wrong-character substitutions. Keep the same keys across all comparisons. Repeat for three contour choices and three spans of the angular search, ±8°, ±18° and ±30°. Check the number of folds reaching limits. Partial occlusion, a moved jaw, perspective, segmentation drift and a changed tooth can all degrade prediction.

| Test at ±18°, likely contours | Mara | Ivar | Ren | Same actor ranks first |
|---|---:|---:|---:|---:|
| Front to turn, both rows | 3.49 | 3.98 | 2.49 | 3/3 |
| Front to turn, upper | 2.37 | 2.68 | 1.11 | 3/3 |
| Front to turn, lower | 6.96 | 1.59 | 4.93 | 1/3 |
| Original to front, upper | 0.62 | 8.27 | 3.19 | 2/3 |
| Original to turn, upper | 1.80 | 5.13 | 3.93 | 2/3 |

All nine settings gave three correct matches for both rows, only one for the lower alone and two for each source-to-sheet comparison. The upper row alone lost a match at the widest span on likely contours. These trials share the same observations. Ivar's original to front hit a limit in all six folds. On inspection much of the upper margin is hidden in the source. The lower rows differ in exposure across the turn. Combined rows also encode how far the person had opened their jaw. A correct match cannot certify the shape of either arch.

The occlusal panels looked especially alike across subjects. A separate local feature check with a 3 px similarity fit reported up to four mutual inliers on the frontal panels from different people. It found 45 inliers over 51% of the upper panel area for Ivar and Ren. The panel includes palate and other tissue. This flags repeated image structure, without establishing copying, tooth identity or independent shape evidence. Settings and coordinates are in `pairs.json`.

## Offline replay

Use the [study environment](README.md#reproduce-the-first-comparison) and fresh output names. The optional local capture command writes the 24 small per-image and mirror files as soon as each finishes and checks the image, sampling and model keys on resume. The replay uses the completed `archivearc1` cache and the earlier `crowncache1` original mouths. No provider, GPU lease, payment or new licence. Local [provenance](../../docs/provenance.md) and [provider restrictions](../../docs/provider-terms.md) apply. Three previously seen development subjects only. Sanaa and Lev stay reserved.

```sh
$p -m unittest tests/test_paired_edges.py tests/test_crown_support.py
$p $s/dental_sheets.py archivearc2 --capture
$p $s/dental_sheets.py sheet4 --cap archivearc1 --source crowncache1
```

The local segmenter took 73.60 s. Offline runs `sheet2` and `sheet3` took 9.59 and 9.58 s. The three figures and full JSON compared byte for byte. The controls include an exact orthographic pair with different roll, a hidden 14 px displacement, mismatched key sets and ties.

For a future sheet trial, keep the same approved neutral and smile, inspect the original as an independent test and compare matched native crop sizes. Include genuine wrong assignments and reproject unseen bearing evidence. Do not regenerate to solve an unverified camera or tooth-address error.
