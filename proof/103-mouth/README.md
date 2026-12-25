# Teeth, lips and the path between expressions

25 December 2026. **The camera sees more of an incisor when the lip moves, even when the incisor stays exactly where it was.** The frontal smile improved and the open vowel recovered most of the missing lower enamel. A side view got worse and the lip still stretches too much. Both aperture fits are development trials on Nessa. Keep the [previous editor file](../102-bearings/PATH.md) for comparison. No approved release, transfer claim or new acquisition. All scripts here are offline. External spend $0.

Open the [frontal smile](http://127.0.0.1:5301/?study=sliptest1&case=smile%2Ffront), [side AA](http://127.0.0.1:5301/?study=sliptest1&case=aa%2Fleft) and its [detector check](http://127.0.0.1:5301/?study=sliptest1&case=aa%2Fleft&plate=detail). Local files include `.cache/review103/closeread2/mouth.jpg`, `.cache/sculpt98/nessa/slip3/Nessa.blend` and `.cache/review101/livepose16/orbit.mp4`. The private images and masters are excluded from git. Use the approved local data subject to the [existing provider and rights notes](../100-cast/README.md).

## Locate an error before choosing an edit

1. Place fixed image columns through the reference opening. Keep the same columns across unoccluded tooth projections, actual first hits and reference readings. The centre of the 1st and 99th x percentiles of the opening defines the window. No local recentering on the sculpt. Missing material has zero visible height but an **unknown** edge. The distance above upper enamel can include lining, gum or shadow. Only the mesh provides material truth.
2. Recover the actual pose, neutral face, evaluated lip coordinates and upper/lower material IDs from Blender. Test candidate camera changes on that same pose. Where suspected, disable one layer at a time in memory, update Blender, capture the outcome and count the new intersections. Never retain the muted copy.
3. Below are medians across the central 10 nominal mm. The independent camera registration sets this scale. The table compares the photograph's probable class with level 2 geometry. The two fits differ only in travel between the named poses.

| View | Measurement in projected mm | Photo | Previous `travel1` | Trial `slip2` |
|---|---|---:|---:|---:|
| Smile front | Opening top to upper enamel | 0.32 | 2.00 | 0.64 |
| Smile low | Opening top to upper enamel | 1.44 | 2.56 | 1.76 |
| AA front | Visible lower enamel | 4.72 | 1.76 | 4.16 |
| AA low | Visible lower enamel | 4.00 | 0.00 | 3.04 |

The smile result depends on the window and classification. At 6 mm the front medians become 1.60, 2.72 and 1.44. The narrow, high-confidence photo mask gives 2.24 at 10 mm. Do not equate any single line with a ground-truth gum measurement. For AA below, the estimate ranges from 3.52 to 4.48 across three masks and three widths. The earlier rig shows zero throughout. See `atline1/exposure.json`, including the paired per-column errors and number of columns supporting each edge.

The front upper edge remained at y = 40.48 in `teeth2` and `travel1`. Muting the neutral and smile contour edits together took the apparent gap from 2.00 back to 0.32. Muting only the smile component caused 564 skin-tooth triangle crossings. On AA, lowering jawOpen from .94 to .90 raised the lower incisor by 0.96 yet **reduced** exposure from 1.76 to 1.44. The lower lip rose with it. Seven tongue-tooth pairs crossed. That falsifies closing the jaw as a stand-alone correction.

## What moved and what failed

[Fit visible borders](../../pipeline/harness/visible_mouth.py) on the subdivided surface, using oriented half-pixel edges in both directions. Reject back surfaces and rays on which the tissue is behind the tooth. Solve a smooth coarse field per expression, with the current lining, obstacle distances and crossing constraints. The [exposure terms](../../pipeline/harness/lip_exposure.py) use anterior views with observed teeth. Only smile uppers and AA lowers drive these terms. [Repeated expression images disagree on the position of the upper incisors](../102-bearings/ENAMEL.md). Repositioning them for each expression would hide that conflict. The open-vowel lower tooth pass requires support in the detector's core, reasonable edge registration and a visible foreground skin sample.

The full aperture scorecard on `slip2` registered 133 improved, 46 regressed, 284 stable, 124 unmeasured and 12 new rows. These correlated rows are diagnostic. The [profile test](../101-alignment/CREST.md) regressed on 22 measures and the wall tests regressed on 91 while improving 16. The tooth-depth comparison improved 17 and lost 6. The left smile lift fell from 8.00 to 7.04 against 8.16. AA left projected opening dropped from 99 to 62 mm² against a provisional 141. The tongue still looks split and the smile still has angular cheeks. **Reject for promotion** despite the front view.

The [colour challenge](../../pipeline/inspection/oral_checks.py) found 25.22 mm² of possible enamel missed in left AA. The classifier labelled only 0.10 mm². The [veto probe](veto_probe.py) keeps this area separate from the training targets. In the recorded lens, 19.40 of those 25.22 mm² have **no lower tooth** along the viewing ray in either build. Another 5.81 reach the far row through the skin, median occlusion depth 36.25 mm on `slip3`. The green overlay marks visible lower teeth, blue a hidden layer and orange no crown. With four earlier alternative lenses, at most 2.92 mm² overlap a visible lower tooth. A different camera can expose a crown and still miss its location. The hue test is a veto, never an anatomical label. These outcomes tell us about the projection and instrument. They do not prove a five-view smile is inconsistent.

## Reproduce

Use the [previous offline setup](../102-bearings/README.md), `travel1`, `headoral2`, `origin2`, `commonfix1`, `angles` and archived expression assets. Change every output name for another run. Results in the new study use `.cache/review103`. The established viewers and sampling tools use their own sibling directories. A standard Python installation without the project's Blender library supports the isolated pure geometry tests.

```sh
export THRUM_OFFLINE=1 HF_HUB_OFFLINE=1 THRUM_SCULPT_SET=nessa
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONPATH=proof/103-mouth:proof/102-bearings:proof/101-alignment:proof/100-cast:proof/83-body:proof/98-sculpt:pipeline
s=proof/103-mouth
b=proof/102-bearings
a=proof/101-alignment
p=.venv/bin/python
mkdir -p .cache/review103
$p -m unittest tests/test_lip_fit.py tests/test_exposure_lines.py tests/test_sampled_cut.py
$p $s/aperture_stack.py focus1
$p $s/aperture_fit.py clear1
$p $s/aperture_master.py slip2 clear1
$p $s/exposure.py atline1 travel1 slip2 teeth2 rimclean1 vd8a line2 --ablate travel1 --cameras
$p $a/mouth.py travel1 openinput1 --actions smile aa --level 2
$p $a/mouth.py slip2 openout1 --actions smile aa --level 2
$p $s/aperture_plate.py closeread2 openinput1 openout1 smile/front aa/front aa/left smile/left
$p $a/lineup.py slippair1 travel1 slip2 --titles Before Trial --states smile/left aa/left smile/front aa/right45 --pixels 370 --width 180 --light -60
$p $a/outline_run.py crestout1 --master slip2 --level 2
$p $a/oral_shape.py slip2 wallout1 --sweep
$p $a/tooth_layers.py slip2 crownsout1 --level 2 --actions smile aa
$p $a/history.py publish sliptest1 openout1 --before openinput1 --gate
```

The last command intentionally exits 2. For the other three comparisons replace `slip2` with `travel1`, use `crestinput1`, `wallinput1` and `crownsinput1` respectively, then publish in the same order. Serve via `$p $a/history.py serve` only if the existing viewer is offline. The browser check `desk_check.py slipbrowser1 --study sliptest1 --sample smile/front` passed at both layouts. The first stack took 9.94, 27.98 and 51.03 s by level. The fit took 41.46 s and the verified install took 15.81 s. The first install attempt compared a cage delta to a changed displacement normal. Check stored raw keys directly, record the evaluated modifier change (maximum component 0.0494 mm here) and compare the entire evaluated mesh before and after reload. Across 22 probes the reload and rigid component differences were zero. Full exposure history took 138.95 s. Per-run timings include contention with simultaneous local verification.

Continue with [between-pose contact](PATHS.md) and [the chin and mandible](CHIN.md).
