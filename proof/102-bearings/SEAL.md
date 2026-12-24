# A collision-free resting mouth can still be open

24 December 2026. **The lips fail to close, even on the first of seven saved sculpts.** In the first two, the sliver from below shows mostly gum. A dental row adjustment changes which surface is visible. The later [profile trial](../101-alignment/CONTOUR.md) widens the opening. The remedy belongs on the wet lip surfaces. Retracting the teeth would leave the original hole.

## Isolate the failure

Reopen each master, verify the SHA and evaluated topology, use the same physical aperture and five original cameras from `origin2`, then test five independent pitches and yaws. Count the first 3D surface hit at each sample. Report the two arches, gum, tongue and estimated lining separately. Upper and lower enamel use jaw response. Gums and tongue use mesh material. The lining boundary is an approximate annotation on the material grid. Do not equate any amber lining with an optical leak.

The first pilot combined all visible interior surfaces except enamel into one colour. That obscured the gum. The split in [seal_visibility.py](../../pipeline/inspection/seal_visibility.py) corrects it. A single oral object sample fails a prescribed closed state. Record projected area, height of the longest uninterrupted vertical run, largest connected area and box. Use a valid skin crop and retain unscorable cases as failures to measure. Background and skin remain distinct from the tested parts. A passed view can still have a tunnel onto skin, a tiny subpixel hole, inadequate contact pressure or an intersection. Pair this check with the [contact suite](../101-alignment/RESOLUTION.md), section views and a sweep under changing light.

Below, level two, 0.1 mm sampling. Areas on the inspection plane in mm². The camera, mouth centre and pitch are reused across revisions. No alignment of the lip contour.

| Master at rest | Upper enamel | Gum | Estimated lining |
| --- | ---: | ---: | ---: |
| action6 | 0.00 | 19.92 | 1.50 |
| line2 | 0.00 | 19.92 | 1.50 |
| vd8a | 18.85 | 1.37 | 1.19 |
| jointbase1 | 18.87 | 1.37 | 1.19 |
| teeth1 | 23.77 | 2.06 | 2.37 |
| teeth2 | 24.14 | 1.57 | 2.49 |
| contour3 | 38.59 | 1.19 | 0.88 |

No lower enamel or tongue from this camera at rest. In `contour3` the maximum enamel run is 1.0 mm from below. At the front it covers 1.14 mm². At the right turn, 0.8 mm². In addition to rest, check **every** recipe marked sealed, including blink, sad and lip press. Of the 80 checks on `teeth2` and `contour3`, 34 show an oral object. The three closed actions fail at low angles on both. At the centre of `contour3` the vertical gap at two corresponding control points is about 0.20 mm, and about 0.50 mm on the limit surface. They differ in anterior position by about 0.66 mm. A single vertical distance misses oblique sightlines and smoothing.

## Replay

Use the [study environment](README.md) with the original private caches and new labels. The image reader reopens the Blender files. The first two commands return exit 2 after writing the reports on these baselines.

```sh
$p $s/seal_check.py chronology1 action6 line2 vd8a jointbase1 teeth1 teeth2 contour3 --gate
$p $s/seal_check.py closing1 teeth2 contour3 --all-states --stress --gate
$p $s/closed_stack.py closedmotions1 --master teeth2
$p $s/closed_stack.py earlymotion1 --master teeth2 --departures
$p -m unittest tests/test_seal_visibility.py
```

Read `.cache/review102/<tag>/seal.json`, `comparison.png` and `independent.png`. Times 40.3 s and 22.15 s. For later candidates also check other subdivision levels and a smaller sample step. Private evidence, offline, zero marginal spend.

The 209-state [prior contact harness](../101-alignment/oral_stack.py) omitted the actual blink and lip-press recipes. The new optional pose source leaves the established sequence intact. `closedmotions1` in `.cache/review101` contributes 53 additional samples, including all pairs involving the two missing actions. Subdivision levels 0/1/2 took 6.46, 20.63 and 38.39 s on the original `teeth2`. `earlymotion1` contributes 170 more samples at 5, 10, 17, 23 and 30 percent of each raw jaw and mouth control and the other seven recipes. They are separate diagnostics for the early release of contact. The three levels passed the original contact checks in 12.86, 57.4 and 115.25 s. The cached stencils predict deformations on the starting topology. An installed candidate still needs a fresh reload, actual motion checks and independent viewing. No blind actor used.
