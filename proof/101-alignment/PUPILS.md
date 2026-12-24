# Can we see the same eye in profile?

The near pupil is visible in both neutral references. The calibrated head hides it on both sides. Changing only the camera exposes it, but the centre is still wrong. [Inspect neutral](http://127.0.0.1:5301/?study=gazeprofile2&case=neutral%2Fleft_L) and [smile](http://127.0.0.1:5301/?study=gazeprofile2&case=smile%2Fright_R). This is a failure outside the teeth.

## Reproduce

Use the [study environment](README.md#reproduce-the-first-comparison), the three [camera trials](NEUTRAL.md), the [upper-head registration](SKULL.md) and the [sculpted crowns master](DENTAL.md). Pick unused names. The viewer compares the two subdivision levels so it can also flag lost coverage.

```sh
$p -m unittest tests/test_pupil_anchor.py tests/test_frame_evidence.py
$p $s/pupil_check.py eyes1 --skull skullcheck3 --level 1
$p $s/pupil_check.py eyes2 --skull skullcheck3 --level 2
$p $s/history.py publish eyescompare eyes2 --before eyes1
```

Read `eye.json` for all trial candidates including rejected ones. The detector sees a landmark-centred crop from a cached photograph. Compare compact dark components over three thresholds. Require local contrast and a consistent centre. Ambiguous rivals, uncertainty above 0.55 nominal mm or fewer than two observations return no measurement. A missing visible pupil in the reopened build is a separate failure. The projected distances to any part of the unoccluded eye, to an exposed eye pixel and to the pupil help distinguish displacement from coverage. These are apparent distances in the estimated image plane. A cropped-out surface has no distance to report. No anatomical length can be recovered from these numbers alone.

| Neutral profile | Original | Earlier head | With fields | Later head |
| --- | ---: | ---: | ---: | ---: |
| Left centre miss, nominal mm | Hidden | 4.21 | 3.40 | 5.30 |
| Right centre miss, nominal mm | Hidden | 2.27 | 3.02 | 3.11 |
| Left free point error, px | 91.6 | 29.0 | 20.3 | 22.1 |
| Right free point error, px | 62.8 | 17.4 | 17.9 | 19.3 |

Use the same `teeth2` geometry across all columns. Earlier and later name the head used when estimating the camera. There are 37 eye crops from neutral, smile, AA, EE and bite with usable registration, including seven near eyes in profiles. Two low views failed the detector on one side. All seven profile pupils are hidden with the historical projection and visible at each alternative. The seven observations repeat the same two angles. They cannot count as seven independent cameras.

As a second test leave the head mesh out. Triangulate each putative pupil centre from front, low and oblique images, then project into the excluded profiles. Five cases support all four measurements. The median misses in native pixels are 89.7, 22.4, 20.3 and 22.1 in the same column order. The neutral results are in the table. The gaze might differ and a visible pupil is subject to foreshortening, refraction and lid occlusion. Landmark priors and some eye-region fields influenced the camera trials. Neither test establishes a true yaw. Check contours, independent features and depth before accepting any new camera.

Upper-head texture matching works for changing expressions at a fixed angle. The same mutual SIFT recipe found at most four matches per pair of different angles in these neutral and smile sets. A bundle relying on dense upper-head SIFT tracks would be unsupported here.

`eyetrial2` and `eyetrial3` took 18.79 and 20.22 s locally. The 263 comparable rows were stable at the selected tolerances. The other 27 were unmeasured, including missing centres. Inspected all plates and the browser at desktop and mobile widths. No spend, generation or rig changes. Restricted sources and results stay local.

## Correction to the expression alignment

Use [the corrected vowel comparison](http://127.0.0.1:5301/?study=gazeprofile2&case=aa%2Ffront_L). The older pupil script inverted the live-to-smile map a second time for AA, EE and bite. Both the neutral and the live maps lead to the same fixed smile. Apply the live map, then the inverse neutral map. The largest change to a supported pupil location was 6.92 native px in frontal AA. The former medians were 89.0, 21.7, 20.3 and 22.1. The updated medians above use the corrected maps.

The [composed transform](../../pipeline/inspection/frame_evidence.py) is tested with different rotations, translations and scale, round trips and degenerate matrices. Fresh results `eyesfix1` and `eyesfix2` took 16.38 and 19.62 seconds. All 263 comparable rows were stable across subdivision levels. The original neutral and smile plates at each level were byte-identical to their corrected runs. The separate dental registration already used the right direction. Repeating [the camera experiment](SHARED.md) as `commonfix1` with `--pupils eyesfix1` took 17.53 s. All numeric results matched `cameraone4` exactly, apart from elapsed time. All previous caches were retained. No provider calls or changes to the rig.
