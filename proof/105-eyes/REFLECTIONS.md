# Which pupil edges can constrain the camera?

25 December 2026. **A reflection changes both the apparent size and the centre of the dark part of a pupil. Partial lid closure can fool even a very repeatable measurement.** The new edge test can reject many of these observations. It leaves too little evidence for a general camera lock. In a separate test the optical model made a visible improvement in the eye but changing the assumed pupil depth had little effect on the withheld dental predictions.

## Test the detector

Use the [unchanged crops](source105.py) from the neutral, smile, AA, EE and bite images. Reproduce the original dark-region detector against the saved observations before fitting an ellipse. Every image in the three-quarter set has a large bright spot across the top of the pupil. The left profile has a notch in its upper edge. Bright areas carry no direct evidence of the missing boundary.

[Sample](../../pipeline/inspection/pupil_visibility.py) 128 rays from the dark region. Exclude reflections, check the last outward edge and seek a nearby intensity gradient. Fit an ellipse and check the physical residual and support around its circumference. In the first version omit overlapping 60° sections. Test whether removing a section changes the answer. Reject large disagreements between the inferred ellipse and the measured dark region away from reflections. Even where all these checks pass, a low-contrast lid can supply a remarkably stable false edge. The second version also removes a 135° wedge at 24 orientations and allows previously trimmed points to challenge the answer. Require at least 12 occupied 15° sectors for each usable challenge. Withhold the estimate if no challenge is possible, if the centre changes by over 0.24 nominal mm or area by over 23%. The raw component, intermediate estimates and reasons for rejection remain available.

[Stress test](glass105.py) with an independently known aperture from [transmitted rays](README.md), supersampled four times per axis. The target is the complete apparent stop before lid and glint occlusion. Change the focus, contrast, glint position, size, partial closure and noise, keeping paired inputs identical. These simple synthetic intensities do not reproduce the statistics of portraits. The error flag here is a centre miss over 0.20 mm or absolute fractional area miss over 22%. These are diagnostic cutoffs for the synthetic test. Do not assign those accuracies to real images.

| Study | Cases | Estimates accepted | Accepted in error |
| --- | ---: | ---: | ---: |
| Development, 60° only | 256 | 124 | 22 |
| Development, both | 256 | 97 | 1 |
| New angles and diameters, 60° only | 576 | 250 | 34 |
| New angles and diameters, both | 576 | 200 | 2 |

Development angles 0°, 43°, 62° and 76°. The second challenge was designed after looking at those results. New angles 19°, 56°, 72° and 84°, independent synthetic seeds, diameters 2.65, 3.80 and 4.35 mm. On the 200 retained examples the 90th percentile centre error changed from 0.461 mm for the dark region to 0.018 mm for the ellipse. On the 29 retained bright window cases the median area miss fell from 49.7% to 1.6%. Both remaining incorrect acceptances were shadowed lids. All mixed occlusions were withheld. These are control variations, **not blind character transfer**.

On Nessa only 4 of 37 images pass both checks, compared to 19 with the first. On the two development fixtures the same code accepts 0 of 16 on A and 2 of 16 on B. In two views the registration was already rejected. The dark irises in A do not produce a usable anchor with the original contrast test. Lack of support must not count as a miss of zero or a reason to tune only one portrait. The example panels use green for tested edge candidates and amber for excluded rays. The dashed curve is still shown when the proposed fit is rejected.

## What changes at the mouth?

[Repeat](pin105.py) the [neutral and withheld-smile experiment](../104-neutral/PREDICTION.md). The single optional provider in the earlier trial changes the marker input only. Same five neutral views. No teeth or smile pixels in the new camera objective. Same 24 provisional divisions judged afterwards by withholding each smile angle from triangulation. Bounds are relative to the neutral mouth. An initial run around world zero instead hit the 150 mm search bounds with the head over a metre away. Discard `fixed1`. The new guard rejects that case. The `face` experiment recovers the earlier scores.

| Marker | Photo at 8400 px focal | Photo at original lengths | Known at 8400 px | Known at original lengths |
| --- | ---: | ---: | ---: | ---: |
| None | 18.49 | 22.55 | 9.08 | 7.54 |
| Surface point | 12.22 | 15.63 | 11.46 | 7.19 |
| Approximate optical point | 12.32 | 15.68 | 11.42 | 7.17 |
| Ellipse, narrow check | 12.23 | 14.76 | — | — |
| Ellipse, both checks | 15.92 | 19.57 | — | — |

Values are pooled withheld RMS in pixels. The two middle rows use the same eight neutral dark-region observations on photos. The optical point is 2.8 mm behind the corneal vertex, a fixed approximation to a view-dependent apparent centre. Narrow and both use five and two inferred neutral centres respectively. The known control uses the optical projection through a supported dome for both rows. Carry its local marker offset rigidly into perturbation one. Keep the existing head normal fields fixed. It is an isolated marker experiment. Even good eye measurements need independent lens and gaze validation. Keep the angle ambiguity open at the mouth.

## Offline replay

Use the [study environment](README.md#reproduce) and fresh output names. The source checks include the two [development fixtures](../101-alignment/TRANSFER.md). `fixed2` through `fixed5` write neutral runs under `.cache/review104` and summary records under `.cache/review105`. No external calls, charges or new images from a provider.

```sh
$p -m unittest tests/test_pupil_visibility.py tests/test_pupil_anchor.py tests/test_entrance.py
$p $s/glare105.py glare1 --narrow
$p $s/glare105.py glare2
$p $s/glass105.py control1 --narrow
$p $s/glass105.py control2
$p $s/glass105.py control3 --extra --repeat 6
$p $s/glass105.py control4 --extra --repeat 6 --narrow
$p $s/cast105.py dials1
$p $s/pin105.py fixed2 instrument
$p $s/pin105.py fixed3 instrument --focal 0
$p $s/pin105.py fixed4 photo --focal 0
$p $s/pin105.py fixed5 photo
```

Crops 4.69 and 4.71 s. Synthetic 3.48, 4.52, 9.63 and 8.17 s. Development crops 1.77 s. Camera runs including loads 46.16, 42.53, 44.57 and 53.23 s respectively.
