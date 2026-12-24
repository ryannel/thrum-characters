# Is a line in the reference actually present in motion?

24 December 2026. Development on Nessa and two [replay fixtures](TRANSFER.md). [Open the outer eye](http://127.0.0.1:5301/?study=linemap7&case=smile%2Fright45&region=right_eye) or [a failure from below](http://127.0.0.1:5301/?study=linemap7&case=smile%2Flow&region=left_eye). The right eye is the actor's right. Never pool cameras as independent subjects. This is a geometric test. It does not establish identity, absolute physical depths, muscle forces, pores, or animation quality.

## What to inspect

1. On the active source photo only, find elongated valleys using the Hessian at five widths between 0.18 and 1.03 mm. Require local contrast, brighter flanks, consistent orientation and continuation along the line. Suppress duplicate detections across scales. Keep the unaltered image beside the proposals. Restrict cheek windows relative to both the posed and resting corners so exposed teeth do not supply a fold. A shadow or a hair can still propose a line.
2. Project both source estimates and the reopened geometry in the same fixed neutral camera before and during the gesture. For each proposal compute the change in signed normal angle between the two flanks at 1.3 radii on either side. Measure the central depression against two point-map samples 1.6 radii away separately. For an inward valley both should increase. This is change on a ray. A moving crease crossing that ray can also drive the reading. [Skin travel](README.md#why-these-measurements) and [time traces](TRANSFER.md) address the other question.
3. Grade only visible regions with support in the direct and mirrored estimates. They share the original photograph. For angle require the same sign, mean magnitude ≥3° and agreement within the larger of 2.4° or 72% of that magnitude. For sag use 0.045 and 0.055 mm. Reject depth grading unless at least 24 readings have both cues and at least 65% agree on sign and a generous depth envelope. Save the raw supported depths, including disagreement, as diagnostics. Only one of Nessa's 15 smile regions gave gradable depth at these widths. Never translate image darkness into measured mm.
4. Green denotes a ratio of mesh to observed change between 0.52 and 1.8. Amber is weak, red reverses past −0.2 and blue exceeds 1.8. Purple marks an extra change greater than 5.4° where both sources stay below 1.65°. Keep quiet and moving denominators separate. A missing visible surface reduces coverage. Fewer than 24 supported or 18 comparable leaves a region ungraded. The desk reports median absolute error, median observed magnitude and median signed mesh response in the expected direction. Hover for counts. Check the original photograph, side view and visibility too.
5. The shoulders probe both 60% and 175% of the width. Continuity compares the section to its neighbours 0.66 mm along the tangent. Both use the 75th percentile absolute discrepancy. The probes catch small dimples that match a single angle. The synthetic test keeps the centre section exact while introducing a dent. None of these thresholds are calibrated population statistics.

## What changed in Blender

`banks.py` builds a separate geometry modifier on the measured material chart, driven by the existing smile control. Height at rest is zero. Differentiate the area-weighted vertex normals through the triangle cross products and visible barycentric interpolation, then through the bilinear material samples. Keep visibility and the linearization point fixed for a sparse conjugate-gradient solve. Fit all selected cameras at once with a penalty on both deviation and its Laplacian. Bounded anisotropic grooves along the source tracks supply an optional prior. Attenuate a region backed by just one usable view, regardless of subject or side. The mesh on reload decides the result. The linear residual alone cannot.

[Disney's wrinkle work](https://studios.disneyresearch.com/2024/04/26/fast-dynamic-facial-wrinkles/) describes direction-dependent wrinkle response to strain. The current layer is a measured expression endpoint with an editable blend. The skin stretch implementation still needs to predict width and depth at other times and in other gestures. [Disney's eyelid reconstruction](https://studios.disneyresearch.com/2015/07/27/detailed-spatio-temporal-reconstruction-of-eyelids/) combines geometry, image evidence and occlusion reasoning. An unobstructed crease score cannot clear the inner lid or a blink. These are method references only. No external scan, code or weights were added for this experiment.

## Results

Median absolute error in degrees on reopened level four. The first two columns are fit views. The last two use a previously seen development angle excluded from the solve.

| Stage | Right front | Right oblique | Right low | Left low | Extra at right oblique |
|---|---:|---:|---:|---:|---:|
| `stable2` input | 8.08 | 3.21 | 9.60 | 9.43 | 5/39 |
| `groov1` angles alone | 0.71 | 0.28 | 9.26 | 9.48 | 15/39 |
| `bankfit` combined | 2.64 | 1.88 | 6.97 | 11.60 | 22/39 |
| `bankev1` supported grooves | 2.57 | 1.93 | 7.58 | 10.93 | 16/39 |
| `bankhold` quiet and negative constraints | 1.89 | 1.68 | 8.08 | 10.83 | 1/39 |
| `bankrest` reduced prior | 1.73 | 1.23 | 8.95 | 10.38 | 0/39 |

`groov1` failed visual inspection with sparse dents. A single side-view prior produced stacked bands. Earlier two-view prototype `fusion2` was within 0.00241 mm of `bankfit` at level one on smile and AA, outside an exact replay tolerance of 0.0003 mm. The prior now attenuates single-view regions before saturation. Remeasured all candidates. [Relight comparison](../../.cache/review101/preRkc.jpg) shows the dark gap in the inner corner and weak lower-light definition still present. `bankrest` is the conservative test candidate. Its 1,127 equations give a peak 0.108 mm correction before skin coverage. At the right front, shoulder error fell 11.09° to 5.17° and continuity error 3.16° to 2.70°. The desk records 20 improved, six regressed, 43 stable and 51 unmeasured across the three views. A gain in one view cannot cancel a regression. Reference detail on Nessa's smiling forehead was too weak to call by this instrument.

The same `holds` solver at level three on the two development fixtures used the front camera only. [Fixture A](http://127.0.0.1:5301/?study=heldlinesa&case=smile%2Fturn) right front improved 5.67° to 1.27°, oblique 12.15° to 11.52°. [Fixture B](http://127.0.0.1:5301/?study=heldlinesb&case=smile%2Ffront) right front improved 9.36° to 2.60°. The missing smile angle stayed missing. These fixtures have unresolved rig contacts. The earlier broad-to-refined layer also improved brow-raise forehead folds head-on in both actors while worsening the oblique angles. Compare `transferlinesa` and `transferlinesb`. On the right forehead the source-only chart for A had a 3.36 mm vertical offset and a −0.37 to 0.81 change in validation correlation. B was ambiguous. This flags a consistency or alignment problem. It cannot by itself attribute it to the generator.

## Offline replay

Use the [study environment](README.md#reproduce-the-first-comparison), private approved inputs, previously built `stable2` and fresh run names. Builds took 18–21 s locally, 7 s per development fixture, three-view inspection 25–30 s and two Cycles relights 25–29 s each. No paid calls, rentals or transfers.

```sh
$p -m unittest tests/test_crease_profile.py tests/test_inspection.py
$p $s/skin_tracks.py stable2 lineprev --views front right45 low
$p $s/banks.py stable2 linetest --stage restrained
$p $s/skin_tracks.py linetest lineafter --views front right45 low
$p $s/history.py publish linereview lineafter --before lineprev --gate
$p $s/relight.py linetest rake --pixels 566 --samples 16
$p $s/desk_check.py checkline --study linereview --sample smile/front
$p $s/banks.py refined linefit --study fixtureadev1 --level 3 --stage holds
$p $s/skin_tracks.py linefit checka --study fixtureadev1 --level 3 --actions smile brow --views front turn
```

Run the gate separately if scripting, as it returns 2 on a regression. Repeat with `fixturebdev1` and its own labels. The other modes are `angles`, `prior`, `combined`, `evidence` and `holds`. Always follow with [the contact and motion checks](RESOLUTION.md#offline-replay). The desk test on `linemap2` passed the stage switch, gap filter, comparison matrix and both screen sizes. The original `tracks` reports predate the depth veto and quiet-region metrics. Use `probe0` through `probe7` for Nessa and `map` reports on fixtures. Do not mix protocols.

## Whole performance after reload

On the selected Nessa `bankrest` layer the [resolution check](http://127.0.0.1:5301/?study=rescoredbk7&case=smile%2Fhead) passed ten poses at five levels in 55.50 s. All 4,300 rows were stable relative to `stable2`. The 130-frame light and motion check at level two took 107.18 s. The separate interval run took 1,024.48 s. All 650 frames and 645 linear sweeps were clear at the tested levels. Review `.cache/review101/actbk7/orbit.mp4` and `runningbk7`. The light sweep exposed a further issue at the [medial lid](ORBIT.md) even though there were no intersections.
