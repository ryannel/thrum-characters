# Which depth corrections preserve the small features?

[Compare measurements](http://127.0.0.1:5204/sculpt/?walk=03722d9ee0330b08d78a0ea80a588776807bda169374fbae2e72efba4d4049f5&run=shared&qa=1572c22760a9706661ffd6e039d3f37c8fa0dfe686d470c80e80593e3b5ab737&mode=clay&panel=quality&band=0) · [Two depth readings](http://127.0.0.1:5204/sculpt/?walk=03722d9ee0330b08d78a0ea80a588776807bda169374fbae2e72efba4d4049f5&run=shared&qa=1572c22760a9706661ffd6e039d3f37c8fa0dfe686d470c80e80593e3b5ab737&before=1&versus=inset&region=torso&x=.01&y=-.085&z=5.5&mode=errors&err=pair&band=0) · [Original errors](http://127.0.0.1:5204/sculpt/?walk=03722d9ee0330b08d78a0ea80a588776807bda169374fbae2e72efba4d4049f5&run=shared&qa=1572c22760a9706661ffd6e039d3f37c8fa0dfe686d470c80e80593e3b5ab737&before=1&versus=inset&region=torso&x=.01&y=-.085&z=5.5&mode=errors&err=both&band=0) · [Compare clay](http://127.0.0.1:5204/sculpt/?walk=03722d9ee0330b08d78a0ea80a588776807bda169374fbae2e72efba4d4049f5&run=shared&mode=clay&light=10&before=1&versus=inset&region=torso&x=.01&y=-.085&z=5.5) · [Face against body only](http://127.0.0.1:5204/sculpt/?walk=03722d9ee0330b08d78a0ea80a588776807bda169374fbae2e72efba4d4049f5&run=shared&mode=clay&light=10&before=1&versus=body&region=head&x=0.001776&y=-0.394886&z=6.5) · [Whole front](http://127.0.0.1:5204/sculpt/?walk=03722d9ee0330b08d78a0ea80a588776807bda169374fbae2e72efba4d4049f5&run=shared&mode=clay)

Keep **45% repeated** on the working front. A change covering 16 samples
improves agreement with measurements withheld from the fit without copying
the diagonal pattern into the mesh. The fine geometry of the face, hands
and feet stays identical. This choice still misses many original measurements.
Keep the front open.

## What changed on reload

| Adjustment | Both depths and all incident normals | Held depth and visible normal | Ripple in µm |
| --- | ---: | ---: | ---: |
| Fine edge, unchanged | 286,374 | 204,467 | 0.409 |
| 4 samples | 290,758 | 204,469 | 3.385 |
| 8 samples | 289,865 | 204,501 | 0.410 |
| 8 samples, 0.7 mm tolerance | 289,634 | 203,635 | 0.409 |
| 16 samples | 289,483 | 204,666 | 0.409 |
| 16 samples, 45% repeated | 289,754 | 206,390 | 0.410 |
| Same with tighter angle | 288,910 | 205,777 | 0.410 |

The first score covers the same 377,262 movable points on the full fit.
The second uses 259,095 common interior points across the whole front
in a separate reconstruction with two offsets. Test against the remaining
two offsets and the original normals at 1 mm and 5°. Higher is better.
The last column measures diagonal energy near period eight on the
adjustable interior. Small values are preferable here. This band can also
contain real shape.

Four samples score highest in the first column and gain only two in the
second. The ripple grows eightfold. Increasing the spacing to 16 suppresses
this pattern. The first four adjustments give the repeated depth 35% weight.
Increasing that share to 45% improves agreement with the withheld pair.
The tighter angle at 4.5° recovers more directions alone but loses on
both combined checks. Previously [using only the mean](TANGENTS.md#reserve-two-depths-before-calibration)
scored 208,684 against the held pair. On the [earlier body comparison](FAN.md)
it gave up 44,771 joint matches with the original. This is a compromise.

Across 624,446 original rays, including missing hits, joint matches rise
from 417,935 to 418,194. Requiring both depths as well raises 391,784 to
395,515. The worst original error stays at 16.38 mm. All 47,579,136
native silhouette decisions stay fixed. All five detail checks, including
3,992 repeated turns within 2°, are identical after export.

The tradeoffs matter. The 99th percentile change in direction is 0.605°.
Over the movable region, all-incident normal matches alone fall from 367,358
to 366,187. On 159,159 points between rays on another normal grid, 118,273
pass, down 700. Median original and repeated depth errors rise from
0.515 / 0.415 to 0.525 / 0.437 mm. Their 95th percentiles fall from
1.629 / 1.056 to 1.625 / 0.965 mm. These are agreements with predictions
from one image. The test does not measure real anatomical accuracy.

## Move the broad shape while keeping the detail

Take the exported [visible jaw and neck](CHIN.md). Free only original
body vertices whose triangles have small changes between measured
directions. Exclude open boundaries, missing measurements, the head,
both hands, both feet, both underarm windows and a four-sample margin.
The 377,262 remaining samples keep their camera rays. Nothing moves in
the five detail windows, including vertices between the measurement rays.

Solve for an **additive displacement** in affine inverse depth. Represent
only the displacement with cubic B-splines. The old triangles stay at
full resolution. The spacing in the table is in samples of the 1,364 ×
2,046 chart. Sixteen samples span two cycles of the prominent diagonal
pattern. Taper the displacement to zero at exclusions. Never filter
the measured fields or resample the old surface onto this lattice.

Each plane keeps its original direction as a prior. Compare it to the
measurement at **each** corner. Use a soft penalty starting at 4.7°
unless otherwise stated. For each of the single and repeated depths,
there is no pull within 0.6 mm. Outside it a Cauchy penalty with a
0.4 mm scale reduces the influence of large misses. A separate term
resists movement away from the previous geometry. Evaluate actual
axial distance under the fitted camera, including the perspective
derivative. Project the whole system onto the lattice and accept only
steps that decrease the full cost.

The four-offset mean includes the original. The weights express a
tradeoff between preserving the first capture and resisting the model’s
sensitivity to padding. Treat them as correlated readings.
We explored shorter displacements and several tolerances on this front
before retaining six comparisons. The split also informed the choice.

## Is a foot in the wrong place or the wrong shape?

For the [two-offset check](TANGENTS.md#reserve-two-depths-before-calibration),
use 6,538 samples below row 1,800, clear of the edge. These are feet and
lower ankle samples on the same exposure. None can move in this study.
Of those, 6,259 pass the normal threshold, nine pass the withheld depth
threshold and only one passes both. Keep these absolute scores.

Fit one constant difference in axial position on the **other** 6,459
calibration samples and subtract it from the test errors as a diagnostic.
A 1.448 mm shift brings the two prediction pairs from 663 to 5,966
matches. The shift for the exported surface is 1.995 mm. This changes
its 1 mm matches from nine to 5,254. The single depth reading moves
from 307 to only 3,019. No mesh or input gets that shift.

Check relative heights directly along complete horizontal and vertical
runs inside the test mask. A constant offset cancels exactly.

| Span on the body grid | Relative depths within 1 mm of the other pair | Median error | 95th percentile |
| --- | ---: | ---: | ---: |
| 4 samples | 11,423 / 11,514 | 0.085 mm | 0.330 mm |
| 16 samples | 7,591 / 7,668 | 0.211 mm | 0.693 mm |
| 32 samples | 3,869 / 3,886 | 0.268 mm | 0.720 mm |

The short-range shape is more repeatable than its position. This does
not verify hidden toe gaps, the heel or the sole. Repeating the predictor
under different padding still uses the same camera and source image.

## Offline replay

Use the saved predictions and earlier comparisons. Run the reserve before
the audit so the viewer receives the held measurements. The last two
commands rebuild and verify only the selected surface.

```sh
export THRUM_OFFLINE=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python proof/83-body/h3_broad_review.py --check
.venv/bin/python proof/83-body/h3_broad_reserve.py --check
.venv/bin/python proof/83-body/h3_broad_audit.py --check
.venv/bin/python proof/83-body/h3_hollow.py --fresh
.venv/bin/python proof/83-body/h3_hollow.py --check
```
