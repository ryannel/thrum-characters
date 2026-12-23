# Arm openings on the hollow front

[Right gap at 45°](http://127.0.0.1:5204/sculpt/?walk=2415e32dc9b970985d6faa19fcac1b0497dd6fb840af84adfdd38025a0dbe2ab&run=opening&region=torso&x=.13379765&y=-.228006&z=22&before=1&versus=headrange&mode=clay&light=-60&yaw=45) · [Left gap](http://127.0.0.1:5204/sculpt/?walk=2415e32dc9b970985d6faa19fcac1b0497dd6fb840af84adfdd38025a0dbe2ab&run=opening&region=torso&x=-.135&y=-.225&z=18&before=1&versus=headrange&mode=clay&yaw=-45&light=60) · [Source normals](http://127.0.0.1:5204/sculpt/?walk=2415e32dc9b970985d6faa19fcac1b0497dd6fb840af84adfdd38025a0dbe2ab&run=opening&region=torso&x=.13379765&y=-.228006&z=22&mode=normal&source=normal) · [Measurements](http://127.0.0.1:5204/sculpt/?walk=2415e32dc9b970985d6faa19fcac1b0497dd6fb840af84adfdd38025a0dbe2ab&run=opening&qa=37ab6d2ef80b48d056df052d4d0d9e89b117e6c5f73df1b3d3039d93476d703e&region=torso&x=.13379765&y=-.228006&z=22&mode=clay&panel=quality&band=0) · [Strong outline](http://127.0.0.1:5204/sculpt/?walk=2415e32dc9b970985d6faa19fcac1b0497dd6fb840af84adfdd38025a0dbe2ab&run=rimtight&region=torso&x=.13379765&y=-.228006&z=22&before=1&versus=headrange&mode=clay&light=-60&yaw=45) · [Severe normal errors](http://127.0.0.1:5204/sculpt/?walk=2415e32dc9b970985d6faa19fcac1b0497dd6fb840af84adfdd38025a0dbe2ab&run=opening&qa=37ab6d2ef80b48d056df052d4d0d9e89b117e6c5f73df1b3d3039d93476d703e&region=torso&x=.13379765&y=-.228006&z=22&before=1&versus=headrange&mode=errors&err=normal&band=2) · [Depth differences](http://127.0.0.1:5204/sculpt/?walk=2415e32dc9b970985d6faa19fcac1b0497dd6fb840af84adfdd38025a0dbe2ab&run=opening&qa=37ab6d2ef80b48d056df052d4d0d9e89b117e6c5f73df1b3d3039d93476d703e&region=torso&x=.13379765&y=-.228006&z=22&before=1&versus=headrange&mode=errors&err=depth&band=0) · [Remaining scalp error](http://127.0.0.1:5204/sculpt/?walk=2415e32dc9b970985d6faa19fcac1b0497dd6fb840af84adfdd38025a0dbe2ab&run=opening&region=head&x=.0423&y=-.448&z=22&mode=clay&yaw=55&light=-60)

Keep **Protect slopes** as the next working surface after
[Head only](PATCHES.md). At 22×, turn the screen-right opening towards
the light. The lower ledge recedes. The upper ribs and a staircase near
the corner are still visible. On the other side the change is smaller.
An edge-on view of the hollow cannot establish the back of an arm.

## Why this fit

| Trial | Sharp rim | Inside | Clay | Kept | Torso | Held | Worst mm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Head only | 80 | 96 | 28 | 34 | 414 | 3,455 | 16.38 |
| No outline limit | 92 | 48 | 13 | 103 | 495 | 3,454 | 16.31 |
| Strong outline | 25 | 161 | 14 | 98 | 497 | 3,455 | 16.33 |
| All steep points | 56 | 68 | 13 | 125 | 539 | 3,427 | 14.59 |
| Strong depth | 57 | 76 | 14 | 99 | 495 | 3,455 | 15.19 |
| Protect slopes | 58 | 74 | 14 | 96 | 499 | 3,454 | 16.25 |

* **Sharp rim** counts turns over 25° at 223 consecutive 3D contour
  points. **Inside** uses 1,699 pairs of neighbouring triangles within
  three samples of the gap. A turn must exceed both the full-frame and
  separately predicted torso turn by more than 5°. **Clay** repeats
  the test with the average shading direction of each triangle.
* **Kept** counts how many of 506 signed bends seen in both predictions
  survive within 2° of the crop. **Torso** counts agreement within 5°
  on 1,276 triangles near the rim. Over the larger steep region, 3,119
  matches rise to 3,210 of 8,016 and excess turns fall from 443 to 424.
* **Held** uses a fresh reconstruction including calibration with offsets
  0 and 2. Compare to 1 and 3 and the original direction at 1 mm and 5°
  on 4,667 arm samples in alternating blocks. Include the rim. A tighter
  test on the 424 disputed samples drops from 46 to 45. All steep points
  improves this subset to 52 but loses 28 matches over both arms. These
  are development comparisons of correlated predictions on one exposure.
* **Worst** measures absolute first-depth error over 12,943 measured
  arm samples on the full build. The whole front's largest remaining miss
  is 16.28 mm on the scalp. Strong depth adds 13 misses above 25° on
  the full front. Protect slopes reduces these misses by two relative
  to the prior surface. Missing samples remain in the denominator.

The best rim by itself raises excess interior turns to 161. Removing
the curve constraint lowers them to 48 but makes the outline more jagged.
The selected compromise improves both. The change in held agreement
gives no evidence of improved absolute range. Keep that uncertainty
visible when deciding whether to lock this view.

## What moved

Use the [same two shoulder windows](GRAZING.md) and 14-sample clearance
from blue. Sample the original normal field at triangle centres before
applying the depth validity mask. For targets require length above 0.9
and a forward component along the calibrated ray above 0.01. Retain the
previous direction otherwise. Of the 419 triangles touching the rim
including the collar, the denser normal field points backwards on 116
and nearly sideways on another 27. Neither this denser field nor the
torso crop enters this local solve. Earlier stages used other observations.

The [curve term](../../pipeline/depth/integration/contour.py) follows
directed exterior edges. It reduces large changes between consecutive
unit tangents in 3D, allowing a chord difference of 0.1 and releasing
projected corners. Differentiate on the original camera rays. Constrain
the signed change of normal across the shared triangle edges as well.
There is no penalty across the gap.

[Protect slopes](h3_opening_fit.py) fixes every measured vertex already
within 1 mm of either reading. The prior takes one quarter of the repeated
depth and three quarters of the old height. Increase depth influence only
when both readings call for the same change by more than 6 mm and a
neighbouring triangle disagrees by over 15°. Limit this influence, retain
a minimum weight on neighbouring changes and use a stronger direction
constraint at measured corners. Several settings were tried in the two
windows during development. The archived trials show the separate
risks of releasing good depths, following range too closely or forcing
a smooth outline.

Of 2,307 moved points, 217 are unsupported rim crossings. Nothing
changes the 47,579,136 native silhouette decisions, topology, marked
support, other detail scores or measured hand folds. The maximum
axial edit is 7.52 mm. The prior jaw and upper-cover inferences remain.
Original direction plus depth passes on 417,376 of 624,446 rays, up one.
Requiring both depths as well leaves 395,541. Keep the front open.

## Offline replay

[Surfaces](opening-fit.json) · [Reload checks](opening-checks.json) · [Held offsets](opening-reserve.json) · [Viewer](opening-study.json)

Reuse the same local inputs as [Head only](PATCHES.md). The 17-stage
fresh replay reproduced all 17 GLB fingerprints in 206.3 seconds on the
development Mac. No new model calls, rentals or cameras.

```sh
export THRUM_OFFLINE=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python proof/83-body/h3_hollow.py --fresh
.venv/bin/python proof/83-body/h3_hollow.py --check
.venv/bin/python proof/83-body/h3_opening_review.py --check
.venv/bin/python proof/83-body/h3_opening_reserve.py --check
.venv/bin/python proof/83-body/h3_opening_audit.py --check
```
