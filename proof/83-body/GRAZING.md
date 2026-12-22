# Orla • what the underarm normals still know

[Quality](http://127.0.0.1:5204/sculpt/?walk=31dfe971058805cd8e9412d69e711b4a9291200704feecfc63d68ca65a9a4535&run=protect&qa=c72a6ad9ae178e8763fa43f99d1b27f67e1bbbae3bddd14f1a98607fc15c2b26&mode=clay&band=0&panel=quality&region=torso&x=-.12&y=-.23&z=20) · [Screen left](http://127.0.0.1:5204/sculpt/?walk=31dfe971058805cd8e9412d69e711b4a9291200704feecfc63d68ca65a9a4535&run=protect&mode=clay&before=1&versus=tangent&light=60&yaw=-45&region=torso&x=-.12&y=-.23&z=20) · [Screen right](http://127.0.0.1:5204/sculpt/?walk=31dfe971058805cd8e9412d69e711b4a9291200704feecfc63d68ca65a9a4535&run=protect&mode=clay&before=1&versus=tangent&light=-60&yaw=45&region=torso&x=.135&y=-.23&z=20) · [Straight on](http://127.0.0.1:5204/sculpt/?walk=31dfe971058805cd8e9412d69e711b4a9291200704feecfc63d68ca65a9a4535&run=protect&mode=clay&before=1&versus=tangent&light=60&yaw=0&region=torso&x=-.12&y=-.23&z=20) · [Eyelids and lips](http://127.0.0.1:5204/sculpt/?walk=31dfe971058805cd8e9412d69e711b4a9291200704feecfc63d68ca65a9a4535&run=protect&mode=clay&before=1&versus=body&light=35&region=head&x=0.001776&y=-0.394886&z=6.5)

Use **Preserve folds** for the next front experiment. On the left it removes much
of the stray ribbing. On the right the edge still looks stepped when turned
through 45°. This is an open mesh. Nothing behind the visible boundary has been
observed. Leave the front unlocked.

## Why these points matter

The first height sampler needed a stable slope and foreground neighbours.
Reusing its rejection mask for the unit normals threw away some steep
directions too. A triangle can match a direction without dividing by the tiny
front component of that direction.

In two windows located from the shoulders, sample the saved whole-frame normal
field before the joint height filter. Use a new reading only more than three
grid intervals inside the silhouette with a unit direction facing the calibrated
camera. Check displacement along the original perspective rays. Keep the open
boundary and all faces fixed. Leave a 14-sample clearance around blue. Select
only directions with camera z below 0.55.

* At 3,729 vertices anchor depth 80% to the previous solution and 20% to the
  registered four-offset mean.
* Another 60 have a direction but no reliable paired depth. Give the previous
  height one eighth weight. Keep the old evidence labels. Incomplete triangles
  retain their previous direction as a constraint.
* Fit the projected planes. Across an interior edge compare the **signed change
  in the two unit normals** with the corresponding change in the prediction.
  A constant strong penalty also removes real candidates for folds. In the
  selected fit the weight falls from 20 to 2 as the predicted turn increases.
  No term spans an open edge. No filtering is applied to either input.

## What survives

[Paired points only](http://127.0.0.1:5204/sculpt/?walk=31dfe971058805cd8e9412d69e711b4a9291200704feecfc63d68ca65a9a4535&run=protect&mode=clay&before=1&versus=shared&light=60&yaw=-45&region=torso&x=-.12&y=-.23&z=20) · [Planes alone](http://127.0.0.1:5204/sculpt/?walk=31dfe971058805cd8e9412d69e711b4a9291200704feecfc63d68ca65a9a4535&run=protect&mode=clay&before=1&versus=planes&light=60&yaw=-45&region=torso&x=-.12&y=-.23&z=20) · [Strong correction](http://127.0.0.1:5204/sculpt/?walk=31dfe971058805cd8e9412d69e711b4a9291200704feecfc63d68ca65a9a4535&run=protect&mode=clay&before=1&versus=grazing&light=60&yaw=-45&region=torso&x=-.12&y=-.23&z=20)

The check uses 7,603 steep triangles and 11,075 shared edges. A second normal
prediction from a torso crop of this photo stays outside the fit. Compare
directions in camera space without fitting a rotation to that crop.

| Treatment | Excess ridges ↓ | Repeated folds kept ↑ | Whole within 5° | Torso within 5° | Both original tests on the front |
| --- | ---: | ---: | ---: | ---: | ---: |
| Weighted directions | 554 | 414 | 5,220 | 2,988 | 417,850 |
| Paired samples only | 340 | 388 | 5,350 | 2,959 | 417,866 |
| Steep planes | 537 | 423 | 5,945 | 3,247 | 417,889 |
| Strong correction | 260 | 386 | 5,298 | 2,925 | 417,872 |
| Preserve folds | 388 | **436** | 5,767 | 3,136 | 417,884 |

Excess means the mesh turns over 5° more than either observation. For 1,318
edges both predictions turn by over 2° and their changes in direction agree
within 2° equivalent. Count a fold as kept if the signed change on the mesh
matches the crop to the same tolerance. This tolerance uses the length of the
difference of the two change vectors, expressed in radians. A change in one
direction can cancel a change in another, so the absolute plane checks matter
too. Among 219 triangles touching an unpaired height, torso agreement rises
from 75 to 92. All of these tests reuse one image. The folds remain hypotheses.

**Tradeoff.** Planes alone give the most individual matches but leave nearly
all the extra ridges. Strong correction loses 28 repeated folds. The lighter
correction retains 22 more than the starting surface, 12 on screen left and 10
on screen right. It removes 166 excess ridges. Median axial movement is
0.135 mm, the 95th percentile 0.807 mm and the largest 2.786 mm.

Across all 624,446 original rays including misses, the selected mesh matches
432,801 depths within 1 mm (down 11) and 586,081 normals within 5° (up 218).
391,747 meet both tests and the four-offset depth limit. The worst visible
depth residual increases from 16.28 to 16.38 mm. Requiring **every** incident
triangle to match the normal and the original height raises the joint count
from 409,841 to 409,896. The 1,536-row check rises from 118,945 to 118,973
of 159,159. The five fine-detail regions, four colour probes, silhouette and
12,586 boundary vertices stay unchanged.

## Refit with two depth predictions withheld

Fit the camera and surface with offsets 0 and 2. Check offsets 1 and 3 in
blocks outside depth registration. Of 282 steep points left after the border
and block exclusions, the selected fit changes depth agreement from 201 to
218, normal agreement from 268 to 264, and joint agreement from 195 to 204.
Median absolute depth error falls from 0.703 to 0.619 mm. The maximum grows
from 3.09 to 3.92 mm. Planes alone reach 209 joint matches. The offsets test
sensitivity to padding. They cannot establish true anatomical depth. These
checks have informed model selection. No holdout character was used.

## Reproduce from saved inputs

Run in order at the repo root with the private Revised inputs and earlier
studies present. Omit `--check` to rebuild the comparisons. The stand-alone
hollow replay starts with the saved photo and predictions and checks the
selected geometry at each step. No image service or GPU rental is involved.

```sh
export THRUM_OFFLINE=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python proof/83-body/h3_grazing_review.py --check
.venv/bin/python proof/83-body/h3_grazing_audit.py --check
.venv/bin/python proof/83-body/h3_grazing_reserve.py --check
.venv/bin/python proof/83-body/h3_hollow.py --fresh
.venv/bin/python proof/83-body/h3_hollow.py --check
```

[Front measurements](grazing-fit.json) · [Triangle checks](grazing-checks.json) · [Padding test](grazing-reserve.json) · [Viewer pins](grazing-study.json)
