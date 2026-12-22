# How much of the normal fit depends on the triangle?

[Hollow](http://127.0.0.1:5204/sculpt/?walk=87b819861fddd12dac8f6d28690bd15e98928221b769e3a58c03034240ab2c8d&run=cycle&mode=clay) · [Adjacent triangles](http://127.0.0.1:5204/sculpt/?walk=87b819861fddd12dac8f6d28690bd15e98928221b769e3a58c03034240ab2c8d&run=cycle&qa=f52c458202d596ca96d4dcc759b6702b143592ef7bb26bf3cfbde7aa767bf593&mode=errors&err=fan&band=0&before=1&versus=lines&region=torso&x=.012&y=-.09&z=5.5) · [First hit](http://127.0.0.1:5204/sculpt/?walk=87b819861fddd12dac8f6d28690bd15e98928221b769e3a58c03034240ab2c8d&run=cycle&qa=f52c458202d596ca96d4dcc759b6702b143592ef7bb26bf3cfbde7aa767bf593&mode=errors&err=normal&band=0&before=1&versus=lines&region=torso&x=.012&y=-.09&z=5.5) · [Both](http://127.0.0.1:5204/sculpt/?walk=87b819861fddd12dac8f6d28690bd15e98928221b769e3a58c03034240ab2c8d&run=cycle&qa=f52c458202d596ca96d4dcc759b6702b143592ef7bb26bf3cfbde7aa767bf593&mode=errors&err=both&band=0&before=1&versus=lines&region=torso&x=.012&y=-.09&z=5.5) · [Two depths](http://127.0.0.1:5204/sculpt/?walk=87b819861fddd12dac8f6d28690bd15e98928221b769e3a58c03034240ab2c8d&run=cycle&qa=f52c458202d596ca96d4dcc759b6702b143592ef7bb26bf3cfbde7aa767bf593&mode=errors&err=pair&band=0&before=1&versus=average&region=torso&x=.012&y=-.09&z=5.5) · [Blue edge](http://127.0.0.1:5204/sculpt/?walk=87b819861fddd12dac8f6d28690bd15e98928221b769e3a58c03034240ab2c8d&run=cycle&mode=clay&before=1&versus=lines&region=torso&x=-0.0861437&y=-0.2021017&z=8.07) · [Lids](http://127.0.0.1:5204/sculpt/?walk=87b819861fddd12dac8f6d28690bd15e98928221b769e3a58c03034240ab2c8d&run=cycle&mode=clay&before=1&versus=body&region=head&x=0.001776&y=-0.394886&z=6.5) · [Knuckle](http://127.0.0.1:5204/sculpt/?walk=87b819861fddd12dac8f6d28690bd15e98928221b769e3a58c03034240ab2c8d&run=cycle&mode=clay&region=hand0&x=-0.38059&y=-0.07937&z=38&light=35) · [Quality](http://127.0.0.1:5204/sculpt/?walk=87b819861fddd12dac8f6d28690bd15e98928221b769e3a58c03034240ab2c8d&run=cycle&qa=f52c458202d596ca96d4dcc759b6702b143592ef7bb26bf3cfbde7aa767bf593&mode=clay&panel=quality&band=0&region=torso&x=.012&y=-.09&z=5.5)

**Use Variable depth to compare the broad form on Revised.** It improves the joint result without moving the head, hands, feet or open edges. The front still fails. The depths can disagree by more than twice the allowed error. The left blue edge also retains a turn that may come from the colour boundary.

## What the viewer shows

An original measurement lands on a vertex. Several triangles share that point. Even a small difference in rounding can change which face the rasteriser reports. Open **Quality → Adjacent triangles → Compare torso** and pin a point. The mark reports the best, first and worst angle bands. Teal passes on every adjacent triangle, gold on only some, red on none. Blue marks missing silhouette. Grey identifies unmeasured surface. The original first-hit test stays available under **Both**.

The [audit](h3_fan_audit.py) reopens the GLB and uses geometric face directions. It verifies incidence on every visible measurement, the resulting interval, the original first-hit counts, the packed lossless map and the five protected windows. No shading normals enter the check.

| Reopened hollow | All pass | Mixed | First and original depth | First and mean depth | All and both depths |
| --- | ---: | ---: | ---: | ---: | ---: |
| Continuous folds | 552,528 | 49,056 | 413,853 | 527,951 | 378,720 |
| All corners | 560,445 | 43,433 | 415,873 | 529,451 | 382,632 |
| Repeated mean | 556,381 | 47,334 | 371,703 | 540,310 | 347,120 |
| Variable depth | 560,072 | 43,829 | 416,474 | 530,239 | 383,490 |

All rows use the same 624,446 original measurement positions at 1 mm and 5°. That includes 555 disputed floor samples with no hit. Variable depth reaches 66.69% on both original checks and 84.91% on the mean with the first normal. Using the mean alone improves the latter count but loses 44,771 original joint passes. All corners gains 373 all-pass normals and loses 601 original joint passes relative to Variable depth. At 20 mm and 25°, 590 visible normals still miss on all three new first-hit results. The worst visible original depth error remains 16.28 mm. These are agreements with predictions from one photograph.

## Fit

Start with [Continuous folds](LINES.md). Keep the camera, all faces, support labels and the five complete native windows fixed. Require a measured neighbourhood at least four samples deep. Exclude any triangle with more than 6° spread in observed directions from the editable vertices. Of 1,469,541 vertices, 393,615 were eligible and 393,612 moved on the chosen run. Median change in camera depth was 0.059 mm, p95 0.194 mm and maximum 1.379 mm. All 12,586 open-edge coordinates and all 47,579,136 native silhouette decisions remain unchanged. The 574 under-chin join vertices still lack direct support.

[The plane solver](../../pipeline/depth/integration/fan.py) adds a smooth penalty to the angular fit for each of the three measured corners. It turns up near 4.5° with width 9% of the corresponding cosine loss and gain 65. [All three trials](h3_fan_fit.py) use a 2.6 mm depth scale, six iterations, the same large-error penalty on the original reading and the same original normals.

The four-offset mean includes the original Sapiens2 prediction. Estimate its difference from the original over one eight-sample decoder cycle with four centred placements. All corners limits the correction with a fixed tanh scale of 0.9 sample. Repeated mean removes the correction. Variable depth uses a scale of 0.65 sample times one plus the local variance in squared sample units. When the difference varies rapidly, this reduces the influence of the single depth on the target. Both corrections are capped at 0.9 sample. Depth and normal observations remain untouched.

Check [the exported measurements](fan-fit.json), [adjacent triangles](fan-checks.json) and [viewer record](fan-study.json). The tight eyelid, knuckle and spot measurements remain unchanged. The left blue-edge excess turn decreases from 3.91° to 3.03°. The eight-sample ripple rises from 0.55 to 0.68 µm. A single image cannot establish the true shape at this edge.

## Replay

After [the fold study](LINES.md), use the same saved photo and fields. No additional inference, rental or charge.

```sh
THRUM_OFFLINE=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python proof/83-body/h3_fan_review.py --check
THRUM_OFFLINE=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python proof/83-body/h3_fan_audit.py --check
```
