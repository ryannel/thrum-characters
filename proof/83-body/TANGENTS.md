# Keep folds without introducing another ridge

[Face](http://127.0.0.1:5204/sculpt/?walk=d39dd601a6e01c877b10e1764609c93db223a3f729825dc79c28673773b0feef&run=tangent&mode=clay&light=35&before=1&versus=body&region=head&x=0.001776&y=-0.394886&z=6.5) · [Nose](http://127.0.0.1:5204/sculpt/?walk=d39dd601a6e01c877b10e1764609c93db223a3f729825dc79c28673773b0feef&run=tangent&mode=clay&light=60&before=1&versus=corner&region=head&x=.005&y=-.373&z=31) · [Knuckle](http://127.0.0.1:5204/sculpt/?walk=d39dd601a6e01c877b10e1764609c93db223a3f729825dc79c28673773b0feef&run=tangent&mode=clay&light=60&before=1&versus=corner&region=hand0&x=-.38059&y=-.07937&z=38) · [Toes](http://127.0.0.1:5204/sculpt/?walk=d39dd601a6e01c877b10e1764609c93db223a3f729825dc79c28673773b0feef&run=tangent&mode=clay&light=60&before=1&versus=corner&region=foot0&x=0.219&y=0.454&z=18) · [Depth conflict](http://127.0.0.1:5204/sculpt/?walk=d39dd601a6e01c877b10e1764609c93db223a3f729825dc79c28673773b0feef&run=tangent&qa=faea4abdbdaff164f3522ca653f5162ffe442bd62d2a3d08987dae5d4ae98339&mode=errors&err=pair&band=0&before=1&versus=body&region=foot0&x=0.191&y=0.43&z=8.5) · [Cover rim](http://127.0.0.1:5204/sculpt/?walk=d39dd601a6e01c877b10e1764609c93db223a3f729825dc79c28673773b0feef&run=tangent&mode=clay&source=normal&light=70&region=torso&x=-0.0861437&y=-0.2021017&z=8.07) · [Quality](http://127.0.0.1:5204/sculpt/?walk=d39dd601a6e01c877b10e1764609c93db223a3f729825dc79c28673773b0feef&run=tangent&qa=faea4abdbdaff164f3522ca653f5162ffe442bd62d2a3d08987dae5d4ae98339&mode=clay&band=0&panel=quality&region=head&x=.005&y=-.373&z=31)

**Use Weighted directions for local detail on Revised.** The extra crescent under the nose falls away while the eyelids, lip seam and knuckles remain distinct. The broad depth still needs work. This is one open front from one covered photograph.

## Why the first transition failed

Fading a change of height by a varying confidence adds a slope. For a correction `w d`, the slope contains both `w ∇d` and `d ∇w`. That second term can draw a thin line beside the intended one. At the same resolution and triangulation, [mix the old and requested unit directions](../../pipeline/depth/integration/tangents.py) **before** the [pinned solve](h3_edge_detail.py). Use either the mean confidence of a triangle's corners or its square root, then renormalise. The latter keeps more of a measured fold at intermediate confidence. Retain the 0.75 mm soft displacement limit and the confidence penalty on leaving the original surface. Apply no second fade to the height change.

The [comparison](h3_tangent_review.py) checks that the edited vertices never overlap any body correction or changed diagonal. After export, Weighted directions changes 389,964 of 1,469,541 positions. The other 1,079,577, all 12,586 boundary vertices, the 574 inferred jaw connectors and the 47,579,136 silhouette decisions remain fixed. The 1,536-row body check still passes 118,945 of 159,159 interior planes at 5°.

## Do both crops support the change?

In **Quality → Fine detail**, compare the nose under identical light, then inspect the crop normal. The [test](h3_tangent_audit.py) measures a change of normal across ±3 samples minus half the change across ±6, on both axes. The magnitude of this six-component difference is in small-angle degree equivalents. It is a bend diagnostic, distinct from the original ray angle in degrees.

| Surface | Extra bends under nose | Extra bends over five transitions | Repeated folds kept | Quiet samples kept |
| --- | ---: | ---: | ---: | ---: |
| Angle choice | 80 | 221 | 3,543 | 228,041 |
| Linear directions | 7 | 160 | 3,660 | 228,318 |
| Weighted directions | 1 | 142 | 3,735 | 228,668 |

- Extra means larger than the stronger of the tight and wider predictions by over 5° equivalent. The 5,781-point nose strip was chosen on the earlier clay and includes training blocks. The wider test checks 13,905 reserved centres at intermediate confidence, with every endpoint inside the reserved region.
- The [same repeated and quiet tests](LINES.md) count a match within 2° equivalent of the wider crop. Of 15,695 repeated centres, 34 lack a complete visible chord. Keep them in the denominator. The 233,080 quiet centres all have complete chords. All five areas improve on repeated folds, though most are still outside this tight tolerance. The fourth knuckle probe still overshoots, at 1.15° versus 0.10°.
- The upper lid margins turn 24.57° and 37.89°, compared with 0.75° and 5.34° for Body only. Height under the 26 forehead spots has a median change of −0.062 µm as before. Both predictions share the original photo and model. They cannot establish pore geometry or hidden shape.

The [reopened scores](tangent-fit.json) count **417,850 of 624,446** within 1 mm and 5° of the first pair, up 109. The repeated mean and original normals agree on 531,987. Both depth tests and the normal pass on 391,728. Keep 555 missing disputed floor samples as misses. The worst visible depth error is 16.28 mm. The left colour edge still has 2.87° extra turn. Use the [full measurements](tangent-checks.json) and [viewer record](tangent-study.json).

## Reserve two depths before calibration

The usual four-offset mean includes the original reading. [Rebuild the whole chain](h3_depth_reserve.py) with just the even offsets, including the camera estimate. To keep the legacy arithmetic, give each even reading two slots in the four-input mean. Check exact equality to the two-input result, isolate the cache, then export every mesh before measuring against the two odd offsets. Both pairs use the same calibration blocks for their own scale and origin. Test 259,095 common samples more than 10 grid steps from missing readings, in the opposite blocks. This measures sensitivity to image padding in the same model. The same normal observations still enter the fit.

| Source in the two-offset replay | Within 1 mm of odd pair | Also within 5° of original normal | Median absolute depth error |
| --- | ---: | ---: | ---: |
| Original depth | 160,660 | — | 0.738 mm |
| Even pair alone | 237,242 | — | 0.322 mm |
| Closer range | 206,460 | 202,259 | 0.483 mm |
| Repeated mean | 214,215 | 208,684 | 0.464 mm |
| Variable depth | 208,782 | 204,064 | 0.524 mm |
| Weighted directions | 208,785 | 204,463 | 0.524 mm |

**The choice of broad depth changes the conclusion.** Repeated mean beats Variable depth by 5,433 held depth samples. The latter had led against the original reading. The median signed discrepancy between pairs at the feet is +1.894 mm. Weighted directions passes only 9 of 6,538 foot samples at 1 mm against the reserved pair, despite 6,259 passing the original normal. The [full breakdown](depth-reserve.json) includes ranges where the first and training depths differ by over 2 mm. Keep all original scores and investigate that displacement separately. Do not lock this camera.

## Replay

From the repository root with the [saved observations](COVERS.md#offline-replay), build the selected GLB in a new temporary directory. This path requires no saved sculpt or viewer study. It verifies all eight mesh digests and the final first hits, support, winding, intersections and scores before publishing in `.cache/body83/front/hollow/`. On the development Mac the empty-cache path took 178 seconds. No inference or rental.

```sh
export THRUM_OFFLINE=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python proof/83-body/h3_hollow.py --plan
.venv/bin/python proof/83-body/h3_hollow.py --fresh
.venv/bin/python proof/83-body/h3_hollow.py --check
.venv/bin/python proof/83-body/h3_depth_reserve.py --check
```

For the full set of comparison links, first replay [Detail across resolutions](DIAGONALS.md#offline-replay), then run the [fit](h3_tangent_review.py) and [audit](h3_tangent_audit.py).

```sh
THRUM_OFFLINE=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python proof/83-body/h3_tangent_review.py --check
THRUM_OFFLINE=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python proof/83-body/h3_tangent_audit.py --check
```
