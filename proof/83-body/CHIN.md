# Follow the visible edge under the jaw

[Compare jaw](http://127.0.0.1:5204/sculpt/?walk=8d2b3594a2a8f63e38e325ef319a4be9678cd5bb76f3c07b288bce2f9881f58e&run=inset&before=1&versus=adaptive&mode=clay&light=10&region=head&x=.003&y=-.33&z=25) · [Look up](http://127.0.0.1:5204/sculpt/?walk=8d2b3594a2a8f63e38e325ef319a4be9678cd5bb76f3c07b288bce2f9881f58e&run=inset&before=1&versus=adaptive&mode=clay&light=10&yaw=25&pitch=25&region=head&x=-.010829&y=-.284536&z=19) · [Inspect crop normals](http://127.0.0.1:5204/sculpt/?walk=8d2b3594a2a8f63e38e325ef319a4be9678cd5bb76f3c07b288bce2f9881f58e&run=inset&mode=normal&source=normal&crop=1&region=head&x=.003&y=-.33&z=25) · [Measurements](http://127.0.0.1:5204/sculpt/?walk=8d2b3594a2a8f63e38e325ef319a4be9678cd5bb76f3c07b288bce2f9881f58e&run=inset&qa=793ad43e1bda967449f4ebebad52235fd82895c6dd4252545d88f44b366bb7d7&region=head&x=.003&y=-.33&z=25&mode=clay&light=10&band=0&panel=quality)

Keep **Fine edge** for the front. Under the chin, look for the line of
short straight steps on the left. The right edge follows a more continuous
curve and the faint fold in the neck survives. The small breaks near
the middle and the dark strip when looking up still need attention.
**The underside has no direct observation.** Leave this view open.

## What changed

Keep the jaw trace from [the depth split](JAW.md) and the [neck
fit](NECK.md). The near and far sides are joined by 572 triangles.
The strip keeps the hollow connected. It has no target normals, no depth
votes and no penalty on the change of direction across the fold.

Subdivide visible triangles within 2.4 full-frame grid pitches of the
trace, leaving its ends alone. Split in the projected chart at the affine
midpoint of inverse distance. A world-space midpoint trial tripped the
transverse crossing check in three nearly coplanar locations. We discarded
it without assuming those were true intersections.

Fit visible planes to the tight head reading. At the original samples,
also constrain the plane directions against full-frame normals and limit
the pull of incompatible heights. Include changes in direction between
adjacent visible faces. Keep vertices on their original camera rays. For
**Fine edge**, repeat on a narrower strip within 0.8 pitch, anchoring
heights to the first fit. All 7,865 extra vertices remain unlabelled.
The closest pair along the traced edge stays 10.26 mm apart in depth.

## Check the shape and the shading separately

| Trial | Wider normals within 5° of 1,085 | Abrupt plane turns | Abrupt shading turns | Both of 2,264 | Both depths and normal |
| --- | ---: | ---: | ---: | ---: | ---: |
| Follow the fold | 520 | 445 | 107 | 370 | 257 |
| More triangles | 520 | 446 | 156 | 369 | 256 |
| Fit only | 614 | 248 | 143 | 376 | 267 |
| Refine and fit | 732 | 172 | 127 | 391 | 272 |
| Fine edge | 723 | 135 | 82 | 395 | 273 |

The wider head prediction is a check after fitting. Sample it within three
pitches of the trace, clear of the inferred join. Median angle falls from
5.15° to 3.71°. The last refinement gives up nine matches there in exchange
for fewer abrupt turns in both the geometry and the displayed shading.

Trace **along** the two visible sides at offsets of ¼, ½, 1 and 2 pitches.
Of 3,384 intervals, count turns that exceed both predicted turns by more
than 5°. Check flat triangles and interpolated vertex normals separately.
Dividing triangles alone preserves the old facets and can make the shading
worse. The last two columns test the original rays within ten pitches of
the curve at 1 mm and 5°. The last column also requires the repeated depth.

Across the full export 417,935 of 624,446 original rays pass both checks,
up 25. Requiring both depths as well leaves 391,784, up 16. The worst
depth error stays at 16.38 mm. No measured point moves more than 4.91 mm
in depth. In the five detail windows 3,992 repeated turns match within
2°, up 38. Quiet matches fall by 101 to 228,570. Excess turns in the
transition regions fall from 142 to 131. The silhouette and 12,586 open
edges are unchanged.

## Reserve two offsets

Rebuild through the jaw with depth offsets 0 and 2. Compare to offsets
1 and 3 after export. The usual interior test excludes **every ray near
the trace** and stays at 204,467 joint matches of 259,095. Use a separate
near-edge sample from the same alternating blocks outside calibration,
without the interior exclusion. On these 873 samples, normal matches rise
from 643 to 674, depth matches stay at 596 and joint matches stay at 481.
The 95th percentile depth error rises from 4.98 to 5.18 mm. The split
shows sensitivity to padding on one photograph. It cannot validate the
hidden shape or establish a depth improvement here.

## Replay with saved predictions

```sh
export THRUM_OFFLINE=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python proof/83-body/h3_chin_review.py --check
.venv/bin/python proof/83-body/h3_chin_audit.py --check
.venv/bin/python proof/83-body/h3_chin_reserve.py --check
.venv/bin/python proof/83-body/h3_hollow.py --fresh
.venv/bin/python proof/83-body/h3_hollow.py --check
```
