# Which measured depths can coexist with the normals?

[Whole front](http://127.0.0.1:5204/sculpt/?walk=18b26c405d907880d1bfadc53bb1243f9795729990e134ee9e606b64ecc8166f&run=scalp&qa=ed97d13a0b17c513aa6fcd82e92b657f7aa89bfafd5dc33a530a0a2641646fc5&mode=errors&err=pair&band=0&source=depth) · [Head](http://127.0.0.1:5204/sculpt/?walk=18b26c405d907880d1bfadc53bb1243f9795729990e134ee9e606b64ecc8166f&run=scalp&qa=ed97d13a0b17c513aa6fcd82e92b657f7aa89bfafd5dc33a530a0a2641646fc5&region=head&x=0.001776&y=-0.394886&z=6.5&mode=errors&err=pair&band=0&source=depth) · [Hand](http://127.0.0.1:5204/sculpt/?walk=18b26c405d907880d1bfadc53bb1243f9795729990e134ee9e606b64ecc8166f&run=scalp&qa=ed97d13a0b17c513aa6fcd82e92b657f7aa89bfafd5dc33a530a0a2641646fc5&region=hand1&x=0.3974&y=-0.09&z=7&mode=errors&err=pair&band=0&source=depth) · [Worst first depth](http://127.0.0.1:5204/sculpt/?walk=18b26c405d907880d1bfadc53bb1243f9795729990e134ee9e606b64ecc8166f&run=scalp&qa=ed97d13a0b17c513aa6fcd82e92b657f7aa89bfafd5dc33a530a0a2641646fc5&region=head&x=.0423&y=-.448&z=22&mode=errors&err=pair&band=0&source=depth)

In the **Two depths** view, red means the two estimates are over 2 mm
apart. Gold means the two depth intervals overlap but the surface misses
one or both. Teal passes both depth tests. Blue is a missing sample.
These colours evaluate depth alone. Compare with the [normals](http://127.0.0.1:5204/sculpt/?walk=18b26c405d907880d1bfadc53bb1243f9795729990e134ee9e606b64ecc8166f&run=scalp&qa=ed97d13a0b17c513aa6fcd82e92b657f7aa89bfafd5dc33a530a0a2641646fc5&region=head&x=0.001776&y=-0.394886&z=6.5&mode=errors&err=normal&band=0&source=normal)
before drawing conclusions about the sculpture.

## Count every original ray once

On [Two spans](SCALP.md) the [first-hit audit](h3_front_limits.py)
uses the original 1 mm and 5° tolerances. It keeps both the initial
depth and the registered mean of four readings of this same photo.
The mean includes the first reading.

| Result at a measured ray | Count |
| --- | ---: |
| No surface hit | 555 |
| Depths already incompatible, regardless of angle | 80,887 |
| Both depths and direction pass | 395,542 |
| Depth intervals overlap, only depth fails | 119,478 |
| Both depths pass, only angle fails | 11,733 |
| Depth intervals overlap, depth and angle fail | 16,251 |
| Total | 624,446 |

The surface meets the single depth and normal test at 417,383 rays.
Changing the comparison to repeated depth and the same normals gives
536,945. Do not silently substitute the latter score. The worst miss on
the first depth, at column 739 and row 106, is 16.28 mm. At the same
sample the repeated depth error is 1.09 mm and the direction error is
6.89°. The first-depth score alone can reward the diagonal pattern.

## Test a stronger condition on the actual connections

Can any choice of heights on these camera rays match the depth intervals
and **every incident triangle** at each endpoint? This question helps
when first hits at vertices are sensitive to which triangle wins a tie.
Keep only edges connecting two neighbouring primary samples on the saved
mesh. Never jump across a cut or over a vertex added for detail. Test
horizontal, vertical and both diagonal directions. Give the ideal grid
slightly more room at 1.0002 mm and 5.02°.

| Depth requirement | Rays excluded up front | Direct edges tested | Incompatible edges | Disjoint failing paths |
| --- | ---: | ---: | ---: | ---: |
| First | 0 | 1,275,589 | 18,694 | 29,283 |
| Repeated | 0 | 1,275,589 | 3,880 | 2,382 |
| Both | 80,857 | 1,120,269 | 6,276 | 14,568 |

Several failed edges can share a vertex. The last column selects
**vertex-disjoint** paths of one to sixteen edges, shortest first.
Every selected path requires at least one failing endpoint or interior
sample. Including the excluded rays gives at least 95,425 failures of
this stronger joint requirement on 623,891 visible samples. This bound
applies to the specified ray positions and connections. It does not
apply to the first-hit counts above, arbitrary remeshing, or real anatomy.

The [interval test](../../pipeline/depth/integration/compatibility.py)
uses the calibrated perspective camera. For endpoints A and B let
`k` be inverse camera distance, `z` axial depth towards the camera,
`e` the chord at zero height, and `r` the derivative of B's 3D position
with respect to its axial depth. The actual chord is parallel to
`e + t r` with `t = (zB − zA)/(1 − k zA)`. A shared plane normal must
be perpendicular to this chord. Its dot with each measured normal and
their half-sum must be at least the cosine of the angle limit. Therefore
the length of each of those three vectors projected perpendicular to
the chord must reach the same cosine.

Intersect the resulting quadratic intervals in `t`. Ignore a non-convex
constraint near grazing incidence, which can only admit extra solutions.
Convert to log height differences with `−log(1 − k t)/k`, or `t` for a
parallel camera. Add along the path and compare with the possible
differences of endpoint heights. A failed necessary condition rules
out the path. An overlap is inconclusive.

## Offline check

Use the [selected front replay](SCALP.md#offline-replay) and the original
private observations. The [small record](front-limits.json) includes
the photo, camera, sample and mesh identifiers and a breakdown by
registered crop. Those boxes may overlap.

```sh
export THRUM_OFFLINE=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python -m unittest tests/test_body_front_limits.py
.venv/bin/python proof/83-body/h3_front_limits.py --check
```
