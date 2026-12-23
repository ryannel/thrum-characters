# Which scalp spikes can a single front resolve?

[At 55°](http://127.0.0.1:5204/sculpt/?walk=18b26c405d907880d1bfadc53bb1243f9795729990e134ee9e606b64ecc8166f&run=scalp&region=head&x=.0423&y=-.448&z=22&mode=clay&before=1&versus=opening&yaw=55&light=-60) · [Tight outline](http://127.0.0.1:5204/sculpt/?walk=18b26c405d907880d1bfadc53bb1243f9795729990e134ee9e606b64ecc8166f&run=captaut&region=head&x=.0423&y=-.448&z=22&mode=clay&before=1&versus=opening&yaw=55&light=-60) · [Normals](http://127.0.0.1:5204/sculpt/?walk=18b26c405d907880d1bfadc53bb1243f9795729990e134ee9e606b64ecc8166f&run=scalp&region=head&x=.0423&y=-.448&z=22&mode=normal&source=normal) · [Unchanged depth stripes](http://127.0.0.1:5204/sculpt/?walk=18b26c405d907880d1bfadc53bb1243f9795729990e134ee9e606b64ecc8166f&run=scalp&qa=ed97d13a0b17c513aa6fcd82e92b657f7aa89bfafd5dc33a530a0a2641646fc5&region=head&x=.0423&y=-.448&z=22&mode=errors&err=depth&band=0&before=1&versus=opening) · [Measurements](http://127.0.0.1:5204/sculpt/?walk=18b26c405d907880d1bfadc53bb1243f9795729990e134ee9e606b64ecc8166f&run=scalp&qa=ed97d13a0b17c513aa6fcd82e92b657f7aa89bfafd5dc33a530a0a2641646fc5&region=head&x=.0423&y=-.448&z=22&mode=clay&band=0&panel=quality) · [Face against the original body fit](http://127.0.0.1:5204/sculpt/?walk=18b26c405d907880d1bfadc53bb1243f9795729990e134ee9e606b64ecc8166f&run=scalp&region=head&x=0.001776&y=-0.394886&z=6.5&mode=clay&light=10&before=1&versus=body)

Use **Two spans** after [Protect slopes](OPENINGS.md) as a working front.
At 22× and 55° the longest spikes on the right recede, with some
stair steps still visible. At the worst depth sample, column 739 and row
106 of the 1,364 × 2,046 measurement grid, the estimates differ by
15.19 mm. The prior surface lies 1.09 mm from the repeated estimate
and 16.28 mm from the first. Keep that conflict visible.

| Fit | Sharp | Spike mm | Inside | Clay | Kept | Wider | Held |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Protect slopes | 285 | 1.72 | 142 | 22 | 22 | 86 / 306 | 168 |
| Planes only | 289 | 1.30 | 21 | 4 | 43 | 165 / 445 | 172 |
| Tight outline | 68 | 0.76 | 257 | 2 | 32 | 128 / 287 | 172 |
| Local turns | 139 | 1.18 | 89 | 3 | 38 | 139 / 335 | 170 |
| Two spans | 136 | 0.93 | 112 | 3 | 36 | 139 / 322 | 169 |

* Sharp counts turns over 25° at 494 consecutive points on the open
  outline above eye level. Spike is the 90th percentile distance from
  the linear interpolation between points three edges away on each side.
  Use projected distances for the weights and measure in 3D.
* Inside counts turns exceeding both head predictions by more than 5°
  across 1,230 interior triangle pairs touching the rim. Clay repeats
  the test on interpolated directions. Kept counts 149 repeatable bends
  that survive within 2° of the wider crop. Wider reports matches at 5°
  on 862 triangles before and after the fixed tilt correction.
* Held rebuilds the entire surface and calibration on offsets 0 and 2,
  then compares to offsets 1 and 3 and the original direction at 1 mm and
  5°. Keep all 349 visible scalp samples in the reserved blocks, including
  the edges. Matches on the left rise from 107 to 111 and on the right
  fall from 61 to 58. These correlated observations of one photograph
  give no convincing gain in absolute depth accuracy.

Planes only keeps the most repeated bends and also leaves the most
sharp turns in the outline. Tight outline reduces the spikes but raises
interior ridges to 257. The [chosen fit](h3_scalp_fit.py) halves the
sharp turns, improves both wider comparisons over the previous surface
and keeps some room for local changes in the curve. The strongest
remaining spike is 2.55 mm, down from 3.30. It is an inferred edge.

## Geometry and evidence

Keep the measured directions unchanged. Blend the registered head and
whole-frame normals equally on triangle centres. Of the 862 rim triangles
the denser whole-frame field points away on 296 and nearly sideways on
82. The wider head check stays outside the scalp fit.

Only three rings incident to the open scalp may move, along their
original camera rays. Hold measured heights within 1 mm of either reading
or with an 8 mm or larger disagreement. The [contour term](../../pipeline/depth/integration/contour.py)
allows small changes of tangent. Large departures in inverse depth also
incur a [penalty](../../pipeline/depth/integration/rim.py) at one and
three edges. Protect the original native silhouette after float32 export.

1,721 vertices move, including 498 boundary points. The maximum shift is
2.68 mm. All 47,579,136 silhouette decisions, all four lid turns, the
forehead probes and hand fold checks survive. Across the 660 measured
scalp samples, joint matches to both depths and the normal rise from
50 to 51. The worst miss stays put. On the full front 80,887 visible
rays cannot meet both 1 mm depth tests even before fitting normals.

## Offline replay

Use the saved [arm opening control](OPENINGS.md) for the comparison.
The fresh build needs the private observations and the measured records,
without earlier meshes or a running viewer. The 18-stage replay took
208 seconds on the development Mac during the comparison, with no paid
calls. The GLB and the predictions stay local.

```sh
export THRUM_OFFLINE=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python proof/83-body/h3_scalp_review.py --check
.venv/bin/python proof/83-body/h3_scalp_reserve.py --check
.venv/bin/python proof/83-body/h3_scalp_audit.py --check
.venv/bin/python proof/83-body/h3_hollow.py --fresh --through scalp
.venv/bin/python proof/83-body/h3_hollow.py --check --through scalp
```

[Measured fits](scalp-fit.json) · [Reserved pair](scalp-reserve.json) · [Checks](scalp-checks.json) · [Viewer record](scalp-study.json)
