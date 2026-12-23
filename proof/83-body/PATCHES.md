# Change broad depth without flattening the lids

[Photograph and clay](http://127.0.0.1:5204/sculpt/?walk=18e32cc3695823590b2bdfda88507ec7a05a0fcde2f9565f9ac0d99534253307&run=headrange&mode=clay&light=10&region=head&x=0.001776&y=-0.394886&z=6.5) · [Eyelid normals](http://127.0.0.1:5204/sculpt/?walk=18e32cc3695823590b2bdfda88507ec7a05a0fcde2f9565f9ac0d99534253307&run=headrange&mode=normal&source=normal&crop=1&region=head&x=-0.0250355&y=-0.397017&z=23) · [Measurements](http://127.0.0.1:5204/sculpt/?walk=18e32cc3695823590b2bdfda88507ec7a05a0fcde2f9565f9ac0d99534253307&run=headrange&qa=ce18d43be3facc094ad17dc61dd8ec43ef7124b14d32213363e26e81abf96202&mode=clay&panel=quality&band=0&region=head&x=0.001776&y=-0.394886&z=6.5) · [Original errors](http://127.0.0.1:5204/sculpt/?walk=18e32cc3695823590b2bdfda88507ec7a05a0fcde2f9565f9ac0d99534253307&run=headrange&qa=ce18d43be3facc094ad17dc61dd8ec43ef7124b14d32213363e26e81abf96202&mode=errors&err=both&band=0&before=1&versus=arcs&region=head&x=0.001776&y=-0.394886&z=6.5) · [Foot regression](http://127.0.0.1:5204/sculpt/?walk=18e32cc3695823590b2bdfda88507ec7a05a0fcde2f9565f9ac0d99534253307&run=windows&qa=8a4b28f6f7e8d5530a019226ec3b7b710877a1329636035ef5c0a4ff32def6e9&mode=errors&err=pair&band=0&before=1&versus=arcs&region=foot1&z=9&x=-0.177&y=0.436) · [From the whole-body pass](http://127.0.0.1:5204/sculpt/?walk=18e32cc3695823590b2bdfda88507ec7a05a0fcde2f9565f9ac0d99534253307&run=headrange&mode=clay&before=1&versus=body&light=10&region=head&x=0.001776&y=-0.394886&z=6.5) · [Full front](http://127.0.0.1:5204/sculpt/?walk=18e32cc3695823590b2bdfda88507ec7a05a0fcde2f9565f9ac0d99534253307&run=headrange&mode=clay)

Use **Head only** after [Across arcs](ARCS.md) for the provisional front.
The change is small. Its largest axial shift is 0.218 mm and its largest
triangle tilt is 1.30°. The sharper features visible in the comparison
with **Body only** came from earlier stages. The useful result here is
that we can correct range while retaining those features.

## Compare the reloaded surfaces

| Fit | All three | Every plane | Reserved depth | Reserved joint | Wider raw | Wider aligned |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Across arcs | 29,190 | 27,940 | 25,629 | 22,652 | 9,838 | 104,438 |
| No tilt limit | 30,843 | 29,013 | 28,534 | 23,595 | 10,043 | 101,182 |
| Body normals | 30,585 | 29,344 | 26,125 | 23,423 | 10,079 | 102,956 |
| Head only | 30,078 | 28,980 | 26,014 | 23,003 | 9,507 | 106,747 |

* **All three** tests 73,667 movable head samples at 1 mm to each of
  the original and four-offset depths and 5° to the original normal.
  One observation contributes to both depths. **Every plane** checks
  the same conditions on every triangle sharing the vertex.
* **Reserved** rebuilds the earlier stages and calibration from offsets
  0 and 2, then tests against 1 and 3 at 32,100 head samples outside
  calibration. Joint adds the original direction. The selected fit
  improves the 95th absolute error from 1.628 to 1.554 mm. Median and
  maximum worsen slightly, 0.603 to 0.604 and 11.03 to 11.07 mm.
  We tried 6, 7 and 8 sample slope penalties and original-depth shares
  between 50 and 60 percent during development. This split informed
  selection. It cannot provide a blind accuracy estimate.
* **Wider** counts matches within 5° on 148,309 samples from a separate
  crop of the same photograph kept out of the fit. Report before and
  after the same 9.67° alignment. All these estimates share model and
  image biases. There is no measured human surface here.

Letting depth dominate produces the most reserved joint hits but
loses 1,460 original direction hits on that split. The whole-frame
guard alone does better on several counts. We accepted its disadvantage
of 420 reserved joint hits when adding local directions because aligned
agreement with the wider image improved by 3,791. Raw agreement fell
by 572. Preserve **Body normals** for comparison if alignment changes.

With both guards the four eyelid turns move from 24.57°, 20.07°, 37.89°,
23.20° to 24.62°, 20.07°, 38.04°, 23.19°. Of 10,090 repeated small
bends, 2,560 match the wider turn within 2°, up just one. The periodic
signal in height changes from 1.222 to 1.227 µm. Seventeen of 26 dark
forehead spots still appear as depressions. Neither repeated texture
nor relief at a freckle establishes pores.

**Five regions** also moves both hands and feet. One foot gains 388
all-three hits while the screen-left foot loses 571. Reserved foot joint
hits combined rise by 427. The hands drop one reserved joint hit. Keep
the narrower recommendation until the foot regression is understood.

## What moved

The [solver](../../pipeline/depth/integration/patches.py) fits a change
to the existing log height along each fixed camera ray. Adding a constant
scales a perspective surface about the camera or translates a parallel
one. Both preserve its plane directions. A cubic lattice every 16 samples
uses 504 active coefficients. Apply it directly to the detailed surface.
[Stop](h3_patch_fit.py) 13 samples from the inferred jaw join, taper
over distances 3 to 21 inside the support and leave every open edge fixed.

Use a soft L1 loss outside 0.55 sample pitches for the two depths, weighted
55 to 45. A seven-pitch penalty resists changes of slope. The measured
slope contributes a weak robust target. Linearise the tilt at each incident
plane against both directions. The soft limit is 4.5°, asking for at most
0.4° of recovery on existing outliers. Increase resistance to slope change
by up to 65 times where the incident planes and both observations agree
closely. The input fields remain untouched.

On a [known perspective surface](h3_patch_controls.py), median error
falls from 0.270 to 0.166 mm. A 298.53 µm ridge moves from 320.11 to
306.60 µm. Without extra resistance median error reaches 0.098 mm.
The cost of that freedom is clearest on the second control, where both
depths share a false 4 mm bump and the normals are correct. Tilt limits
alone introduce a 1.621 mm peak. With resistance the peak is 0.081 mm
and the 298.53 µm ridge measures 299.78 µm.

## Keep the front open

Across 624,446 original rays, depth and normal hits rise from 417,300
to 417,375. Requiring both depths as well gives 395,541, up 889.
The 555 missing disputed samples remain in the denominator. The worst
depth difference is still 16.38 mm by the arm opening. All 47,579,136
projected silhouette decisions match the preceding stage. This only
checks preservation of its outline.

[Measurements](patch-fit.json) · [Native checks and controls](patch-checks.json) · [Reserved pair](patch-reserve.json) · [Viewer](patch-study.json)

Reuse the same local inputs as [Across arcs](ARCS.md). The 16-stage
rebuild took 201.7 s and reproduced each saved GLB byte for byte.
The later commands check the study variants. No external calls.

```sh
export THRUM_OFFLINE=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python proof/83-body/h3_hollow.py --fresh
.venv/bin/python proof/83-body/h3_hollow.py --check
.venv/bin/python proof/83-body/h3_patch_review.py --check
.venv/bin/python proof/83-body/h3_patch_reserve.py --check
.venv/bin/python proof/83-body/h3_patch_audit.py --check
```
