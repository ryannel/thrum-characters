# Which folds follow only the colour edge?

[Before and after](http://127.0.0.1:5204/sculpt/?walk=18a37cf33beab2e571ba47bd7824e3ac3c1514c8f5da885dfc82906fa652ce16&run=arcs&before=1&versus=perimeter&region=torso&x=0&y=-.2021017&z=4.5&mode=clay&light=15) · [Side light](http://127.0.0.1:5204/sculpt/?walk=18a37cf33beab2e571ba47bd7824e3ac3c1514c8f5da885dfc82906fa652ce16&run=arcs&before=1&versus=perimeter&region=torso&x=0&y=-.2021017&z=4.5&mode=clay&light=70) · [Measurements](http://127.0.0.1:5204/sculpt/?walk=18a37cf33beab2e571ba47bd7824e3ac3c1514c8f5da885dfc82906fa652ce16&run=arcs&qa=583bfb8d82d39af15299fbdcbaa1ddb3edff3e96b5597c5d82ad2c6a4cb9a8d3&mode=clay&region=torso&x=0&y=-.2021017&z=4.5&panel=quality&band=0) · [Source directions](http://127.0.0.1:5204/sculpt/?walk=18a37cf33beab2e571ba47bd7824e3ac3c1514c8f5da885dfc82906fa652ce16&run=arcs&region=torso&x=0&y=-.2021017&z=4.5&mode=normal&source=normal) · [Original joint errors](http://127.0.0.1:5204/sculpt/?walk=18a37cf33beab2e571ba47bd7824e3ac3c1514c8f5da885dfc82906fa652ce16&run=arcs&qa=583bfb8d82d39af15299fbdcbaa1ddb3edff3e96b5597c5d82ad2c6a4cb9a8d3&mode=errors&err=both&band=0&before=1&versus=perimeter&region=torso&x=0&y=-.2021017&z=4.5) · [Full front](http://127.0.0.1:5204/sculpt/?walk=18a37cf33beab2e571ba47bd7824e3ac3c1514c8f5da885dfc82906fa652ce16&run=arcs&mode=clay)

Keep **Across arcs** as a working inference. It weakens both upper rims in
clay, follows the slopes of the reserved depths and disturbs the direction
along each rim less than replacing both components. The original normals
and the torso crop still show rings. Leave the observed version available
as **Hand outline**. A faint circular impression remains under side light.
Neither version tells us the shape under a cover.

## Compare the actual surface

| Trial | Sharp transitions | In clay | Depth | Both | Slope over 8 | Slope over 16 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Hand outline | 681 | 677 | 1,806 | 1,786 | 1,019 | 631 |
| Keep normals | 329 | 232 | 1,792 | 1,442 | 1,070 | 670 |
| Short reach | 7 | 0 | 1,803 | 1,316 | 1,171 | 697 |
| Both slopes | 6 | 0 | 1,837 | 1,232 | 1,380 | 827 |
| Across arcs | 8 | 0 | 1,834 | 1,235 | 1,380 | 827 |

**Sharp transitions** use 2,092 colour crossings on the native photograph.
The [probe](h3_arc_probe.py) traces three consecutive chords of 12 photo
pixels across the edge. Flag a row when the sharpest turn exceeds both
nearby strips by more than 5°. Count the first-hit triangle directions
and the perspective-correct interpolation of their shading normals
separately. Lower is better. Neighbouring samples on the same
two edges are correlated.

- Screen left, 424 → 0 on 981 crossings. Right, 257 → 8 on 1,111.
  The original whole-body normal scores 735 across both and the torso
  crop 684. Changes above 10° fall from 281 to zero on the geometry.
- This measures local sharpness. A broader impression can remain when
  the sharp edge disappears. The median of the stronger flank on the left
  grows from 3.68° to 4.37°. On the right it stays at 3.08°.
- **Short reach** limits motion to 0.472 mm and keeps 6,675 of 8,368
  central locations within 5° of the torso crop. **Across arcs** keeps
  6,231, down from 6,949. **Both slopes** keeps 6,230. The latter changes
  the direction along the rim by 1.21° and 0.68° at the 90th percentile
  on the two sides. Across arcs limits this to 1.05° and 0.51°.

**Depth** and **Both** use the [reserved rebuild](h3_arc_reserve.py).
Fit only the two even offsets, including camera calibration and selection.
On 2,040 points in unused alignment blocks, compare the two remaining
offsets at 1 mm. Both adds the original normal at 5°. The last columns
check the actual triangle directions within 5° of the withheld depth slopes
on complete chords inside these blocks, 1,380 and 827 tests respectively.
Higher is better in these four columns. The samples share the camera,
predictor and source. They measure repeatability. Anatomical accuracy is unknown.

The median absolute height error on these rays drops from 0.517 mm to
0.409 mm. All withheld slope checks pass at 5° but their median errors
rise from 2.63° to 2.88° and 2.27° to 3.31°. The improvement is at the
high end. The corresponding 99th percentiles drop from 12.43° and
12.80° to 4.38° and 4.48°. The large loss on Both is the cost of
departing from a direction that follows the colour edge.

## What changes in the fit

The [earlier experiment](CHORDS.md) required a majority around an entire
cover. It missed a strong local edge on the right. [Measure separately
along the perimeter](../../pipeline/depth/integration/arcs.py). Trace rays
from the colour centre over a 25-sample profile. Compare the largest
four-sample change of radial tilt near the edge to nearby changes and
to all three depth estimates. The latter are log-depth slopes at ±4
samples on the original and repeated heights and ±2 on the repeat.
They are correlated. Never use incomplete chords.

Require over 5° of excess at 24 or more positions in a component, and
at least eight votes and half the neighbouring crossings within 12
samples. The full fit flags 104 of 181 supported profiles on the left
and 52 of 207 on the right, with 105 and 54 selected after the local
vote. On the even offsets alone the counts are 105 and 52, with 106
and 54 selected. Selection is local. The lower cover meets a leg crease
and stays unchanged.

[Fit the planes](h3_arc_fit.py) only within 12 samples of a selected
crossing. Taper the confidence in the change towards the edge of that
strip. Keep the original direction along the arc as a target. Use the
repeated depth slope for the component across it. The two components
need not integrate exactly. Solve for positions on the original camera
rays with a 20 mm screen length, or 5 mm for Short reach. Keep normals
adds a soft penalty beyond 4.5° of the supplied direction. No depth,
normal, colour or support array is edited.

Only 4,925 vertices move. The median motion is 0.108 mm and the maximum
0.8024 mm. The [export audit](h3_arc_audit.py) requires identical
topology, support, open boundaries, all other coordinates, every native
silhouette decision and the same fine-feature results in all five tight
windows. Across the 624,446 original rays, depth matches rise from
432,996 to 433,263 and normal matches fall from 586,295 to 585,128.
Joint passes fall from 418,199 to **417,300**, with **394,652** also
within 1 mm of the repeated depth. Count the 555 missing measurements as
failures. The front cannot lock.

## Controls and limits

[Repeat the added-mark tests](h3_arc_controls.py) on the nine saved
pairs from [the earlier probes](REVISED-FRONT.md#test-a-fix-on-a-known-false-surface).
Use the original sample grids and one depth chord at ±4. A local parallel
camera approximates pitch from the unmarked XYZ field since three of the
other versions retain only Z. Applying depth across every sharp colour
edge can fail badly when depth itself follows the mark.

The arc rule changes **zero** directions on all nine clean controls and
zero on the nine marked versions. It avoids doing harm there but misses
the real, weaker responses to added colour. On a noiseless analytic
field with fine grooves and a planted 16° radial normal error it detects
the arc, and the proposed direction matches the original to rounding
on 1,688 affected points. It leaves the same bend alone if depth also
supports it. This checks the algebra of the requested directions before
integration. It cannot certify the shape of the real Orla exposure.

## Offline replay

[Fields and surfaces](arc-fit.json) · [Native checks](arc-checks.json) · [Reserved pair](arc-reserve.json) · [Controls](arc-controls.json) · [Viewer](arc-study.json)

Reuse [the previous inputs](HAND-OUTLINE.md) and the nine archived colour
controls for the separate control test. The first command rebuilds the
chosen hollow directly. The later study scripts check all four alternatives.
On the development Mac a fresh 15-stage rebuild took 199.6 seconds
and reproduced each saved GLB byte for byte. No new model calls, rentals
or cameras.

```sh
export THRUM_OFFLINE=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python proof/83-body/h3_hollow.py --fresh
.venv/bin/python proof/83-body/h3_hollow.py --check
.venv/bin/python proof/83-body/h3_arc_controls.py --check
.venv/bin/python proof/83-body/h3_arc_review.py --check
.venv/bin/python proof/83-body/h3_arc_reserve.py --check
.venv/bin/python proof/83-body/h3_arc_audit.py --check
```
