# Separating the visible jaw from the neck

[Conflicting neck measurements](http://127.0.0.1:5204/sculpt/?walk=ad74472a6f46f2942e76f057837b593f981a3952ea844a9d4a62ea284123ebce&run=banks&step=1&region=head&x=-0.03631036931818182&y=-0.3423887310606061&z=30&light=10&mx=0.4636896306818182&my=0.15761126893939395&source=depth&feed=body&split=44&panel=details) · [Reverse light](http://127.0.0.1:5204/sculpt/?walk=ad74472a6f46f2942e76f057837b593f981a3952ea844a9d4a62ea284123ebce&run=banks&step=1&region=head&x=-0.024769176136363646&y=-0.33528645833333337&z=40&light=-65&before=1&versus=joint) · [Tilt the hollow](http://127.0.0.1:5204/sculpt/?walk=ad74472a6f46f2942e76f057837b593f981a3952ea844a9d4a62ea284123ebce&run=banks&step=1&region=head&x=0.002397017045454586&y=-0.33126183712121215&z=20&light=45&pitch=-25&yaw=-30&before=1&versus=joint) · [Unchanged finger](http://127.0.0.1:5204/sculpt/?walk=ad74472a6f46f2942e76f057837b593f981a3952ea844a9d4a62ea284123ebce&run=banks&step=1&region=hand0&source=normal&mode=normal&crop=1&aligned=1&panel=section&cut=crop-x-fine&mx=.08962180&my=.39763849&x=-0.4103782&y=-0.10236150999999999&z=22&light=10) · [Unchanged eyelid](http://127.0.0.1:5204/sculpt/?walk=ad74472a6f46f2942e76f057837b593f981a3952ea844a9d4a62ea284123ebce&run=banks&step=1&region=head&source=normal&mode=normal&crop=1&aligned=1&panel=section&cut=crop-y-fold&x=-0.025035511363636354&y=-0.39701704545454547&z=23&light=35)

**Keep Separate slopes as an open proposal.** Under strong light the thin
jagged shadow below the chin disappears. The underside is still inferred,
and the body depth disagreement gets larger. Keep the prior export and
the constrained version beside it. This front does not pass.

## What moved

The [previous fit](JOINT.md) kept the most disputed planes fixed. At
the junction of chin and neck it left steep triangles where the two
head predictions both indicated a shallower surface. The [local fit](h3_banks_fit.py)
retains the original camera rays and never shares an observed slope
across the 572 triangles of the hidden strip. Only vertices less than
six body grid steps from the tracked curve can move. Between four and
six steps the direction transitions to that of the previous plane.

For each projected triangle the unnormalised plane vector is affine
in its three inverse depths. The [solver](../../pipeline/depth/integration/layers.py)
minimises its component perpendicular to the registered tight head
normal, weighted by projected area. This retains a useful gradient at
an accidental wall. A small quadratic term discourages unnecessary motion.
The bounded trial additionally clips the feasible intervals of measured
vertices to 19.9 mm either side of the original depth and solves again
for all free neighbours. The exported worst miss there is 19.9004 mm.
No wider normal, head range, light or edited image enters this adjustment.

All triangles, support labels and vertices beyond this band survive the
export. Of the 12,586 open boundary vertices, 49 additional ones move
along their rays. The 5,632 × 8,448 silhouette is unchanged, as are all
635,612 body grid hits including the 11,721 inferred heights. The smallest
front-to-back separation across the jaw increases from 10.26 to 18.81 mm.
That separation is a model choice. No under-chin camera has confirmed it.

## Direct observations and costs

| Test on reloaded meshes | Joint fit | Bounded jaw | Separate slopes |
| --- | ---: | ---: | ---: |
| Wider head normals within 5° of the triangle, of 1,085 | 723 | 1,072 | 1,072 |
| Unexpected jumps along 3,384 visible pairs, actual planes | 133 | 47 | 18 |
| Same pairs, interpolated clay shading | 82 | 23 | 0 |
| Jaw area body normals over 25°, of 1,169 hits | 7 | 12 | 0 |
| Jaw area original depth misses over 20 mm | 0 | 0 | **11** |
| Worst original depth miss anywhere, mm | 16.28 | 19.90 | **32.92** |
| Both depths within 1 mm and normal within 5°, of 624,446 | 415,749 | 415,746 | 415,752 |
| Separate rebuild on two offsets, remaining pair and normal match | 211,111 | 211,111 | 211,111 |

A jump is a step along one of eight traces that turns more than 5°
beyond the larger turn in either crop. The test samples the surfaces
on both sides, never the inferred join. Zero in the shaded column can
still hide 18 jumps on the real planes. Over the whole front, 560
visible body directions remain more than 25° away. The 555 original valid
depths among the 2,379 missing foreground samples, and the 80,887
conflicting depth pairs, remain in the measurements.

At photo (2611, 1331), **Inspect → View** compares nearby body cell
(632, 322) in the same camera. Its first depth is +15.482 mm and the four-pass
mean +1.418 mm. Joint fit gives −0.473 mm. The bounded version is −4.418 mm
and has a visible dent. Separate slopes gives −17.440 mm. The head prediction
reads 0.329111 in model units and −16.299 mm after registration. Positive
heights here run toward the camera. The point on the exact photo ray and
the nearby body-grid point need not coincide.

The [head check](h3_banks_local.py) fits a scale, offset and two tilt terms
to valid readings nine to 45 body grid steps away from the jaw. It uses
the same exposure. On the 11 newly disputed rays the median absolute
head gap falls from 10.94 to 3.36 mm. Changing the calibration to alternate
blocks or the larger usable area gives 3.45 and 2.96 mm. Even the local
check has a 22.57 mm worst gap over the full jaw band. Another angle
will have to test the actual projection. The [reserved depth pair](banks-reserve.json)
shares camera content and model biases and gives no net gain.

## Replay offline

Use the approved local data banks from [the handoff](HANDOFF.md) and
[Joint fit](JOINT.md). The first command rebuilds the selected path with
an empty solver cache. It took 317 seconds on the development Mac.
The last commands verify the richer comparisons and the browser paths
separately. No new generation, provider charge or second fitted camera.

```sh
export THRUM_OFFLINE=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python proof/83-body/h3_hollow.py --fresh --through banks
.venv/bin/python proof/83-body/h3_hollow.py --check --through banks
.venv/bin/python proof/83-body/h3_banks_review.py --check
.venv/bin/python proof/83-body/h3_banks_local.py --check
.venv/bin/python proof/83-body/h3_banks_reserve.py --check
.venv/bin/python proof/83-body/h3_banks_audit.py --check
.venv/bin/python proof/83-body/h3_banks_inspector.py --check
.venv/bin/python proof/83-body/h3_joint_browser.py --banks --browser "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
```

The [front](banks-study.json) uses
`639a53610cad4966fab3fc60ac1596cc45c88cdd9a6e4f65cca769ee7518af02.glb`.
It has 1,477,406 vertices, 2,942,224 triangles, a single open component
and zero non-manifold edges. Inspect [the whole-frame audit](banks-checks.json),
[the head registration](banks-local.json) and [the measured profiles](banks-sections.json).
The checks retain prior scores and error maps only when their original
build, samples, camera, mesh and audit agree. A missing prior bank stops replay.
