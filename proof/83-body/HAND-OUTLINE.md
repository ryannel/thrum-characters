# Which hand edges can move?

[Results for both hands](http://127.0.0.1:5204/sculpt/?walk=b7cb1eb6e270048e92e445d3d98711202db5e06e1ded4081b344ce1e2ad1d1ad&run=perimeter&qa=551536b64cca2ac431b6e9a487271720bf83affc6db7ef32ec715e4f2b362dba&region=hand0&x=-.441&y=-.088&z=38&mode=normal&band=0&panel=quality) · [Compare normals](http://127.0.0.1:5204/sculpt/?walk=b7cb1eb6e270048e92e445d3d98711202db5e06e1ded4081b344ce1e2ad1d1ad&run=perimeter&before=1&versus=web&region=hand0&x=-.441&y=-.088&z=38&mode=normal) · [Crop normals](http://127.0.0.1:5204/sculpt/?walk=b7cb1eb6e270048e92e445d3d98711202db5e06e1ded4081b344ce1e2ad1d1ad&run=perimeter&region=hand0&x=-.423828&y=-.09446&z=22&mode=normal&source=normal&crop=1) · [Clay on the other hand](http://127.0.0.1:5204/sculpt/?walk=b7cb1eb6e270048e92e445d3d98711202db5e06e1ded4081b344ce1e2ad1d1ad&run=perimeter&before=1&versus=web&region=hand1&x=.40696&y=-.089903&z=22&mode=clay&light=10) · [Full shot](http://127.0.0.1:5204/sculpt/?walk=b7cb1eb6e270048e92e445d3d98711202db5e06e1ded4081b344ce1e2ad1d1ad&run=perimeter&mode=clay)

Keep **Hand outline** for the working hollow. The outer contour still shows
some triangles at 38×. After the change every previously measured point
has identical coordinates. The selected surface is an inference from one
front photograph. It leaves the visible finger contacts open.

## What survives export

| Trial | Steps | Severe | Clay | Raw | Tilt | Held pair |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Along fingers | 791 | 70 | 99 | 120 | 80 | 92 |
| Outline only | 734 | 46 | 103 | 207 | 241 | 92 |
| Directions only | 721 | 26 | 46 | 209 | 240 | 92 |
| Restrict movement | 282 | 7 | 26 | 183 | 194 | 94 |
| Hand outline | 282 | 10 | 24 | 209 | 239 | 94 |

- Compare both incident planes across **6,161** edges. Steps and Severe
  count changes of direction more than 5° and 20° above both local
  predictions. Clay repeats the first check on the shaded directions.
  Lower is better. As the fit uses the tight crop, check separately on
  wider sensor centres.
- Raw and Tilt count matches within 5° on **2,168** wider rays reserved
  from calibration and incident on the original outer strip. All still hit.
  Before and after correcting tilt, higher is better. On Hand outline,
  **142** miss by over 25° after correction, down from 323. Only 11% pass
  within 5°. The usual interior test excludes these mixed edge pixels.
- For Held pair, rebuild from two offsets and compare against the other
  two. On **1,175** nearby rays from disjoint blocks 185 agree in depth
  within 1 mm and 94 also agree with the original direction within 5°.
  Higher is better. No new camera or photograph enters any score.

Moving only the exterior preserves the one-row ripple. Fitting each plane
separately still leaves 721 steps. Both trials that constrain **changes**
between adjacent planes retain more of the bend. The stronger height
constraint limits the largest shift to 1.27 mm and has three fewer severe
steps. The selected trial has marginally better shading and preserves
45 more wider directions after tilt correction. Those differences give no
independent measurement of the true edge.

## What can move

Start with [the four finger contacts](FINGER-EDGES.md). Identify the
axis crossings of the silhouette by construction. Exclude a margin
around every cut and the edge of each hand crop. Allow the depth of
2,483 outer crossings and 817 immediate neighbours without any measured
support to change along fixed camera rays. Match local plane directions
and signed changes across shared edges. Do not filter the source fields.

After float32 export, an edge can cross a sample centre even on the
same ray. Restore affected endpoints and test again. **Four** contour
points stay fixed this way in the chosen trial. The other 3,296 points
move at most 2.0323 mm. The [audit](h3_perimeter_audit.py) requires
identical faces, support labels, open banks at all cuts, measured
positions, local detail checks, knuckle readings and **47,579,136**
native foreground decisions. The largest change in projected depth at a
measured hit is 0.075 µm after rounding. Across 624,446 original rays the
joint count increases by three to 418,199. Of these, 395,516 also pass
the repeated depth test. The step is still open.

## Replay

[Exports](perimeter-fit.json) · [Edge audit](perimeter-checks.json) · [Reserved predictions](perimeter-reserve.json) · [Viewer](perimeter-study.json)

Reuse the same local materials as [the preceding study](FINGER-EDGES.md).
The first command rebuilds only the chosen stages. The three study scripts
also check the alternatives. No model or provider calls are required.

```sh
export THRUM_OFFLINE=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python proof/83-body/h3_hollow.py --fresh
.venv/bin/python proof/83-body/h3_hollow.py --check
.venv/bin/python proof/83-body/h3_perimeter_review.py --check
.venv/bin/python proof/83-body/h3_perimeter_reserve.py --check
.venv/bin/python proof/83-body/h3_perimeter_audit.py --check
```
