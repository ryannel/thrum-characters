# How much of a fold makes it into the first hollow?

[Front](http://127.0.0.1:5204/sculpt/?walk=cf9fda6af09b8fbd6cf304c7e2096710b2a59fccb97dc5528d17eb06784af662&run=safespan&mode=clay) · [Face](http://127.0.0.1:5204/sculpt/?walk=cf9fda6af09b8fbd6cf304c7e2096710b2a59fccb97dc5528d17eb06784af662&run=safespan&region=head&x=0.001776&y=-0.394886&z=6.5&mode=clay&light=10&before=1&versus=body) · [Clay on the fingers](http://127.0.0.1:5204/sculpt/?walk=cf9fda6af09b8fbd6cf304c7e2096710b2a59fccb97dc5528d17eb06784af662&run=safespan&region=hand0&x=-0.41037820&y=-0.10236151&z=22&mode=clay&light=60&before=1&versus=guardedshift) · [Finger section](http://127.0.0.1:5204/sculpt/?walk=cf9fda6af09b8fbd6cf304c7e2096710b2a59fccb97dc5528d17eb06784af662&run=safespan&region=hand0&x=-0.41037820&y=-0.10236151&z=22&mx=0.08962180&my=0.39763849&mode=normal&source=normal&crop=1&aligned=1&panel=section&cut=crop-x-fine) · [Toes](http://127.0.0.1:5204/sculpt/?walk=cf9fda6af09b8fbd6cf304c7e2096710b2a59fccb97dc5528d17eb06784af662&run=safespan&region=foot0&x=0.191&y=0.43&z=8.5&mode=clay&light=-40) · [Largest depth miss](http://127.0.0.1:5204/sculpt/?walk=cf9fda6af09b8fbd6cf304c7e2096710b2a59fccb97dc5528d17eb06784af662&run=safespan&qa=f0f0d1473f48b63f1436482dbc4afdc8960a6a5118da7ad342b2ebce8e00076f&region=head&x=.0423&y=-.448&z=22&mode=errors&err=pair&band=0&source=depth&panel=section&cut=frame-x) · [All trials](http://127.0.0.1:5204/sculpt/?walk=cf9fda6af09b8fbd6cf304c7e2096710b2a59fccb97dc5528d17eb06784af662&run=safespan&qa=f0f0d1473f48b63f1436482dbc4afdc8960a6a5118da7ad342b2ebce8e00076f&region=head&x=0.001776&y=-0.394886&z=6.5&mode=clay&panel=quality&band=0)

Keep **Guarded folds** as a working front for Revised Orla. Stay on
this view. Fine relief improved on the hands and feet. The visible
silhouette, face and flagged support did not change. The shortest
features on the fingers remain much flatter than the two predictions.
The contact between fingers, the underside of the jaw and the floor
boundary still need attention.

Open **Quality → Finger section**. At the mark near the knuckle, the
prior and current mesh rise about 0.012 and 0.063 mm over 1.31 mm.
The two normal estimates imply 0.213 and 0.233 mm. The graph reads the
exported surfaces. Use **Mark → Section → Local relief** to repeat this
at another point, switch axes and vary the span. On the face both meshes
are identical. **Height** on the body grid retains both absolute depth
readings. A shared link keeps the selected camera, mark, axis and span.

## A constrained fit on the actual triangles

Start from [Body and crops](SHIFT.md). Preserve its broad range fit and
the local fields predicted on crops of the same photograph. Use each
tight normal field to integrate from the centre of a short horizontal or
vertical line in both directions. Compare the centre to the line through
the two endpoints. A constant offset or linear tilt drops out. A real
bend can survive even if the absolute depths disagree.

The [solver](../../pipeline/depth/integration/relief.py) uses the fitted
camera. For depth toward the observer `z`, inverse distance `k` and
scale `s`, log height is `-log(1-kz)/k` and scaled inverse depth is
`w = sz/(1-kz)`. If `L` and `R` are the integrated log-height changes,
set `d = -(expm1(kL)+expm1(kR))/(2k)`. The chord contributes one linear
row in the barycentric values of `w` on the three visible triangles.

```text
(1 - k d) w_centre - (w_left + w_right) / 2 = s d
```

Use the continuous limit at zero perspective. Weight spans of 4, 8 and
12 grid steps by 1, 0.25 and 0.1. Reject missing or grazing observations,
abrupt changes, open banks and excursions outside 0.07–0.65 mm. Reduce
pressure sharply above a 0.25 mm discrepancy. Account for fixed endpoints
when solving for the movable vertices. Keep the original depth and normal
constraints alongside the additional rows. No map is blurred.

An exported vertex can round onto a different incident triangle. If any
plane around an original sample disagrees with its normal by over 10°,
freeze all vertices on every incident triangle. Leave the entire head
and open boundaries alone. The export moves 513,093 vertices along their
rays, at most 0.390 mm axially. It retains all 1,477,406 vertices,
2,942,224 triangles, 12,586 boundary vertices and all 47,579,136 native
silhouette decisions. Overlap with the colour outline remains 99.63%.

## Comparison after export

The first three columns require a visible plane within 5° of the full
frame normal and the specified depth or depths within 1 mm. They use all
624,446 original rays. The four-offset mean includes the first reading.
The reserved column repeats the entire fit with offsets 0 and 2, then
counts matches to offsets 1 and 3 and the original normal on 259,095
interior rays. Severe counts visible planes over 25°, excluding 555
missing hits in every trial.

| Trial | First | Mean | Both depths | Reserved | Severe |
| --- | ---: | ---: | ---: | ---: | ---: |
| Body and crops | 417,808 | 540,035 | 397,664 | 206,832 | 567 |
| Short span | 417,966 | 540,271 | 397,801 | 206,832 | 624 |
| Include face | 418,513 | 540,975 | 398,333 | 206,951 | 686 |
| Three spans | 418,272 | 540,541 | 398,027 | 206,855 | 626 |
| Guarded face | 418,556 | 541,018 | 398,374 | 206,946 | 567 |
| **Guarded folds** | **418,285** | **540,553** | **398,039** | **206,844** | **567** |

* **Three spans** fixed 19 severe errors and introduced 78. **Guarded
  folds** kept exactly the same severe rays. Matches within 5° rose
  from 585,305 to 586,083. Matches within 10° fell from 615,772 to
  615,616. The gain on reserved depths is small. One hand and one
  foot each lost three joint matches there.
* **Guarded face** scored higher on the full-frame checks. On a
  second sampling grid the rotated wider face matches rose from 33,210
  to 33,358 and raw matches fell from 2,901 to 2,816. Dents at dark
  spots rose from 17 to 23 of 26. The median signed height at those
  spots changed from −0.055 to −4.960 µm. Neither the colour nor the
  direction estimate establishes a real indentation. Both face trials
  also increased the minimum clearance inside the jaw bridge by less
  than 0.001 mm. The selected fit leaves the jaw untouched.
* **Guarded folds** still misses depth alone at 117,591 rays, angle
  alone at 11,458 and both at 15,916 where the intervals overlap.
  In addition, [80,887 pairs are incompatible](LIMITS.md) and 555
  rays miss the surface. The two depths at the worst scalp miss differ
  by 15.187 mm. The mesh misses the first by 16.277 mm.

## What repeats at small scales?

Count a fold only when the tight and wider fields imply excursions of
at least 0.10 mm with the same sign and within a factor of two. Count
a match if the reloaded mesh agrees in sign and within a factor of two
of the wider estimate. Test whole spans inside alternating 96-pixel
blocks excluded from the wider field's rotation fit. The solver sees
the tight field. The wider prediction uses the same photo and model.
Nearby spans overlap. Sides refer to the photograph.

| Area | Span | Repeated | Prior | Guarded folds |
| --- | ---: | ---: | ---: | ---: |
| Face | 1.75 mm | 5,562 | 4,133 | 4,133 |
| Left hand | 1.31 mm | 738 | 94 | 138 |
| Left hand | 2.62 mm | 5,585 | 3,268 | 3,576 |
| Right hand | 1.31 mm | 211 | 106 | 109 |
| Right hand | 2.62 mm | 2,558 | 2,170 | 2,210 |
| Left foot | 1.75 mm | 1,017 | 329 | 409 |
| Left foot | 3.49 mm | 16,045 | 14,067 | 14,291 |
| Right foot | 1.75 mm | 411 | 231 | 254 |
| Right foot | 3.49 mm | 12,670 | 12,003 | 12,180 |

The [section measurements](profile-sections.json) include longer spans,
height ratios and nearly flat controls. On the left foot, eight-step
excursions above 0.10 mm on quiet spans rose from 3 to 12 of 57,166.
On the separate wider grid the count of small direction changes within
2° fell from 65 to 52 of 733 there and from 194 to 189 of 826 on the
right hand. It rose from 160 to 181 of 713 on the left hand and from
94 to 118 of 203 on the right foot. Different tests expose different
failures.

A [known surface](h3_relief_controls.py) gives a stronger check. At an
inverse camera distance of 0.34 per metre, the fit recovers 73.24% of
the amplitude of a 0.22 mm sinusoid. RMS error drops from 155.29 to
41.79 µm. If the true surface were flat and the same normals came from
pigment, the same fit would invent up to 170.20 µm. These measurements
cannot validate pores.

## How much position information is in four depth readings?

The [offset check](h3_profile_offsets.py) uses only existing predictions.
Compare the three ways to split the four padding offsets into disjoint
pairs. Use the usual scale and origin for each pair. The table counts
depth matches within 1 mm before any diagnostic correction, after
subtracting one screen plane fitted outside **all** detail windows and
after removing one constant per window. Both corrections use the other
checkerboard blocks. Neither correction enters a mesh or the scores above.

| Pair split | Window | Raw | One plane | Local constant | Total |
| --- | --- | ---: | ---: | ---: | ---: |
| 02 / 13 | Left hand | 3,745 | 7,977 | 8,750 | 9,302 |
| 02 / 13 | Right hand | 449 | 1,550 | 1,737 | 1,765 |
| 02 / 13 | Left foot | 10,412 | 3,152 | 11,771 | 15,216 |
| 01 / 23 | Left hand | 1,883 | 2,740 | 2,668 | 9,302 |
| 03 / 12 | Left hand | 2,735 | 2,602 | 2,625 | 9,302 |

On the 02 / 13 split the left hand differs by −1.209 mm and the right
by +1.187 mm on calibration blocks. The actual held-out reconstruction
misses by a median −1.684 mm on the left. The median error in a
16-step change of height between those predictions is only 0.167 mm.
It grows to 0.770 and 0.779 mm on the other splits. The phase matters.
A global tilt helps the hands on the first split and hurts a foot.
A local constant also fails to transfer across splits. Preserve the raw
position check and use local bends for shape. One exposure leaves the
absolute position uncertain.

## Replay offline

The empty-cache build took 238 seconds on the development Mac. It used
the saved covered front, no other views, no new model calls and no paid
compute. Each stage reopens its GLB. The last hash starts with
`49db8a23fb`. Use `--through guardedshift` to stop one step earlier.

```sh
export THRUM_OFFLINE=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python proof/83-body/h3_hollow.py --plan
.venv/bin/python proof/83-body/h3_hollow.py --fresh
.venv/bin/python proof/83-body/h3_hollow.py --check
```

To audit all five alternatives with the private study cache, run these
independently of the selected build.

```sh
.venv/bin/python proof/83-body/h3_relief_review.py --check
.venv/bin/python proof/83-body/h3_relief_reserve.py --check
.venv/bin/python proof/83-body/h3_relief_audit.py --check
.venv/bin/python proof/83-body/h3_profile_offsets.py --check
```

[Export scores](profile-fit.json) · [Reserved pair](profile-reserve.json) · [Audit](profile-checks.json) · [Offsets](profile-offsets.json) · [Viewer](profile-study.json)
