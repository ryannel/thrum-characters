# How far can each observation go on its own?

23 December 2026 · Orla · one covered front · no new predictions

[Hand](http://127.0.0.1:5204/sculpt/?walk=c6b2d540e21e72aca2801ecd031a9ec0f4441ebead73f61a7e8a7b4841873886&step=1&region=hand1&x=0.4083189212177375&y=-0.07431151004918521&z=10.314642653613744&light=65&before=1&run=tightonly&versus=rangeonly) · [Face](http://127.0.0.1:5204/sculpt/?walk=c6b2d540e21e72aca2801ecd031a9ec0f4441ebead73f61a7e8a7b4841873886&run=tightonly&step=1&region=head&x=0&y=-.398&z=8&light=65&before=1&versus=rangeonly) · [Single vs repeated depth](http://127.0.0.1:5204/sculpt/?walk=c6b2d540e21e72aca2801ecd031a9ec0f4441ebead73f61a7e8a7b4841873886&step=1&region=hand1&x=0.4083189212177375&y=-0.07431151004918521&z=10.314642653613744&light=65&before=1&run=rangeonly&versus=onereading) · [Whole body vs close-up normals](http://127.0.0.1:5204/sculpt/?walk=c6b2d540e21e72aca2801ecd031a9ec0f4441ebead73f61a7e8a7b4841873886&step=1&region=hand1&x=0.4083189212177375&y=-0.07431151004918521&z=10.314642653613744&light=65&before=1&run=tightonly&versus=directiononly&mode=normal) · [Hand measurements](http://127.0.0.1:5204/sculpt/?walk=c6b2d540e21e72aca2801ecd031a9ec0f4441ebead73f61a7e8a7b4841873886&step=1&region=hand1&x=0.4083189212177375&y=-0.07431151004918521&z=10.314642653613744&light=65&before=1&run=tightonly&versus=rangeonly&panel=quality)

Both panes show geometry under the same light. Select the left surface
under the image and the right surface below both images. **Quality** shows
the current region’s median and 95th percentile, then scores every valid
body ray. **References** goes to the same part of the original exposure.
The browser's Back command restores the two surfaces.

## Two separate height fits

Use the identical camera, silhouette samples, triangles and cut locations
from [Finger contacts](SEAMS.md). This conditions the comparison on the
existing projected layout. Neither branch starts from the old heights.
Neither branch estimates its own camera. The two fits are independent
given this common layout. They share the original photograph.

- [Depth](h3_tracks_fit.py) interpolates either the first prediction
  or the mean of four integer offsets. They share one pass. Nearest
  measured support supplies missing boundary values. All 11,721 working
  rays without a direct measurement remain labelled.
- [Directions](../../pipeline/depth/integration/independent.py) integrates
  triangle slopes in log axial distance under the perspective camera.
  Each triangle contributes by projected area and squared incidence.
  Cap the slope denominator at 0.1. Beyond tangency a weak zero-slope
  term supplies completion. It gives no evidence about the far surface.
  One connected sheet leaves one arbitrary constant. Centre it once
  at the median measured ray. With close-ups, rotate the five registered
  normal predictions into the same frame and taper through 32 crop
  samples at the window boundaries. There is no depth target.
- **Finger contacts** is the existing combined control, kept unchanged.

All four controls restore the exact integer centres before export. Two
contour points that project onto the same spot would otherwise collapse
in a depth fit. Separate each side of the slit by 0.001 working pixels
inwards. Protect 102 other tiny projected triangles against rounding by
moving only extra subpixel vertices. The largest adjustment on either
axis is 0.00487 working pixels. Reopen each GLB, check the unchanged
foreground, winding, connectivity, transverse intersections, every
visible height within 2 micrometres, and both first-hit fingerprints.

## What the actual triangles say

[Errors on covered measured rays](tracks-error.json) use the body direction
and first depth as common references. [Tolerance scores](tracks-fit.json)
include the 555 missing measurements as misses. The 1.71 m scale is assumed.

| Fit | Depth median / 95th, mm | Normal median / 95th | Both within 1 mm and 5° | Both depths and normal |
| --- | ---: | ---: | ---: | ---: |
| Single depth | 0 / 0.00001 | 24.02° / 63.84° | 3.93% | 2.48% |
| Repeated depth | 0.79 / 2.87 | 2.83° / 10.84° | 48.65% | 48.65% |
| Body normals | 5.23 / 33.03 | 0.61° / 3.38° | 10.22% | 5.79% |
| Close-up normals | 5.09 / 28.88 | 0.86° / 6.87° | 9.91% | 6.28% |
| Finger contacts | 0.64 / 2.82 | 2.67° / 5.03° | 68.79% | 66.58% |

Subtracting the optimal single depth translation leaves 32.80 mm at
the 95th percentile for the body-normal fit. That is drift within the
surface. More precise camera origins alone cannot remove it.

The close-up normal fit preserves the original order at all 562 pairs
along the finger cuts, with a median spacing of 10.82 mm. Both depth
fits give under 0.01 mm at every pair. One projected depth shared by two
sides of a contact leaves their spacing undetermined. The normal fit can
integrate from the web along the two separate banks. Its spacing remains
a hypothesis. The close-ups recover visible lid and nail shapes. A mark
along the lip and faint bumps across the face still need separate checks.

Keep the observations separate while testing map quality. A full delayed
merge would need compatible cameras, a stable pose and correspondences
including which surface is visible. Neither the absolute gap nor the
value of a full-turn merge was established by this front. No view is locked.

## Offline replay

With the saved [contact study](SEAMS.md#replay) and private observations in place,
run from the repository root.

```sh
export THRUM_OFFLINE=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python -m unittest tests/test_body_independent.py
.venv/bin/python proof/83-body/h3_tracks_review.py --check
.venv/bin/python proof/83-body/h3_tracks_inspector.py --check
```

The [comparison manifest](tracks-study.json) identifies each immutable
build. The separate controls are diagnostics. They do not replace the
front or change any earlier acceptance criteria.
