# How do the fingers meet?

[Check the four contacts](http://127.0.0.1:5204/sculpt/?walk=98fc6d8db600e5230dedbb0b27d0d5ddfe0cfe78d139bf8236a4489dc61c7a56&run=web&qa=ee9078a72c77732953f89ee1d0e11592b2a291984983b0a84753b2de1078d21d&region=hand0&x=-.423828&y=-.09446&z=22&mode=clay&band=0&panel=quality) · [Screen left](http://127.0.0.1:5204/sculpt/?walk=98fc6d8db600e5230dedbb0b27d0d5ddfe0cfe78d139bf8236a4489dc61c7a56&run=web&before=1&versus=shared&region=hand0&x=-.423828&y=-.09446&z=22&mode=clay&light=10) · [Screen right](http://127.0.0.1:5204/sculpt/?walk=98fc6d8db600e5230dedbb0b27d0d5ddfe0cfe78d139bf8236a4489dc61c7a56&run=web&before=1&versus=shared&region=hand1&x=.40696&y=-.089903&z=22&mode=clay&light=10) · [At 38×](http://127.0.0.1:5204/sculpt/?walk=98fc6d8db600e5230dedbb0b27d0d5ddfe0cfe78d139bf8236a4489dc61c7a56&run=web&before=1&versus=shared&region=hand0&x=-.410&y=-.098&z=38&mode=clay&light=55) · [Crop normals](http://127.0.0.1:5204/sculpt/?walk=98fc6d8db600e5230dedbb0b27d0d5ddfe0cfe78d139bf8236a4489dc61c7a56&run=web&region=hand0&x=-.423828&y=-.09446&z=22&mode=normal&source=normal&crop=1)

Keep **Along fingers** for the working hollow. The steep edges have fewer
unexplained turns, the fingers stay apart and the four knuckle probes do
not change. We still have little evidence for depth where the digits meet.
Keep this view open.

## What changes on the exported surface

| Trial | Steps on triangles | Steps in clay | Repeated turns | On wider grid | Held depth and normal |
| --- | ---: | ---: | ---: | ---: | ---: |
| 45% repeated | 361 | 10 | 958 | 351 | 53 |
| Pin samples | 295 | 8 | 958 | 354 | 51 |
| Large steps | 231 | 1 | 957 | 358 | 54 |
| Strong fit | 78 | 0 | 955 | 344 | 49 |
| Along fingers | 164 | 1 | 959 | 354 | 50 |

Lower is better for the first two columns of results. Higher is better for
the last three. All results refer to the same **Revised** photograph.

- Trace eight paths along each of the [four contacts](DIGITS.md). A step
  is a change of direction more than 5° sharper than both crop estimates
  over a quarter of a chart sample. Test 2,560 intervals at a different
  position and spacing from the fit. Compare the actual triangle planes
  and the normals interpolated for shading. On the four contacts the
  triangle counts fall from 96 / 130 / 43 / 92 to 27 / 65 / 20 / 52.
  Excluding intervals where either crop interpolates to a vector of
  length at most 0.75 at either endpoint gives 358 → 161 over 2,378
  intervals. This tests sensitivity to mixed pixels beside the cuts.
- Count bends on the two hands that both crops predict, using the
  [signed changes](LINES.md) at the tight crop centres. Of 3,522 bends,
  959 match the wider direction change within 2°. On 61,135 quiet
  samples matches fall from 57,951 to 57,910. The head and both feet
  are unchanged. The four short knuckle readings are still 2.49°,
  2.64°, 1.21° and 1.15°.
- Repeat on the wider sensor's own centres. Require at least one quarter
  of a tight pitch from the nearest tight centre and every chord endpoint
  in an unused alignment block. There are 1,539 supported bends.
  On the same grid 18,471 of 19,688 quiet samples pass, down one. Of
  28,419 directions, 6,821 match within 5° without calibration, down 20.
  After the fixed tilt correction 21,339 match either way. These are
  checks at different sampling positions, all from one image.
- Rebuild from offsets 0 and 2. Compare with offsets 1 and 3 inside the
  unused registration blocks. Include the points close to the open edges
  in a separate count. Of 1,208 nearby rays 365 are within 1 mm both
  times. Only 50 also agree with the original direction within 5°, down
  three. Across the original 259,095 interior test rays the joint count
  falls from 206,390 to 206,388.

**Large steps** does slightly better on the last two columns. It leaves 67
more steps in the actual planes. **Strong fit** moves up to 0.348 mm at a
measured point and loses the most repeated turns on both grids. The chosen
compromise gives up some quiet-skin and absolute direction matches. It
keeps the repeated bends at both scales and removes over half the excess
steps. These small differences in match counts do not establish true shape.

## How to reproduce the fit

Start from [the body fit](BROAD.md). Leave the 12,586 open edge points,
their gaps in depth, all triangles and all 47,579,136 silhouette decisions
fixed. Earlier trial fits allowed both sides to move along their camera
rays. An opening of 0.185 mm narrowed to 0.040 mm. Fixing both sides
avoids that collapse. Adding triangles alone cannot give us another
view of the occluded skin.

Use only the original full-frame and tight hand fields to fit. Along
both sides of each visible finger overlap, rasterize 21 paths at horizontal
offsets of 0.25 to 2.75 chart samples. Compare changes in the normal
vector between two points three eighths of a sample apart. A pair
stays on its own side, even when it skips over a triangle. Drop pairs
on the same triangle or crossing a missing observation. Preserve actual
turns in the prediction, including changes in sign. Do not penalize
a small vector mismatch under a 2° small-angle equivalent. Reach full
weight at 6°. The **Large steps** control uses excess magnitude to
decide which pairs receive weight. **Strong fit** uses every pair.

Solve for heights along fixed rays within five samples of a contact.
Retain the prior planes, weakly pull toward the tight directions, and
apply the original angular constraint at measured corners. Give
original samples extra weight against movement. **Pin samples** fixes
all original chart vertices. **Along fingers** changes 9,909 vertices
by at most 0.309 mm. The largest change at a measured sample is
0.165 mm. The resulting mesh remains one open component with 1,477,406
vertices and 2,942,224 triangles.

Across the original 624,446 rays, 418,196 pass the 1 mm and 5° test,
up two. With repeated depth also required, 395,513 pass, down two.
Around the contacts 142 of 1,878 pass the first test. The pointed notch
at the end of the split and the outer rim still show in the viewer.
This is a local improvement in visible shape. Neither the spacing
behind the edge nor its underside is confirmed.

With the saved private inputs and preceding experiments installed,
run from the project root. The first three commands replay the study.
The last two rebuild and verify the working hollow alone.

```sh
export THRUM_OFFLINE=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python proof/83-body/h3_web_review.py --check
.venv/bin/python proof/83-body/h3_web_reserve.py --check
.venv/bin/python proof/83-body/h3_web_audit.py --check
.venv/bin/python proof/83-body/h3_hollow.py --fresh
.venv/bin/python proof/83-body/h3_hollow.py --check
```

[Fit](h3_web_fit.py) · [Trace pairs](../../pipeline/depth/integration/traces.py) · [Reload check](h3_web_audit.py) · [Reserved depth](web-reserve.json) · [Measurements](web-checks.json)
