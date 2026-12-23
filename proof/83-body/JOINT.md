# Joint fit under side light

[Photo and sculpt](http://127.0.0.1:5204/sculpt/?walk=05ce300382cea0b30c22fd98ba8183daa9c4ddda08060d24d29452b6ba836d21&run=joint&step=1&region=head&x=.001776&y=-.394886&z=6.5&light=60) · [Reported camera](http://127.0.0.1:5204/sculpt/?walk=05ce300382cea0b30c22fd98ba8183daa9c4ddda08060d24d29452b6ba836d21&run=joint&step=1&crop=1&light=45&region=head&x=0.06557926600820273&y=-0.4032862927986656&z=8.225769062416125) · [Fixed upper lid](http://127.0.0.1:5204/sculpt/?walk=05ce300382cea0b30c22fd98ba8183daa9c4ddda08060d24d29452b6ba836d21&run=joint&step=1&region=head&x=0.022283380681818232&y=-0.3956557765151515&z=15&light=10&mx=0.5222833806818182&my=0.10434422348484848&source=normal&feed=body&split=44&panel=details) · [Forehead depth](http://127.0.0.1:5204/sculpt/?walk=05ce300382cea0b30c22fd98ba8183daa9c4ddda08060d24d29452b6ba836d21&run=joint&step=1&region=head&x=-0.0045276988636363535&y=-0.4271425189393939&z=12&light=10&mx=0.49547230113636365&my=0.07285748106060606&source=depth&feed=body&panel=details&split=44) · [Quality at 1 mm and 5°](http://127.0.0.1:5204/sculpt/?walk=05ce300382cea0b30c22fd98ba8183daa9c4ddda08060d24d29452b6ba836d21&run=joint&step=1&panel=quality&band=0)

**Keep Joint fit for further work. The front is still open.** More of the same
body rays agree with both depth estimates and the original normal. The two
depths share one photo and one prediction. They disagree by over 2 mm on
80,887 rays. No placement can put one surface within 1 mm of both on those
rays. Even the separate single-depth comparison fails. First-hit preservation
on future cameras is a separate question.

## What moved

Use **Mark → Inspect → View** to read the axial difference between
[Shared edges](PROFILES.md) and Joint fit at the nearest body-grid ray.
Positive means toward the camera. The two examples above read 0.000 mm
at the eyelid and −0.298 mm on the forehead. The original sensor,
resampled body grid and native photo have different centres. The exact
triangle hit at the photo mark is in **On the exported sculpt**.
**Compare original** keeps the untouched return beside the selected
[processing stage](MAPS.md). **Section** plots the old and new GLBs
against the original readings.

The [fitter](../../pipeline/depth/integration/joint.py) changes height
along existing camera rays. Only the displacement is represented on a
coarser cubic spline grid. The [objective](../../pipeline/depth/integration/joint.cpp)
uses both depth intervals, the original and registered close-up directions,
and derivatives of the displacement. Compare every incident plane at each
measured vertex so changes in triangle ordering cannot buy a better fit.
Steep disagreements above 19° on the prior surface protect the whole
triangle. Also pin open edges. The fit uses no wider normal or reserved score.

The fresh replay produced `0c993eb65253e3dd9859abb5fba07c09321dc570019084daf43a0e87a45b046a.glb`
in 316.6 s. The export has the same 1,477,406 vertices, 2,942,224 triangles,
12,586 boundary vertices and one open component. The fit moved 1,373,339 vertices. The median change over the permitted vertices is 0.055 mm, the 95th percentile
0.324 mm and the maximum 1.200 mm. Body-ray readings have a different
denominator. All 22,555 protected vertices remained identical. No new
non-manifold edges, transverse intersections or native silhouette changes
were detected. The 11,721 inferred grid heights remain labelled.

## Compare exports

Each match requires both depths within 1 mm and the original direction
within 5° at the first visible triangle. The same 624,446 original rays
are scored, including 555 missed by the contact treatment at the feet.

| Fit | Matches | Added misses above 25° | Diagonal ripple, µm | Withheld matches |
| --- | ---: | ---: | ---: | ---: |
| Shared edges | 398,217 | 0 | 0.698 | 206,845 |
| Free turns | 424,037 | 69 | 0.706 | 215,746 |
| Fine spacing | 417,394 | 0 | 1.753 | 211,147 |
| Joint fit | 415,749 | 0 | 0.701 | 211,111 |

Free turns allows steep folds to move. The higher score comes with new
visible errors under side light. Four samples between controls on Fine
spacing more than doubles the diagonal ripple. With six samples the
original-direction 95th percentile improves from 5.33° to 5.04° while
the original-depth 95th percentile **worsens** from 2.72 to 2.82 mm.
The largest depth miss is still 16.28 mm. Of the original rays,
429,545 pass the first depth and direction, 554,233 pass the repeated
depth and direction. Keep both. Of the compatible depths, 105,250
miss only depth, 10,327 only direction and 11,678 both.
567 visible samples still miss the original normal by more than 25°.
Do not declare a lock on the basis of silhouette overlap.

[Lower lip](http://127.0.0.1:5204/sculpt/?walk=05ce300382cea0b30c22fd98ba8183daa9c4ddda08060d24d29452b6ba836d21&run=joint&step=1&region=head&x=0.0020419034090909394&y=-0.3543442234848485&z=32&light=65&source=source) · [Reverse the light](http://127.0.0.1:5204/sculpt/?walk=05ce300382cea0b30c22fd98ba8183daa9c4ddda08060d24d29452b6ba836d21&run=joint&step=1&region=head&x=0.0020419034090909394&y=-0.3543442234848485&z=30&light=-65) · [Input and fitted normals](http://127.0.0.1:5204/sculpt/?walk=05ce300382cea0b30c22fd98ba8183daa9c4ddda08060d24d29452b6ba836d21&run=joint&step=1&region=head&x=0.0020419034090909394&y=-0.3543442234848485&z=34&light=10&source=normal&crop=1&mode=normal&feed=rotation) · [Section](http://127.0.0.1:5204/sculpt/?walk=05ce300382cea0b30c22fd98ba8183daa9c4ddda08060d24d29452b6ba836d21&run=joint&step=1&region=head&x=0.0020419034090909394&y=-0.3543442234848485&z=26&light=10&mx=0.5020419034090909&my=0.14565577651515152&source=normal&crop=1&mode=normal&panel=section&cut=crop-x-fine)

The vertical crease at the lip centre is visible in the photo and both
close-up predictions. The whole-body prediction misses it. This supports
keeping the crease. Its depth and several much finer lines remain uncertain.

## Checks outside the fit

The [separate rebuild](h3_joint_reserve.py) uses offsets 0 and 2, then
tests 1 and 3. It recomputes the camera. It retains the original normal
test and uses the omitted depths on 259,095 samples. Median absolute
depth error drops from 0.514 to 0.491 mm. At the 95th percentile it drops
from 1.838 to 1.765 mm. The three losses below are real. Sides refer
to the photograph. Windows cover part of the frame.

| Window | Prior | Joint fit |
| --- | ---: | ---: |
| Head | 24,531 | 26,170 |
| Left hand | 544 | 1,714 |
| Right hand | 807 | 687 |
| Left foot | 6,158 | 5,460 |
| Right foot | 8,195 | 8,125 |

The wider head prediction after a fixed camera rotation gains matches
from 33,210 to 36,767 of 45,757. Without that rotation it loses matches
from 2,901 to 2,340. Short turns matching the wider check within 2°
fall from 1,359 to 1,334 of 5,685. This limits the claim about detail.
These checks share model and image biases. A synthetic known-height
ridge with inverse distance 0.34 retains 0.165 of its true 0.163 mm
height. Its mean absolute error in the control interior falls from
0.397 to 0.128 mm. That exercise tests the optimizer only.

A separate [phase diagnostic](h3_joint_phase.py) finds 60.8% of the first
pass departure energy on the diagonal frequency in 3,215 complete 4 × 4
blocks. Predicting the first phase from the other three reduces the median
distance to the four-pass mean from 0.884 to 0.573 mm on 55,183 interior
samples. That mean contains the first pass. Do not equate agreement with
the mean to anatomical accuracy. This diagnostic never changes the inputs.

## Offline replay

Start with the saved [front observations](PROFILES.md) and
[map comparison](MAPS.md#replay). The fresh geometry command runs
without previous meshes. The comparison commands also require the
saved control reports and meshes. They check the published measurements.
The browser checks use the local viewer and loopback requests only.

```sh
export THRUM_OFFLINE=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python proof/83-body/h3_hollow.py --fresh --through joint
.venv/bin/python proof/83-body/h3_hollow.py --check --through joint
.venv/bin/python proof/83-body/h3_joint_phase.py --check
.venv/bin/python proof/83-body/h3_joint_review.py --check
.venv/bin/python proof/83-body/h3_joint_reserve.py --check
.venv/bin/python proof/83-body/h3_joint_audit.py --check
.venv/bin/python proof/83-body/h3_joint_inspector.py --check
.venv/bin/python proof/83-body/h3_joint_browser.py --browser "$CHROME"
.venv/bin/python proof/83-body/h3_inspection_browser.py --browser "$CHROME"
.venv/bin/python proof/83-body/h3_sensor_browser.py --browser "$CHROME"
```

[Export](joint-fit.json) · [Reserved pair](joint-reserve.json) ·
[Measurements](joint-checks.json) · [Folds](joint-sections.json) ·
[Viewer](joint-study.json) · [Phase test](joint-phase.json)
