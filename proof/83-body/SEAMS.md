# Which direction belongs to each finger?

23 December 2026 · Orla · one covered front · no new predictions

[Hand normals](http://127.0.0.1:5204/sculpt/?walk=840db543763876af4b0282aee59356a2aa10caf7c7eb34b0e58fd127c7edb289&field=normal&crop=1&light=65&page=inputs&region=hand1&run=sides&step=1&x=0.4083189212177375&y=-0.07431151004918521&z=10.314642653613744&ref=photo) · [Hand depth](http://127.0.0.1:5204/sculpt/?walk=840db543763876af4b0282aee59356a2aa10caf7c7eb34b0e58fd127c7edb289&field=depth&crop=1&light=65&page=inputs&region=hand1&run=sides&step=1&x=0.4083189212177375&y=-0.07431151004918521&z=10.314642653613744&ref=photo) · [Before and after](http://127.0.0.1:5204/sculpt/?walk=840db543763876af4b0282aee59356a2aa10caf7c7eb34b0e58fd127c7edb289&run=sides&step=1&region=hand1&x=0.4136186079545454&y=-0.0867069128787879&z=32&light=65&before=1&versus=bends) · [Input at a contact](http://127.0.0.1:5204/sculpt/?walk=840db543763876af4b0282aee59356a2aa10caf7c7eb34b0e58fd127c7edb289&run=sides&step=1&region=hand0&x=-0.43403764204545453&y=-0.08836410984848486&z=32&light=-65&mx=0.06596235795454546&my=0.41163589015151514&source=normal&mode=normal&crop=1&feed=contacts&panel=details&split=40) · [Fold section](http://127.0.0.1:5204/sculpt/?walk=840db543763876af4b0282aee59356a2aa10caf7c7eb34b0e58fd127c7edb289&run=sides&step=1&region=hand0&source=normal&mode=normal&crop=1&aligned=1&panel=section&cut=crop-x-fine&mx=.08962180&my=.39763849&x=-0.4103782&y=-0.10236150999999999&z=22&light=10) · [Quality](http://127.0.0.1:5204/sculpt/?walk=840db543763876af4b0282aee59356a2aa10caf7c7eb34b0e58fd127c7edb289&run=sides&step=1&region=hand0&light=-65&z=9&x=-.4&y=-.085&panel=quality)

## Reopen the reported hand

Start on **References**, choose **Right hand**, then **Normals** or
**Depth**. The map selector names the prediction. **Photo mask**
uses the original 5,632 × 8,448 outline on the display. Switch to
**Unmasked** to inspect the exact same map with the background visible.
**View sculpt input** keeps the mark and opens the corresponding working
field. The depth fit uses the whole body. A close-up depth is a separate
diagnostic. In **Sculpt**, choose **Sculpt input → Finger contacts** to
trace the last adjustment and **Compare original** to see it next to
the saved prediction. The colours show requested directions per triangle.
Black leaves the prior surface alone. Select **Inspect** at a mark for
the triangle centre and the actual normal sample, in close-up coordinates.

The old [reported scoring view](http://127.0.0.1:5204/sculpt/?walk=5db4d8695d8247c61fd2218e79645d946c412aaf095567442f9cfc46cfa00bdb&field=normal&light=65&page=inputs&region=hand1&run=sides&step=1&x=0.4083189212177375&y=-0.07431151004918521&z=10.314642653613744)
enlarged the body map to a 1,364 × 2,046 grid and omitted excluded
samples. In that part of the frame the body model had just 139 × 186
measurements before interpolation. **Show right hand close-up** goes
straight to 768 × 1,024 predicted over a 1,152 × 1,536 section of
the same exposure. It shows nail shapes and finger folds. Diagonal
bands remain in the depth even away from the contour. The map
inspection changes display only. Earlier links keep the old sample
selection so a reported problem still opens.

## Why the ridge appears

A direction can look smooth on the map and point across the contact.
Near a boundary one interpolated sample can mix two opposite surface
tilts. In the [four trials](h3_seams_review.py) the images, camera,
foreground, mesh connectivity and depth checks stay fixed. The two
vertices on an open edge occupy nearly the same projected position at
different depths. [Solve for the distance between them](../../pipeline/depth/integration/separation.py)
in inverse depth and retain a positive gap. No smoothing of the source
predictions. No geometry between the fingers is claimed by this front.

* **Free slopes** lets each side fit the original direction with little
  resistance to motion.
* **Centre samples** penalises motion and refines the actual triangle
  normals. Both centre fits create a row of sharp edges.
* **Wider correction** samples up to a body step into the same finger.
  A line fit to nine neighbouring contact points defines the direction
  across the join. The support test must pass at both locations. The
  solver allows movement up to twelve body steps from the cut.
* **Finger contacts** uses the same queries. It starts returning to the
  previous plane after four steps and stops moving vertices at six.
  The rise at photo (504, 3359) stays at 0.156 mm over a 1.31 mm span,
  against 0.041 mm on the wider trial. The local normals imply 0.213
  and 0.233 mm. This fold still has too little relief.

## What survives export

[Both hands](seams-contacts.json) follow the image labels. Counts of
differences over 25° use the original triangle positions for every fit.
The wider check uses reserved blocks of the same photograph. Edge turns
are counted on each finger within one body step, never across the open cut.

| Surface | Body misses L / R | Wider misses L / R | Sharp turns L / R | Matches on held depths and normal |
| --- | ---: | ---: | ---: | ---: |
| Hands and feet | 26 / 28 | 400 / 179 | 21 / 33 | 211,111 |
| Free slopes | 136 / 116 | 48 / 138 | 409 / 174 | 211,165 |
| Centre samples | 136 / 126 | 36 / 126 | 416 / 182 | 211,122 |
| Wider correction | 148 / 117 | 144 / 197 | 13 / 23 | 211,118 |
| Finger contacts | 142 / 111 | 141 / 195 | 10 / 21 | 211,103 |

Keep **Finger contacts** as a local visual improvement. It cuts the number
of sharp turns from 54 to 31 and preserves depth order at all 562 pairs.
The wider left check improves, the right gets worse. Both crop estimates
dispute the body normal at 196 of 223 newly missed body positions.
The largest axial changes were 3.55 and 2.82 mm. Neither those movements
nor the gap widths have independent camera confirmation.

The [complete test](seams-fit.json) drops from 415,790 to 415,761 of
624,446 for both depths within 1 mm and the body normal within 5°.
The [reserve test](seams-reserve.json) rebuilds the camera and first
surface on offsets 0 and 2 before opening offsets 1 and 3. It loses
eight of 259,095 matches. All 2,379 missing foreground samples and the
32.92 mm worst depth miss stay visible. The front fails the original
lock test. No new angle has been fitted.

## Replay

The local exposure and maps are required. The review links use the
shared viewer on port 5204. The fresh rebuild includes every earlier
front step. Allow around six minutes on the development Mac. The
two-offset reserve costs another eight minutes. All tests are offline.

```sh
export THRUM_OFFLINE=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python proof/83-body/h3_hollow.py --fresh --through sides
.venv/bin/python proof/83-body/h3_hollow.py --check --through sides
.venv/bin/python proof/83-body/h3_seams_review.py --check
.venv/bin/python proof/83-body/h3_seams_reserve.py --check
.venv/bin/python proof/83-body/h3_seams_contacts.py --check
.venv/bin/python proof/83-body/h3_seams_audit.py --check
.venv/bin/python proof/83-body/h3_seams_inspector.py --check
.venv/bin/python proof/83-body/h3_joint_browser.py --sides --browser "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
.venv/bin/python proof/83-body/h3_reference_browser.py --browser "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
```
