# Which folds survive on the hands and feet?

[Finger cross-section](http://127.0.0.1:5204/sculpt/?walk=a6b5ade1a6affd10991dde3aaaf9b76a9bbd0e2232edd6fa5714987d18d759b9&run=bends&step=1&region=hand0&source=normal&mode=normal&crop=1&aligned=1&panel=section&cut=crop-x-fine&mx=.08962180&my=.39763849&x=-0.4103782&y=-0.10236150999999999&z=22&light=10) · [The remaining line between fingers](http://127.0.0.1:5204/sculpt/?walk=a6b5ade1a6affd10991dde3aaaf9b76a9bbd0e2232edd6fa5714987d18d759b9&run=bends&step=1&region=hand0&x=-0.4262316715542522&y=-0.09408602150537637&z=36&light=-65&source=normal&crop=1&mode=normal&feed=rotation) · [Earlier head camera](http://127.0.0.1:5204/sculpt/?walk=a6b5ade1a6affd10991dde3aaaf9b76a9bbd0e2232edd6fa5714987d18d759b9&run=bends&step=1&crop=1&light=45&region=head&x=0.06557926600820273&y=-0.4032862927986656&z=8.225769062416125) · [Quality report](http://127.0.0.1:5204/sculpt/?walk=a6b5ade1a6affd10991dde3aaaf9b76a9bbd0e2232edd6fa5714987d18d759b9&run=bends&step=1&region=head&x=0.002397017045454586&y=-0.33126183712121215&z=15&light=20&panel=quality)

Keep **Hands and feet** for the next front study. The short folds
look more like the close-ups without the extra sharp creases of the
stronger trial. The leftmost finger still has a raised line against its
neighbour, the small toes run together and the front is open for review.
Hand and foot labels here follow the image.

## How to inspect it

Open the marked finger and read the cross-section with the reference
and clay visible. Across 1.31 mm the prior mesh rises 0.131 mm above
the line joining the two endpoints. The new surface reaches 0.156 mm.
The two normal predictions imply 0.213 and 0.233 mm. The undershoot
survives export. Switch the reference to **Model output** and compare
it with **Sculpt input** at the same spot. All three geometry trials
use the same colour, masks, camera, sample positions and depth data.

## What changes

The [fit](h3_bends_fit.py) uses one tight normal field per region.
The [solver](../../pipeline/depth/integration/bends.py) moves vertices along
their camera rays. Changes in local slope determine where to work.
The pilot fits local slopes and body directions. The second trial adds
short chords and matches the change in unit normal between neighbouring
triangles, using the derivative of each normal with respect to inverse
depth. Neither trial fits through a cut. Both leave the rim, weak
responses, crop edges and disputed body planes alone. If a body ray
already agrees with both depths within 1 mm it stays within that pair
of bounds. The solver freezes vertices incident to a newly excessive
body tilt and resolves the remaining system. No raw normal, depth,
colour or support sample changes.

The [known surface test](../../tests/test_body_bends.py) has a 160 μm
crest in perspective. A 19 μm starting height reaches 41 μm with the
pilot and 96 μm with the second trial. The parallel case goes from 23
to 45 and 99 μm against 164 μm. This check can show a recovery of
known relief. On Orla both close-ups come from one exposure.

## Independent checks on the exported triangles

| Check | Jaw and neck | Strong local pilot | Hands and feet |
| --- | ---: | ---: | ---: |
| Both body depths within 1 mm and body normal within 5° of 624,446 | 415,752 | 416,144 | 415,790 |
| Replay with two offsets reserved, matches of 259,095 | 211,111 | 211,115 | 211,111 |
| Repeated bends matched at 4 / 8 / 12 grid steps | 1,004 / 32,198 / 110,698 | 1,377 / 32,954 / 111,429 | 1,394 / 32,764 / 111,363 |
| Strong bend where both are quiet at the same spans | 2 / 27 / 237 | 3 / 27 / 230 | 1 / 16 / 213 |
| Left finger crease, changes of direction off by over 10° | 1,025 | 1,080 | 866 |
| Wider crop over 10°, left / right hand | 831 / 251 | 873 / 256 | 706 / 242 |
| Wider crop over 10°, left / right foot | 421 / 7 | 531 / 18 | 446 / 15 |

The [neighbour test](h3_bends_edges.py) compares changes across the
same shared edges in all three exports. It measures the length of the
difference between the two changes in unit vector, expressed as an
equivalent unit-sphere angle. Both centres must land in the same
reserved block for the wider comparison. The [section test](bends-sections.json)
requires repeated bends of at least 0.1 mm with matching sign and
within a factor of two. Quiet means both predictions are below 0.025 mm.
The [depth replay](bends-reserve.json) trains with offsets 0 and 2,
including calibration, then checks 1 and 3. The unchanged total hides
12 fewer passes on the left hand, one extra on the right, and 11 extra
on the left foot. These are resamplings of the same photograph.

[Keep the prior feet](http://127.0.0.1:5204/sculpt/?a=36af5964cc1f3c8564d590b452ce37c93f93db40f177a3cfa837388d4a9ecffa&b=964965d8c7b4ce2e867080626117100dafcc463d753e9116d05e403dbd523d8a&light=-65&z=8&x=-.19&y=.43) · [Other foot](http://127.0.0.1:5204/sculpt/?a=36af5964cc1f3c8564d590b452ce37c93f93db40f177a3cfa837388d4a9ecffa&b=964965d8c7b4ce2e867080626117100dafcc463d753e9116d05e403dbd523d8a&x=.191&y=.43&z=8.5&light=-40) · [Identical hand control](http://127.0.0.1:5204/sculpt/?a=36af5964cc1f3c8564d590b452ce37c93f93db40f177a3cfa837388d4a9ecffa&b=964965d8c7b4ce2e867080626117100dafcc463d753e9116d05e403dbd523d8a&x=-.4103782&y=-.10236151&z=22&light=-65)

The [hands-only control](bends-regions.json) restores the prior feet on
disk and measures the exported mesh again. Its joint count is 415,755.
The new feet add 35 joint matches and 244 repeated shortest bends at
the cost of 33 extra disagreements in the wider edge test and one extra
short bend on quiet skin. At the two side lights the broad toe shapes
remain almost identical. Keep the four-region version provisionally.
There is no second reserved-depth replay of the hands-only control.

The [selected export](bends-fit.json) moves 445,831 vertices by a median
0.00846 mm and at most 1.533 mm in depth. Its 1,477,406 vertices and
2,942,224 faces remain one component with 12,586 boundary vertices, no
nonmanifold edges and no detected transverse intersections. The native
outline and all 635,612 body grid hits stay put. 11,721 heights are
inferred. All 2,379 original outline exclusions stay in the report,
including 555 valid rays. The 11 observed depth errors above 20 mm
(worst 32.92 mm) and 560 normal errors over 25° remain. This is still
the first hollow. See [the prior jaw test](BANKS.md).

## Replay

From the repository root with the private local measurements and prior
study caches. The fresh path reproduced the exported GLB byte for byte
in 360 seconds. Replaying the independent offsets costs another full fit.

```sh
export THRUM_OFFLINE=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python proof/83-body/h3_hollow.py --fresh --through bends
.venv/bin/python proof/83-body/h3_hollow.py --check --through bends
.venv/bin/python proof/83-body/h3_bends_review.py --check
.venv/bin/python proof/83-body/h3_bends_reserve.py --check
.venv/bin/python proof/83-body/h3_bends_audit.py --check
.venv/bin/python proof/83-body/h3_bends_inspector.py --check
.venv/bin/python proof/83-body/h3_bends_regions.py --check
.venv/bin/python proof/83-body/h3_joint_browser.py --bends --browser "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
```
