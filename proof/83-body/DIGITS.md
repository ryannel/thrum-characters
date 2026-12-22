# Where one finger overlaps another

[Before and after](http://127.0.0.1:5204/sculpt/?walk=83a443e572f30f2d48378d2fd6e0bdc4b94624ee969932ba4168c3d98e8ecf83&run=fingers&before=1&versus=floor&mode=clay&region=hand1&x=0.4124&y=-0.093&z=22) · [Check the openings](http://127.0.0.1:5204/sculpt/?walk=83a443e572f30f2d48378d2fd6e0bdc4b94624ee969932ba4168c3d98e8ecf83&run=fingers&before=1&versus=joined&mode=clay&region=hand1&x=0.4124&y=-0.093&z=22&yaw=7) · [Uncertain outer contact](http://127.0.0.1:5204/sculpt/?walk=83a443e572f30f2d48378d2fd6e0bdc4b94624ee969932ba4168c3d98e8ecf83&run=fingers&mode=clay&region=hand0&x=-0.411&y=-0.094&z=22) · [Combined errors](http://127.0.0.1:5204/sculpt/?walk=83a443e572f30f2d48378d2fd6e0bdc4b94624ee969932ba4168c3d98e8ecf83&run=fingers&qa=8df3e89dacfbc1db26e5d2028881ca90b4bef24424b05f0dbe3a6e802e83e1b4&before=1&versus=joined&mode=errors&err=both&band=0&region=hand1&x=0.4124&y=-0.093&z=22)

**Keep Finger detail for reviewing the visible joins.** The evidence supports separating fingers at several contacts. The front cannot establish their hidden shape. The outer contact at the left of the photograph has inconsistent depth order. Keep all four editable and unlocked.

## What changes in the actual mesh?

Four background gaps continue into strong opposed turns in the tight hand normals. A [short trace](h3_digit_tracks.py) follows each turn. The local pointmap supplies a vote about order along each trace. Its scale never enters the fit. Compare the darkest part of the photograph, the full-body normal transition and the two depth estimates independently. Do not copy a shadow into a groove.

[Joined and Separate](h3_digit_fit.py) use the same height anchor, whole-body normals, solver and editable radius. Separate gives each side its own depth and keeps the two edges coincident in the front projection. Each of the four gaps starts at a single background pixel connected to the outside only diagonally. Stopping at that pixel leaves a small bridge in free orbit. [Splitting the last cell](../../pipeline/depth/integration/contact.py) removes it without adding a single hidden face. Finger detail uses the same split and allows extra directions where the tight hand agrees with the full-body normal. A discrepancy above 38° gets zero weight.

## Results inside the four contacts

All trials begin with [Floor check](BALANCE.md#the-outline-and-the-largest-depth-errors). The first two scores use the union of four bands within 7 grid spacings of a trace. They include 1,878 measured rays. The wider test uses 5,582 pixels in the reserved blocks at the same locations. Compare raw predictions and one fixed rotation for each hand. Misses stay in the denominator.

| Export | Depth within 1 mm | Original normal within 5° | Original normal over 25° | Wider within 5° | Wider after alignment |
| --- | ---: | ---: | ---: | ---: | ---: |
| Floor check | 586 | 194 | 364 | 522 | 259 |
| Joined | 600 | 141 | 210 | 355 | 220 |
| Separate | 470 | 388 | 38 | 793 | 728 |
| Finger detail | 484 | 245 | 65 | 1,207 | 999 |

The best wider result still passes only 21.62% locally. Separate best fits the original normals, with a higher median error on all four wider comparisons than Finger detail. Joined fits the original depth best and leaves a visible ramp. These predictions come from the same model on the same exposure. They test sensitivity to framing. They cannot validate the absolute gap in millimetres.

| Gap start on 1,364 × 2,046 front | Local order votes | Original votes | Repeated depth votes | Fitted median separation |
| --- | ---: | ---: | ---: | ---: |
| 88, 843 | 50/50 | 11/25 | 13/25 | 1.63 mm |
| 116, 847 | 44/44 | 19/22 | 18/22 | 9.48 mm |
| 1,273, 841 | 50/50 | 25/25 | 25/25 | 4.54 mm |
| 1,247, 847 | 50/50 | 25/25 | 25/25 | 9.66 mm |

The local votes use half rows. The [audit](h3_digit_checks.py) samples the full-body fields at integer rows and three grid spacings to either side. Each projected pair on the reloaded mesh keeps the proposed order. All 47,579,136 front silhouette decisions match the starting GLB. Vertex positions outside the bands are identical. These checks cover the change at the contacts only. The earlier floor exclusion still counts as 77 misses and the earlier head tests still apply.

## Replay

Use the saved Revised inputs, [support comparison](support-fit.json) and exported Floor check. No inference or other view is involved.

```sh
THRUM_OFFLINE=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python proof/83-body/h3_balance_review.py --study digits --check
THRUM_OFFLINE=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python proof/83-body/h3_digit_checks.py --check
THRUM_OFFLINE=1 .venv/bin/python -m unittest tests/test_body_digits.py tests/test_body_front_occlusion.py tests/test_body_front_folds.py
```

[Whole-front scores](digits-fit.json) and [local checks](digit-checks.json) name the actual reloaded files. Private meshes, photographs and maps stay local.
