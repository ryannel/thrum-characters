# Which large normal errors are supported by the close-ups?

[Face](http://127.0.0.1:5204/sculpt/?walk=e854e94202e07657657ffed411a1ec9275f432df40ca751c567ae4898438edd7&run=corner&mode=clay&before=1&versus=body&light=35&region=head&x=0.001776&y=-0.394886&z=6.5) · [Lip seam](http://127.0.0.1:5204/sculpt/?walk=e854e94202e07657657ffed411a1ec9275f432df40ca751c567ae4898438edd7&run=corner&before=1&versus=body&mode=clay&light=35&region=head&x=.002&y=-.358&z=25) · [Lip errors](http://127.0.0.1:5204/sculpt/?walk=e854e94202e07657657ffed411a1ec9275f432df40ca751c567ae4898438edd7&run=corner&qa=c26509d4d859259f4a151efa74a42832f23c370c6abc5f83790ce63bf71ba394&mode=errors&err=normal&band=2&before=1&versus=body&region=head&x=.002&y=-.358&z=25) · [Eye errors](http://127.0.0.1:5204/sculpt/?walk=e854e94202e07657657ffed411a1ec9275f432df40ca751c567ae4898438edd7&run=corner&qa=c26509d4d859259f4a151efa74a42832f23c370c6abc5f83790ce63bf71ba394&mode=errors&err=normal&band=2&before=1&versus=body&region=head&x=.002&y=-.396&z=15) · [Torso](http://127.0.0.1:5204/sculpt/?walk=e854e94202e07657657ffed411a1ec9275f432df40ca751c567ae4898438edd7&run=corner&qa=c26509d4d859259f4a151efa74a42832f23c370c6abc5f83790ce63bf71ba394&mode=errors&err=fan&band=0&before=1&versus=cycle&region=torso&x=.012&y=-.09&z=5.5) · [Arm junction](http://127.0.0.1:5204/sculpt/?walk=e854e94202e07657657ffed411a1ec9275f432df40ca751c567ae4898438edd7&run=corner&qa=c26509d4d859259f4a151efa74a42832f23c370c6abc5f83790ce63bf71ba394&mode=errors&err=fan&band=0&before=1&versus=cycle&region=torso&x=.1345&y=-.2324&z=17) · [Quality](http://127.0.0.1:5204/sculpt/?walk=e854e94202e07657657ffed411a1ec9275f432df40ca751c567ae4898438edd7&run=corner&qa=c26509d4d859259f4a151efa74a42832f23c370c6abc5f83790ce63bf71ba394&mode=clay&panel=quality&band=0&region=head&x=.002&y=-.358&z=25)

**Keep the seam between the lips.** The whole-body normal favours a smooth transition. The two higher resolution estimates of the same pixels show a sharp fold. They share the original photograph and model. This checks scale sensitivity and says little about the absolute depth of that fold.

## Read the disagreement

Use **Quality → Normal errors → Lip errors**. Violet means the first visible face misses the original normal but passes the tight and wider crop checks after registration. Gold is another miss, including locations with no crop. Neither colour counts as a pass. At 25° there are 590 visible misses across the front. 354 of them pass both crop checks. The other 555 misses are measurements outside the retained floor outline. The mask and every original threshold stay in place.

Mark a sample to see the error band relative to the original, tight, wider and raw wider prediction before alignment. **Held** means that the surrounding source pixels stayed out of the rotation fit. [These checks](h3_direction_checks.py) interpolate directions to the ray, use the same geometric face normal for every comparison and leave the picture and surface alone. There are 192,812 such rays over the five windows. 77,083 use the reserved blocks. The wider normal is never used in the solve.

Inspect the same fixed strip of 690 rays at the mouth, columns 651 through 719 and rows 287 through 296 on the 1,364 × 2,046 chart. We selected it after looking at the misses on [Variable depth](FAN.md). It contains 148 errors above 25°, of which 70 lie inside reserved blocks. Use this same selection even for Body only. Medians in degrees on those 70 samples are below.

| Direction | Error to wider | Error to raw wider | Error to original |
| --- | ---: | ---: | ---: |
| Original prediction | 41.09 | 50.23 | 0 |
| Body only | 47.99 | 56.32 | 9.77 |
| Angle choice | 9.12 | 15.78 | 37.21 |

Angle choice is closer to the aligned wider estimate than the original normal on 68 of these 70 rays, 65 before alignment. At the eyes the corresponding counts are 44 and 35 of 44. Across **all 330 reserved mouth rays**, the median error of Angle choice is 6.17° aligned and 13.96° raw, compared with 13.83° and 14.73° for Body only. The gain on the raw field is more modest. Few highly discordant hand and foot samples are in the reserved subset. Hand A has none. Do not extrapolate the facial result.

## Check the choice of diagonal

Start with Variable depth. Reopen its GLB. Keep every one of the 1,469,541 vertices, the source camera, all support flags, and every close-up triangle fixed. Only intact body cells with complete depth and normal neighbourhoods can change. In each of 393,253 squares compare both [triangulations](../../pipeline/depth/integration/diagonals.py). The control uses the shortest 3D diagonal. Angle choice minimises the worst of six angles between face directions and original corner observations. No first-hit order or score threshold enters the choice.

For both methods protect 294 cells whose central depth would change by more than a quarter of the sample pitch. Compute the crossing by interpolating inverse depth. Angle choice changes 201,171 diagonals with a median central shift of 0.0019 mm, p95 of 0.0146 mm and maximum of 0.2242 mm. All 47,579,136 silhouette tests are identical. Unlike a vertex test, a point inside a triangle sees a different plane when its diagonal changes.

| Reopened GLB | Depth and normal | All adjacent normals | Both depths and all normals | Second grid at 5° | Mean on second grid |
| --- | ---: | ---: | ---: | ---: | ---: |
| Variable depth | 416,474 | 560,072 | 383,490 | 118,523 | 3.728° |
| Shortest diagonal | 417,572 | 563,492 | 384,764 | 118,774 | 3.721° |
| Angle choice | 417,741 | 566,505 | 386,281 | 118,945 | 3.713° |

The first three counts use 624,446 original rays, 1 mm and 5°. The 1,536-row prediction tests 159,159 points inside the eligible squares. Exclude samples within 1/32 chart pixel in either screen coordinate of a side or either diagonal. The second grid did not select the diagonals. It shares the photograph and was used for earlier local work. This small gain survives a change of sampling position. The left blue edge still shows 2.87° excess turn. A straight front view still misses the shape behind contacts.

## Offline replay

After [the adjacent triangle study](FAN.md), check the [measurements](diagonal-fit.json), [same-ray test](diagonal-checks.json) and [viewer record](diagonal-study.json). No new AI calls or rental.

```sh
THRUM_OFFLINE=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python proof/83-body/h3_diagonal_review.py --check
THRUM_OFFLINE=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python proof/83-body/h3_diagonal_audit.py --check
```
