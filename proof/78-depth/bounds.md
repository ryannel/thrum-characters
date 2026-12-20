# Why the side and front depth maps disagree

[Study](README.md) · [Profiles](profiles.md) · [Native support](peers.md) · [All pairs and regions](bounds.csv)

The left profile puts the visible side of Orla’s nose well out over the cheek in the frontal camera. Even allowing both maps their full depth tolerance, the estimated point would have to be in front of the front surface. This is a test of the measured maps and frozen camera calibration. It makes no assumption that the fitted shape is accurate.

![Smallest positive gaps on the left and right of Orla’s original turnaround](orla/saved-bounds.jpg)

## A single ray

Take **(334, 1542)** in the native left depth crop. Its calibrated depth is 38.325 mm. Move it ±2.896 mm along that ray. In the front image the segment runs from (1548.65, 1583.37) to (1605.09, 1584.13). Its depth in the front camera is at least 91.270 mm. Larger values are nearer.

The enclosing rectangle covers columns 1547–1607 and rows 1582–1586 including both ends. All 305 pixels have valid depth. The nearest of them measures 78.691 mm. Even giving it another 2.896 mm towards the viewer only reaches 81.587 mm. The remaining gap is **9.68 mm**. This is the smallest positive gap in this window.

The rectangle contains the four surrounding pixel centres for every position on the segment. The argument assumes a resolved first surface between samples. A convex interpolation of the permitted depths satisfies it. A hidden spike between pixel centres could evade it. The result also depends on the rigid poses and per-image affine range conversions. It identifies a conflict under those assumptions. It cannot say which measurement or calibration is wrong.

## Same test on both people

The tip, bridge and wings use the same fixed visible windows as the scorecards. They include some adjacent surface. A pixel with missing or cropped peer evidence stays unknown. Counts in the table compare each side with the sheet front. The distances describe the positive gaps only.

| Person | Maps | Profile | Tip conflicts / valid | Unknown | Largest patch | Min mm | Median mm |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Orla | [saved](orla/saved-bounds.jpg) | Left | 15,066 / 15,066 | 0 | 15,065 | 9.68 | 20.23 |
| Orla | [saved](orla/saved-bounds.jpg) | Right | 16,227 / 16,227 | 0 | 16,227 | 3.52 | 17.25 |
| Orla | [direct](orla/direct-bounds.jpg) | Left | 15,791 / 15,791 | 0 | 15,791 | 9.55 | 20.10 |
| Orla | [direct](orla/direct-bounds.jpg) | Right | 18,189 / 18,189 | 0 | 18,188 | 5.86 | 17.89 |
| Arun | [saved](arun/saved-bounds.jpg) | Left | 4,358 / 4,358 | 0 | 4,356 | 15.94 | 23.04 |
| Arun | [saved](arun/saved-bounds.jpg) | Right | 9,587 / 9,587 | 0 | 9,584 | 10.25 | 23.07 |
| Arun | [direct](arun/direct-bounds.jpg) | Left | 5,317 / 5,317 | 0 | 5,317 | 12.82 | 19.66 |
| Arun | [direct](arun/direct-bounds.jpg) | Right | 10,030 / 10,041 | 0 | 10,030 | 1.00 | 21.00 |


| Person | Data | Profile | Bridge | Wings | Nostrils | Lips |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Orla | [saved](orla/saved-bounds.json) | Left | 25,686 / 26,412 | 34,365 / 34,365 | 9,197 / 9,197 | 25,630 / 25,630 |
| Orla | [saved](orla/saved-bounds.json) | Right | 25,073 / 26,208 | 30,816 / 36,161 | 9,567 / 9,573 | 32,074 / 32,087 |
| Orla | [direct](orla/direct-bounds.json) | Left | 25,604 / 27,223 | 35,928 / 35,928 | 9,605 / 9,605 | 27,444 / 27,444 |
| Orla | [direct](orla/direct-bounds.json) | Right | 27,745 / 28,301 | 34,369 / 38,522 | 11,086 / 11,086 | 37,191 / 37,199 |
| Arun | [saved](arun/saved-bounds.json) | Left | 11,735 / 11,735 | 19,472 / 19,473 | 4,493 / 4,494 | 12,242 / 12,269 |
| Arun | [saved](arun/saved-bounds.json) | Right | 17,345 / 17,356 | 29,808 / 29,809 | 6,285 / 6,295 | 16,412 / 16,434 |
| Arun | [direct](arun/direct-bounds.json) | Left | 14,494 / 14,698 | 21,984 / 22,094 | 5,063 / 5,084 | 13,519 / 17,190 |
| Arun | [direct](arun/direct-bounds.json) | Right | 19,398 / 19,486 | 31,793 / 31,961 | 6,610 / 6,663 | 14,075 / 16,693 |

Against the extra close portrait on the saved sets, all 31,293 Orla and 13,945 Arun profile-tip samples also give a positive gap. The grouped counts below span all tested directions and features, including the back. No evidence is removed, adjusted or rescaled for scoring.

![Smallest positive gaps on Arun’s new approved maps](arun/direct-bounds.jpg)

## Check against the mesh

For each positive gap, check the exported depth on that source ray. If it passes, project the actual hit into the other camera and test its four surrounding pixels. Count a missed hit first, then an out-of-tolerance hit. Joint success would be a counterexample on the sampled grid. These are **directed pairs**, so the same source may appear against multiple targets. The close portrait contributes four additional directed comparisons where available. Overlapping feature windows do not enter these totals.

| Person | Maps | GLB | Conflicts | Source miss | Source error | Peer miss | Peer error | Both pass |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Orla | saved | checked | 3,199,605 | 129,637 | 2,949,443 | 33 | 120,492 | 0 |
| Orla | saved | directional | 3,199,605 | 120,061 | 2,954,929 | 32 | 124,583 | 0 |
| Orla | direct | checked | 2,493,359 | 77,072 | 2,254,617 | 33 | 161,637 | 0 |
| Orla | direct | directional | 2,493,359 | 66,921 | 2,264,776 | 32 | 161,630 | 0 |
| Arun | saved | checked | 3,972,410 | 283,887 | 3,514,260 | 35 | 174,228 | 0 |
| Arun | saved | directional | 3,972,410 | 261,839 | 3,531,834 | 57 | 178,680 | 0 |
| Arun | direct | checked | 1,828,202 | 171,483 | 1,579,708 | 188 | 76,823 | 0 |
| Arun | direct | directional | 1,828,202 | 162,246 | 1,588,277 | 187 | 77,492 | 0 |

The two models are the checked ten-view result and its [directional refinement](directional.md). Every challenged tip pixel on the sheet comparison is a covered source error on both exports. The other view can be behind an observed surface without contradicting it. Zero or negative gaps therefore remain inconclusive.

## Calculation

The [implementation](ray_bounds.py) converts a row vector of two pixel coordinates and one calibrated depth to the other camera using the stored matrix and offset. If the projection at the source estimate is (u, v, q) and changing the depth by one unit adds (a, b, c), the integer search radii about the rounded centre are ceil(T |a| + 1.5) and ceil(T |b| + 1.5). The margin includes half a pixel of rounding and one pixel for the bracketing neighbours. The conservative gap is q − T |c| − max(peer depth) − T. A positive result is required. The [full replay](try_bounds.py) verifies both renders, masks and affine transforms. The [log](checks/bounds.txt) reports the tested, challenged and unknown counts in that order, then joint success for each export. The [tests](../../tests/test_depth_study.py) include a rotated interval where a valid occluder is found only at the opposite end of the segment.

## Could another depth scale fix the profile?

Give the profile an arbitrary nondecreasing function of the decoded pixel value. This includes any positive scale and offset. Keep the sheet front calibration and camera poses fixed. A third view contributes only its silhouette. The profile depth conversion from the fit no longer enters the test.

For example, the saved Orla front pixel (1692, 449) must have a surface at least as near in the left profile as the projection of that pixel. The largest code in the profile strip is -0.792860. Even with both error allowances the converted depth at this code must reach **43.36 mm**. The tip pixel (222, 1453) has the same code. The left rear oblique silhouette places this pixel at most 21.20 mm towards the viewer. Adding the full depth allowance gives an upper limit of **24.10 mm** on the converted value. Another conversion cannot close the 19.27 mm gap. There are 112,867 frontal rays that give an incompatible lower bound for this one tip pixel.

For the lower bound the [test](order_bound.py) projects the whole frontal interval into the profile, as above. For the upper bound it intersects the [epipolar strips](gauge.py) of the other silhouettes. Each strip includes two half pixel diagonals and an antialiasing pixel. It admits the empty space between disconnected pieces. Clipped strips, already impossible intersections and missing lower bounds are separate. A test ray is counted once even when many frontal rays conflict.

The inset test uses frontal and profile pixels farther than one physical tolerance from the valid border and above the same 1.7-span cut as calibration. The entire projected profile strip must also meet that restriction. The two middle columns compare constraints from the main front and rear outlines alone, then add the four horizontal obliques. The full column removes the inset and row cut. All ratios are conflicts over tested profile-tip rays. The last two columns describe the largest inset conflict after adding obliques.

| Person | Maps | Side | Main inset | Ring inset | Full ring | Limiting outline | Gap mm |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Orla | [saved](orla/saved-order.json) | left | 0 / 9,945 | 9,945 / 9,945 | 15,066 / 15,066 | Left rear | 19.27 |
| Orla | [saved](orla/saved-order.json) | right | 0 / 10,165 | 8,832 / 10,165 | 16,227 / 16,227 | Right rear | 13.11 |
| Orla | [direct](orla/direct-order.json) | left | 0 / 10,590 | 10,590 / 10,590 | 15,791 / 15,791 | Left rear | 37.39 |
| Orla | [direct](orla/direct-order.json) | right | 0 / 12,335 | 5,753 / 12,335 | 18,189 / 18,189 | Right rear | 24.74 |
| Arun | [saved](arun/saved-order.json) | left | 0 / 825 | 825 / 825 | 4,358 / 4,358 | Left rear | 32.60 |
| Arun | [saved](arun/saved-order.json) | right | 0 / 4,357 | 4,357 / 4,357 | 9,586 / 9,587 | Right rear | 59.45 |
| Arun | [direct](arun/direct-order.json) | left | 0 / 2,301 | 1,956 / 2,301 | 5,317 / 5,317 | Left rear | 28.35 |
| Arun | [direct](arun/direct-order.json) | right | 0 / 4,234 | 4,234 / 4,234 | 10,028 / 10,028 | Right rear | 32.83 |

These oblique silhouettes add information about a failure that the front and back outlines alone miss. The [region ledger](order.csv) gives counts and exclusions for every window. The full test is particularly sensitive to neck termination. An inconsistency can also result from a bad frontal depth, a pose error, a displaced outline or a change of identity. The result rules out changing only the profile conversion under the stated assumptions. It gives no licence to omit a difficult pixel.

On a [known ellipsoid](control/order.json) the method gives zero conflicts on the original depths and on an order-preserving nonlinear conversion. Reversing the code order gives 30,037 conflicts on the left and 30,032 on the right. The [replay](checks/order.txt) repeats all four comparisons and verifies their hashes.
