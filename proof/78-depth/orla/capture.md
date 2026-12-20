# Orla capture review

[Study](../README.md) · [Sculpt results](README.md) · [Prompt and source receipts](receipts.json) · [Attempt ledger](../attempts.json) · [Camera CSV](calibration.csv) · [Map registration CSV](registration.csv)

Early denotes the saved 75 evidence. Orla’s actual sheet came from study 68 and her maps from 69. Arun’s early colour remains blocked. Diffuse and balanced use the unlit template. Orbit uses the explicit camera instructions. The replacement is orbit. All new sheet requests used one portrait or its recorded exposure correction. Every new map used the reviewed sheet alone.

## Colour and pose

Each row fits all ten colour cells on the same study 75 head. Positive pitch looks down. The light check reads the original pixels. A failed plate can supply a historical silhouette diagnostic only. The prior exception for geometry remains limited to the old, already captured fields. No failed plate received a new map.

The identity check uses 22 iris-normalised front landmarks against the chosen portrait, in model mm. Side and nasal columns are the paired lighting tests in EV. Ring EV is the median across eight neighbouring pairs of the area-weighted median absolute difference in linear-light log luminance. It uses mutually visible points at incidence ≥ 0.5 and 1.5 mm smoothing. Misregistration, beard occlusion, texture and illumination can all change this number. Dashes mark missing or restricted evidence.


| Attempt | Review | ID | ID P95 | Side | Nasal | Ring EV | Fine % | Mid % |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| early | clear | 0.65 | 1.49 | 0.178 | 0.279 | 0.055 | 1.12 | 0.87 |
| steeper | cell 1 uneven side lighting | 0.66 | 1.08 | 0.334 | 0.447 | — | 1.41 | 0.96 |
| diffuse | clear | 0.79 | 1.42 | 0.197 | 0.339 | 0.081 | 1.38 | 0.97 |
| balanced | cell 1 nasal side shadow | 1.63 | 2.96 | 0.178 | 0.669 | — | 1.31 | 0.98 |
| orbit | clear | 0.41 | 1.06 | 0.161 | 0.193 | 0.126 | 1.31 | 0.91 |

Fine and mid are median cell P75 contrast in native luminance between the original and a 1.25 px Gaussian, and between 1.25 and 4 px. Only the eroded head interior contributes. Noise, compression, pigment changes and facial hair also affect these detail indicators. [Photometric overlap](photometry.json) includes the pole pairs.

### Azimuths from the colour cells

Angles follow the requested turn from front toward picture left. The back half is weakly determined by contours and seeded by the requested azimuths. A high thumbnail correlation can reflect a similar silhouette. No detector establishes rear identity.

| Attempt | 0° | 45° | 90° | 135° | 180° | 225° | 270° | 315° |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| early | 0.0 | 33.7 | 90.2 | 138.4 | 180.3 | 219.3 | 265.7 | 328.5 |
| steeper | 0.0 | 35.6 | 90.5 | 138.7 | 180.0 | 220.2 | 260.4 | 324.7 |
| diffuse | 0.0 | 35.1 | 90.7 | 139.8 | 180.5 | 213.7 | 263.8 | 322.3 |
| balanced | 0.0 | 33.6 | 92.2 | 140.7 | 180.1 | 217.9 | 269.8 | 327.2 |
| orbit | 0.0 | 33.2 | 92.3 | 141.9 | 180.3 | 216.2 | 262.6 | 326.2 |


| Attempt | Above | Below | Min step | Max step | Max miss | Max tilt | px/mm | Edge | Most alike | Corr |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| early | 8.4 | -16.5 | 31.5 | 62.9 | 13.5 | 8.0 | 9.6–9.8 | 5 | front / rear | 0.897 |
| steeper | 45.0 | -43.5 | 35.3 | 64.3 | 9.7 | 8.0 | 10.0–10.3 | 4 | left45 / left135 | 0.901 |
| diffuse | 74.8 | -61.6 | 33.2 | 58.5 | 11.3 | 8.0 | 10.0–10.8 | 4 | left45 / left135 | 0.911 |
| balanced | 75.9 | -59.9 | 32.8 | 58.6 | 12.2 | 8.0 | 9.8–11.0 | 4 | left45 / left135 | 0.914 |
| orbit | 71.3 | -59.6 | 33.2 | 63.6 | 11.8 | 7.2 | 9.8–10.4 | 4 | front / rear | 0.911 |

Edge counts cells touching any border, including the cut neck. Every retained cell passed the separate crown and side silhouette test. Max miss is absolute azimuth error. Max tilt is the largest absolute pitch on the level ring. See [all per-cell observations](poses.csv) and [full pose hypotheses](coverage.json) for roll, transferred landmarks, candidate basins, contour error, clipping and angle uncertainty. The profile and rear cameras have no independent facial landmarks.

### Visible surface before requesting maps

Area in mm² uses three fixed barycentric samples per triangle. A sample must have a first hit, be inside the photographed outline and have incidence ≥ 0.5. Each gain counts only the newly covered area. The last two columns give projected native pixels per mm² in the named pole and total support from all views. Fine features smaller than the true image detail may be lost even at high pixel density.

| Attempt | Region | Total | Main | + oblique | + pole | Blind | px/mm² | Seen % |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| early | crown | 24966 | 17572 | 654 | 376 | 6364 | 64.9 | 74.5 |
| early | underside | 12879 | 9461 | 228 | 242 | 2949 | 69.1 | 77.1 |
| steeper | crown | 24966 | 18349 | 655 | 5150 | 812 | 77.2 | 96.7 |
| steeper | underside | 12879 | 9027 | 391 | 2971 | 490 | 76.6 | 96.2 |
| diffuse | crown | 24966 | 17997 | 764 | 6206 | 0 | 83.6 | 100.0 |
| diffuse | underside | 12879 | 9250 | 252 | 2938 | 440 | 86.6 | 96.6 |
| balanced | crown | 24966 | 17497 | 749 | 6721 | 0 | 85.1 | 100.0 |
| balanced | underside | 12879 | 9504 | 192 | 2744 | 439 | 89.4 | 96.6 |
| orbit | crown | 24966 | 18261 | 556 | 6150 | 0 | 81.8 | 100.0 |
| orbit | underside | 12879 | 9110 | 344 | 2988 | 437 | 79.4 | 96.6 |

## How much extra surface has depth support?

The final gauge can differ from the earlier colour-only angle estimate. Here the camera fit starts from the same depth-blind scaffold as the solver. The area reference remains the old exported surface. Three samples per triangle, the final neck cut, view incidence, occlusion and source validity determine whether there is a usable observation. The pole column counts only area newly visible beyond the ring. Its supported subset also has an agreeing depth observation from a second direction. A second direction may corroborate a point at grazing incidence even when it cannot supply a well-sampled patch of its own.

All areas are mm². The last five columns partition the whole region. An agreeing view has at least one match and no contradiction in its peer tests. Partial means an agreeing view and also a disputed view. Disputed includes mixed evidence inside a single view when no view agrees without contradiction. Unknown has no positive or negative peer evidence. Blind requires inference. All measurements concern the exterior. They cannot establish skin shape beneath a beard.

![Coverage and conflicting evidence](reach.jpg)

| Set | Region | Total | Main | + oblique | + pole | Pole supported | Agree | Partial | Disputed | Unknown | Blind |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [saved](saved-reach.json) | crown | 24966 | 16719 | 1119 | 312 | 208 | 3413 | 7006 | 7430 | 300 | 6817 |
| [saved](saved-reach.json) | forehead | 8306 | 6053 | 550 | 312 | 208 | 1115 | 4034 | 1645 | 121 | 1391 |
| [saved](saved-reach.json) | occiput | 16661 | 10665 | 569 | 0 | 0 | 2299 | 2972 | 5785 | 179 | 5426 |
| [saved](saved-reach.json) | underside | 12879 | 9573 | 141 | 286 | 45 | 433 | 5379 | 3957 | 232 | 2879 |
| [saved](saved-reach.json) | chin | 6480 | 4265 | 61 | 147 | 44 | 124 | 3392 | 865 | 93 | 2007 |
| [saved](saved-reach.json) | throat | 6399 | 5308 | 80 | 139 | 1 | 309 | 1987 | 3092 | 139 | 872 |
| [saved](saved-reach.json) | headAndNeck | 154766 | 111007 | 3038 | 1336 | 680 | 15291 | 44927 | 53403 | 1761 | 39385 |
| [direct](direct-reach.json) | crown | 24966 | 16685 | 1209 | 7042 | 344 | 1755 | 3923 | 16252 | 3006 | 31 |
| [direct](direct-reach.json) | forehead | 8306 | 6067 | 657 | 1582 | 25 | 145 | 2086 | 4517 | 1557 | 0 |
| [direct](direct-reach.json) | occiput | 16661 | 10617 | 552 | 5460 | 319 | 1609 | 1836 | 11735 | 1449 | 31 |
| [direct](direct-reach.json) | underside | 12879 | 9562 | 119 | 2755 | 39 | 83 | 2011 | 8751 | 1592 | 443 |
| [direct](direct-reach.json) | chin | 6480 | 4259 | 46 | 1733 | 21 | 22 | 654 | 4773 | 589 | 443 |
| [direct](direct-reach.json) | throat | 6399 | 5303 | 74 | 1022 | 18 | 61 | 1357 | 3978 | 1003 | 0 |
| [direct](direct-reach.json) | headAndNeck | 154766 | 110875 | 3060 | 10722 | 411 | 13445 | 24326 | 81836 | 5049 | 30110 |
| [wide](wide-reach.json) | crown | 24966 | 16685 | 1209 | 7042 | 397 | 1984 | 7001 | 15745 | 206 | 31 |
| [wide](wide-reach.json) | forehead | 8306 | 6067 | 657 | 1582 | 397 | 956 | 3032 | 4318 | 0 | 0 |
| [wide](wide-reach.json) | occiput | 16661 | 10617 | 552 | 5460 | 0 | 1028 | 3969 | 11427 | 206 | 31 |
| [wide](wide-reach.json) | underside | 12879 | 9562 | 119 | 2755 | 109 | 175 | 494 | 10704 | 1064 | 443 |
| [wide](wide-reach.json) | chin | 6480 | 4259 | 46 | 1733 | 30 | 30 | 24 | 5618 | 365 | 443 |
| [wide](wide-reach.json) | throat | 6399 | 5303 | 74 | 1022 | 79 | 145 | 470 | 5086 | 699 | 0 |
| [wide](wide-reach.json) | headAndNeck | 154766 | 110875 | 3060 | 10722 | 578 | 7613 | 31180 | 83984 | 1879 | 30110 |

## From pixels to rays

Each fit uses a fixed rigid camera and a positive affine depth conversion per view. The camera reports store the full rotation, scale, offsets, pole search alternatives and support hashes. The native fields record the rescaled camera at exact pixel centres. Held errors below are in mm against the prior on disjoint calibration samples. A good prior fit does not prove that the camera or the real surface is correct.

Rim columns give whole silhouette intersection over union in percent, then symmetric outer-contour P95 distance in native pixels. The three interior checks measure displacement of edge energy. Each entry gives resolved / attempted, then median and P95 displacement in native pixels. Read those distances together with the unresolved counts. Ambiguous templates carry no claim of alignment. No offset enters a fit or changes the scoring rays. The last columns compare the normal map to depth slopes in degrees at two radii.

### Direct evidence

[Whole-camera calibration](direct/cameras.json) · [Per-tile offsets](direct-fields.json) · [Cross-view support](direct-support.json)

| View | Yaw | Pitch | Roll | px/mm | Z scale | Z bias | r | Held | Held P95 | Agree % | Conflict % | Mixed % | Unknown % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Front | 0.0 | 0.0 | 0.0 | 9.84 | 214.80 | 211.02 | 0.978 | 1.82 | 6.74 | 22.4 | 25.0 | 49.3 | 3.3 |
| Left | -88.1 | -0.5 | -0.8 | 9.74 | 131.24 | 155.68 | 0.740 | 4.60 | 17.43 | 14.5 | 42.5 | 21.4 | 21.5 |
| Rear | 180.2 | -0.9 | -0.1 | 9.78 | 146.56 | 188.59 | 0.946 | 2.35 | 11.48 | 12.6 | 39.9 | 37.4 | 10.1 |
| Right | 80.5 | -0.2 | 0.4 | 9.83 | 161.75 | 174.55 | 0.845 | 3.94 | 14.03 | 14.9 | 37.8 | 27.4 | 20.0 |
| Left oblique | -32.3 | 1.9 | -0.7 | 9.68 | 202.86 | 209.27 | 0.986 | 2.02 | 7.35 | 21.5 | 29.4 | 40.9 | 8.2 |
| Left rear | -139.9 | -0.7 | -1.4 | 9.64 | 221.86 | 236.56 | 0.893 | 6.22 | 17.44 | 21.1 | 39.3 | 24.5 | 15.1 |
| Right rear | 141.0 | -3.8 | -0.4 | 9.64 | 195.93 | 213.28 | 0.842 | 7.47 | 17.78 | 15.4 | 38.5 | 25.5 | 20.6 |
| Right oblique | 32.7 | 2.0 | 0.2 | 9.70 | 230.28 | 212.53 | 0.973 | 2.75 | 9.55 | 21.5 | 30.4 | 36.5 | 11.6 |
| Crown | -0.3 | 58.0 | 0.9 | 9.91 | 176.87 | 169.17 | 0.928 | 5.49 | 16.32 | 15.2 | 30.4 | 20.9 | 33.5 |
| Under jaw | -1.0 | -60.0 | -1.7 | 10.04 | 240.83 | 238.62 | 0.956 | 2.31 | 19.69 | 12.4 | 28.0 | 35.5 | 24.1 |


| View | Rim Z | Rim N | RGB to Z | RGB to N | Z to N | 0.4 mm | 1.6 mm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Front | 99.89 / 1.0 | 99.82 / 1.0 | 29/187   2.0 · 19.5 | 108/187   0.0 · 1.8 | 34/187   2.5 · 30.6 | 15.3 | 9.2 |
| Left | 99.90 / 1.4 | 99.88 / 1.0 | 17/244   2.2 · 3.3 | 91/244   0.0 · 2.9 | 27/244   2.2 · 4.4 | 21.0 | 18.3 |
| Rear | 99.87 / 1.0 | 99.81 / 1.0 | 0/184   — · — | 104/184   0.0 · 0.0 | 0/184   — · — | 17.8 | 14.0 |
| Right | 99.84 / 2.2 | 99.89 / 1.0 | 17/239   2.2 · 7.5 | 112/239   0.0 · 1.0 | 26/239   1.7 · 4.9 | 18.5 | 13.8 |
| Left oblique | 99.83 / 2.0 | 99.81 / 1.4 | 11/214   6.1 · 17.3 | 97/214   0.0 · 1.4 | 13/214   5.1 · 22.6 | 15.8 | 9.7 |
| Left rear | 99.84 / 1.4 | 99.78 / 2.0 | 12/223   2.2 · 5.2 | 109/223   0.0 · 1.0 | 18/223   1.0 · 2.3 | 18.9 | 12.2 |
| Right rear | 99.86 / 2.0 | 99.79 / 4.1 | 17/227   1.4 · 3.2 | 143/227   0.0 · 1.0 | 18/227   2.2 · 6.3 | 19.0 | 14.5 |
| Right oblique | 99.84 / 2.0 | 99.83 / 2.0 | 11/210   3.0 · 19.5 | 96/210   0.0 · 1.0 | 13/210   2.0 · 8.5 | 16.7 | 10.0 |
| Crown | 99.82 / 2.0 | 99.84 / 1.4 | 3/147   28.6 · 39.1 | 56/147   0.0 · 0.0 | 3/147   3.2 · 6.7 | 19.1 | 17.1 |
| Under jaw | 99.83 / 2.0 | 99.86 / 1.4 | 9/165   1.0 · 3.9 | 70/165   0.0 · 1.2 | 9/165   2.2 · 4.4 | 17.4 | 13.0 |

### Saved evidence

[Whole-camera calibration](cameras.json) · [Per-tile offsets](saved-fields.json) · [Cross-view support](saved-support.json)

| View | Yaw | Pitch | Roll | px/mm | Z scale | Z bias | r | Held | Held P95 | Agree % | Conflict % | Mixed % | Unknown % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Front | 0.0 | 0.0 | 0.0 | 9.75 | 223.37 | 227.93 | 0.975 | 1.50 | 8.23 | 69.9 | 11.9 | 13.9 | 4.3 |
| Left | -87.9 | -0.8 | -0.6 | 9.65 | 163.51 | 180.28 | 0.808 | 3.67 | 14.32 | 20.3 | 38.0 | 20.8 | 20.9 |
| Rear | 180.9 | -0.3 | 0.2 | 9.64 | 193.60 | 215.64 | 0.971 | 2.21 | 8.70 | 20.6 | 39.6 | 31.4 | 8.4 |
| Right | 82.4 | -0.2 | 0.1 | 9.72 | 224.06 | 226.97 | 0.889 | 3.40 | 12.45 | 16.4 | 39.7 | 23.3 | 20.6 |
| Portrait | 0.0 | 0.0 | 0.0 | 7.92 | 157.91 | 183.49 | 0.957 | 2.52 | 10.47 | 43.0 | 22.3 | 19.8 | 15.0 |
| Left oblique | -32.5 | 1.5 | -0.7 | 9.58 | 229.65 | 237.33 | 0.987 | 2.22 | 6.36 | 34.1 | 17.3 | 42.0 | 6.6 |
| Left rear | -136.1 | -0.2 | -1.1 | 9.54 | 296.48 | 299.61 | 0.953 | 3.87 | 13.75 | 30.6 | 24.9 | 21.8 | 22.7 |
| Right rear | 136.8 | -2.0 | -0.6 | 9.38 | 243.77 | 253.12 | 0.920 | 5.81 | 12.82 | 18.5 | 34.3 | 26.0 | 21.2 |
| Right oblique | 29.3 | -0.6 | 0.2 | 9.83 | 230.23 | 234.29 | 0.983 | 2.11 | 6.76 | 38.7 | 14.1 | 46.3 | 0.8 |
| Crown | 0.2 | 8.9 | 0.5 | 9.65 | 235.95 | 236.29 | 0.976 | 3.14 | 6.90 | 30.9 | 32.3 | 21.7 | 15.1 |
| Under jaw | -0.6 | -16.2 | -0.3 | 9.57 | 234.80 | 229.46 | 0.970 | 3.11 | 12.98 | 37.5 | 11.1 | 31.6 | 19.8 |


| View | Rim Z | Rim N | RGB to Z | RGB to N | Z to N | 0.4 mm | 1.6 mm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Front | 99.88 / 1.0 | 99.79 / 1.0 | 22/181   2.0 · 24.5 | 77/181   0.0 · 5.2 | 30/181   2.9 · 16.7 | 16.0 | 9.6 |
| Left | 99.88 / 1.4 | 99.85 / 1.4 | 19/239   2.2 · 6.1 | 53/239   1.0 · 3.2 | 29/239   3.0 · 7.3 | 20.3 | 16.4 |
| Rear | 99.87 / 1.0 | 99.79 / 1.4 | 0/183   — · — | 49/183   0.0 · 0.0 | 0/183   — · — | 17.2 | 12.3 |
| Right | 99.85 / 2.0 | 99.88 / 1.4 | 22/237   2.2 · 42.8 | 78/237   0.0 · 3.0 | 24/237   1.4 · 4.2 | 19.5 | 12.3 |
| Portrait | 99.74 / 1.4 | 99.00 / 2.8 | 20/109   3.2 · 9.6 | 85/109   1.4 · 2.2 | 24/109   1.4 · 8.1 | 15.7 | 13.6 |
| Left oblique | 99.74 / 4.1 | 99.74 / 2.0 | 7/205   4.1 · 30.3 | 45/205   1.0 · 5.3 | 9/205   5.4 · 10.5 | 17.6 | 10.2 |
| Left rear | 99.82 / 3.0 | 99.76 / 2.0 | 11/222   2.2 · 5.5 | 65/222   0.0 · 2.0 | 17/222   2.0 · 4.2 | 19.2 | 11.8 |
| Right rear | 99.83 / 2.8 | 99.80 / 2.0 | 17/220   2.2 · 5.8 | 90/220   0.0 · 2.6 | 18/220   2.2 · 8.2 | 18.0 | 11.1 |
| Right oblique | 99.82 / 2.2 | 99.79 / 2.0 | 7/198   2.2 · 17.6 | 50/198   1.0 · 4.2 | 16/198   5.6 · 11.8 | 16.8 | 9.3 |
| Crown | 99.83 / 2.0 | 99.82 / 1.4 | 18/177   2.0 · 33.1 | 68/177   1.0 · 2.2 | 26/177   2.8 · 18.0 | 15.9 | 9.7 |
| Under jaw | 99.89 / 1.0 | 99.82 / 2.0 | 14/171   2.2 · 15.3 | 54/171   1.0 · 2.8 | 25/171   5.4 · 37.8 | 16.3 | 11.2 |

### Wide evidence

[Whole-camera calibration](wide/cameras.json) · [Per-tile offsets](wide-fields.json) · [Cross-view support](wide-support.json)

| View | Yaw | Pitch | Roll | px/mm | Z scale | Z bias | r | Held | Held P95 | Agree % | Conflict % | Mixed % | Unknown % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Front | 0.0 | 0.0 | 0.0 | 9.84 | 65.29 | 143.08 | 0.970 | 3.22 | 6.48 | 23.4 | 23.5 | 51.5 | 1.7 |
| Left | -88.1 | -0.5 | -0.8 | 9.74 | 41.91 | 103.72 | 0.723 | 4.83 | 17.92 | 13.7 | 40.1 | 22.5 | 23.8 |
| Rear | 180.2 | -0.9 | -0.1 | 9.78 | 52.48 | 129.47 | 0.970 | 1.56 | 7.08 | 19.0 | 29.5 | 43.0 | 8.5 |
| Right | 80.5 | -0.2 | 0.4 | 9.83 | 51.36 | 109.29 | 0.841 | 3.38 | 16.69 | 13.6 | 31.0 | 38.1 | 17.3 |
| Left oblique | -32.3 | 1.9 | -0.7 | 9.68 | 64.80 | 136.15 | 0.947 | 4.67 | 12.47 | 19.0 | 29.4 | 38.5 | 13.2 |
| Left rear | -139.9 | -0.7 | -1.4 | 9.64 | 95.75 | 181.00 | 0.937 | 3.37 | 15.81 | 28.3 | 36.2 | 25.4 | 10.1 |
| Right rear | 141.0 | -3.8 | -0.4 | 9.64 | 82.44 | 168.41 | 0.919 | 4.35 | 13.66 | 20.8 | 30.3 | 34.9 | 14.0 |
| Right oblique | 32.7 | 2.0 | 0.2 | 9.70 | 66.39 | 132.85 | 0.944 | 4.88 | 11.84 | 20.2 | 22.0 | 44.9 | 12.9 |
| Crown | -0.3 | 58.0 | 0.9 | 9.91 | 70.46 | 130.70 | 0.957 | 1.72 | 13.86 | 8.4 | 37.2 | 49.5 | 4.9 |
| Under jaw | -1.0 | -60.0 | -1.7 | 10.04 | 86.39 | 165.35 | 0.959 | 2.97 | 20.30 | 11.5 | 24.3 | 35.3 | 28.9 |


| View | Rim Z | Rim N | RGB to Z | RGB to N | Z to N | 0.4 mm | 1.6 mm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Front | 99.87 / 1.0 | 99.82 / 1.0 | 31/187   2.2 · 16.6 | 108/187   0.0 · 1.8 | 42/187   3.8 · 26.8 | 11.0 | 9.9 |
| Left | 99.85 / 2.0 | 99.88 / 1.0 | 23/244   2.2 · 4.0 | 91/244   0.0 · 2.9 | 29/244   2.0 · 7.8 | 14.9 | 14.8 |
| Rear | 99.88 / 1.0 | 99.81 / 1.0 | 0/184   — · — | 104/184   0.0 · 0.0 | 1/184   39.8 · 39.8 | 11.9 | 10.4 |
| Right | 99.80 / 4.1 | 99.89 / 1.0 | 18/239   2.5 · 4.3 | 112/239   0.0 · 1.0 | 27/239   2.2 · 8.0 | 11.7 | 10.5 |
| Left oblique | 99.72 / 3.6 | 99.81 / 1.4 | 11/214   3.6 · 8.2 | 97/214   0.0 · 1.4 | 20/214   3.9 · 21.6 | 11.2 | 9.6 |
| Left rear | 99.74 / 5.0 | 99.78 / 2.0 | 13/223   2.2 · 3.1 | 109/223   0.0 · 1.0 | 18/223   1.2 · 4.3 | 12.8 | 10.9 |
| Right rear | 99.84 / 1.4 | 99.79 / 4.1 | 16/227   1.4 · 2.7 | 143/227   0.0 · 1.0 | 22/227   1.4 · 9.0 | 11.1 | 10.0 |
| Right oblique | 99.81 / 2.2 | 99.83 / 2.0 | 22/210   2.1 · 18.3 | 96/210   0.0 · 1.0 | 22/210   1.2 · 31.4 | 11.2 | 10.0 |
| Crown | 99.79 / 2.2 | 99.84 / 1.4 | 2/147   29.4 · 30.0 | 56/147   0.0 · 0.0 | 3/147   2.0 · 6.6 | 10.0 | 9.2 |
| Under jaw | 99.79 / 2.2 | 99.86 / 1.4 | 19/165   2.0 · 7.4 | 70/165   0.0 · 1.2 | 26/165   2.0 · 9.7 | 12.3 | 11.4 |

### All sheet assignments

Each line uses the ten tiles only. The rim and slope figures are medians across cells. Interior percentages pool resolved and attempted matches. Some rows reuse exactly the same images with different camera calibration or supplementary evidence. See [the source assignments](receipts.json).

| Target | Z IoU % | N IoU % | RGB–Z % | RGB–N % | Z–N % | 0.4 mm ° | 1.6 mm ° |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [alternative](alternative-fields.json) | 99.84 | 99.83 | 6.4 | 48.9 | 8.1 | 18.0 | 13.5 |
| [direct](direct-fields.json) | 99.84 | 99.83 | 6.2 | 48.3 | 7.9 | 18.1 | 13.4 |
| [repeat](repeat-fields.json) | 99.83 | 99.83 | 5.5 | 48.9 | 8.3 | 17.8 | 12.6 |
| [same](same-fields.json) | 99.85 | 99.79 | 7.3 | 30.9 | 10.3 | 16.4 | 11.3 |
| [saved](saved-fields.json) | 99.84 | 99.79 | 6.7 | 30.9 | 9.5 | 17.4 | 11.1 |
| [solo](solo-fields.json) | 99.84 | 99.79 | 6.5 | 30.5 | 9.2 | 17.5 | 11.1 |
| [wide](wide-fields.json) | 99.80 | 99.83 | 7.6 | 48.3 | 10.3 | 11.4 | 10.2 |
| [wide-repeat](wide-repeat-fields.json) | 99.78 | 99.83 | 7.4 | 48.3 | 10.0 | 11.9 | 10.7 |

