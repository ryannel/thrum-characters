# Arun capture review

[Study](../README.md) · [Sculpt results](README.md) · [Prompt and source receipts](receipts.json) · [Attempt ledger](../attempts.json) · [Camera CSV](calibration.csv) · [Map registration CSV](registration.csv)

Early denotes the saved 75 evidence. Orla’s actual sheet came from study 68 and her maps from 69. Arun’s early colour remains blocked. Diffuse and balanced use the unlit template. Orbit uses the explicit camera instructions. The replacement is balanced. All new sheet requests used one portrait or its recorded exposure correction. Every new map used the reviewed sheet alone.

## Colour and pose

Each row fits all ten colour cells on the same study 75 head. Positive pitch looks down. The light check reads the original pixels. A failed plate can supply a historical silhouette diagnostic only. The prior exception for geometry remains limited to the old, already captured fields. No failed plate received a new map.

The identity check uses 22 iris-normalised front landmarks against the chosen portrait, in model mm. Side and nasal columns are the paired lighting tests in EV. Ring EV is the median across eight neighbouring pairs of the area-weighted median absolute difference in linear-light log luminance. It uses mutually visible points at incidence ≥ 0.5 and 1.5 mm smoothing. Misregistration, beard occlusion, texture and illumination can all change this number. Dashes mark missing or restricted evidence.


| Attempt | Review | ID | ID P95 | Side | Nasal | Ring EV | Fine % | Mid % |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| early | cell 1 nasal side shadow, nasal wing shadow, uneven side lighting | 0.37 | 1.45 | 0.441 | 0.885 | — | 4.48 | 2.36 |
| diffuse | cell 1 nasal side shadow, nasal wing shadow | 0.66 | 1.33 | 0.329 | 0.834 | — | 4.61 | 2.40 |
| tent | cell 1 nasal side shadow, nasal wing shadow, uneven side lighting, cell 8 uneven scalp lighting | 0.37 | 1.16 | 0.365 | 1.220 | — | 5.10 | 2.69 |
| balanced | clear | 0.73 | 1.36 | 0.047 | 0.000 | 0.424 | 4.97 | 2.77 |
| flat | cell 1 nasal side shadow | 1.20 | 2.76 | 0.268 | 0.574 | — | 4.32 | 2.33 |
| metered | cell 8 uneven scalp lighting | 0.74 | 1.38 | 0.071 | 0.000 | — | 5.29 | 2.85 |
| orbit | cell 1 nasal side shadow | 0.31 | 1.13 | 0.267 | 0.529 | — | 4.61 | 2.48 |

Fine and mid are median cell P75 contrast in native luminance between the original and a 1.25 px Gaussian, and between 1.25 and 4 px. Only the eroded head interior contributes. Noise, compression, pigment changes and facial hair also affect these detail indicators. [Photometric overlap](photometry.json) includes the pole pairs.

### Azimuths from the colour cells

Angles follow the requested turn from front toward picture left. The back half is weakly determined by contours and seeded by the requested azimuths. A high thumbnail correlation can reflect a similar silhouette. No detector establishes rear identity.

| Attempt | 0° | 45° | 90° | 135° | 180° | 225° | 270° | 315° |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| early | 0.0 | 24.3 | 89.1 | 134.2 | 179.4 | 224.1 | 266.9 | 333.0 |
| diffuse | 0.0 | 34.5 | 89.4 | 135.6 | 179.8 | 222.9 | 266.7 | 325.9 |
| tent | 0.0 | 32.8 | 89.9 | 135.8 | 179.8 | 222.5 | 265.3 | 327.4 |
| balanced | 0.0 | 28.6 | 97.1 | 135.7 | 179.5 | 221.7 | 271.4 | 327.9 |
| flat | 0.0 | 29.9 | 90.0 | 134.7 | 179.4 | 222.8 | 263.7 | 332.4 |
| metered | 0.0 | 34.4 | 89.2 | 135.8 | 179.7 | 221.7 | 269.1 | 324.1 |
| orbit | 0.0 | 33.4 | 89.2 | 134.7 | 179.8 | 223.4 | 268.8 | 335.9 |


| Attempt | Above | Below | Min step | Max step | Max miss | Max tilt | px/mm | Edge | Most alike | Corr |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| early | 20.3 | -23.9 | 24.3 | 66.2 | 20.7 | 3.4 | 8.3–8.5 | 4 | front / left45 | 0.888 |
| diffuse | 73.1 | -59.1 | 34.1 | 59.2 | 10.9 | 2.8 | 8.3–9.4 | 2 | right135 / right45 | 0.850 |
| tent | 79.1 | -57.7 | 32.6 | 62.1 | 12.4 | 7.6 | 8.2–9.2 | 2 | front / rear | 0.858 |
| balanced | 74.3 | -59.7 | 28.6 | 68.5 | 16.4 | 8.0 | 8.7–9.9 | 2 | front / rear | 0.856 |
| flat | 84.4 | -60.9 | 27.6 | 68.7 | 17.4 | 5.9 | 8.7–9.4 | 2 | front / rear | 0.874 |
| metered | 74.6 | -58.1 | 34.4 | 55.0 | 10.7 | 3.1 | 8.2–8.9 | 2 | front / rear | 0.858 |
| orbit | 75.9 | -59.4 | 24.1 | 67.1 | 20.9 | 2.8 | 8.4–9.2 | 2 | front / rear | 0.872 |

Edge counts cells touching any border, including the cut neck. Every retained cell passed the separate crown and side silhouette test. Max miss is absolute azimuth error. Max tilt is the largest absolute pitch on the level ring. See [all per-cell observations](poses.csv) and [full pose hypotheses](coverage.json) for roll, transferred landmarks, candidate basins, contour error, clipping and angle uncertainty. The profile and rear cameras have no independent facial landmarks.

### Visible surface before requesting maps

Area in mm² uses three fixed barycentric samples per triangle. A sample must have a first hit, be inside the photographed outline and have incidence ≥ 0.5. Each gain counts only the newly covered area. The last two columns give projected native pixels per mm² in the named pole and total support from all views. Fine features smaller than the true image detail may be lost even at high pixel density.

| Attempt | Region | Total | Main | + oblique | + pole | Blind | px/mm² | Seen % |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| early | crown | 25999 | 17481 | 461 | 1808 | 6248 | 52.5 | 76.0 |
| early | underside | 12533 | 9871 | 512 | 1760 | 390 | 51.0 | 96.9 |
| diffuse | crown | 25999 | 17283 | 585 | 8131 | 0 | 68.9 | 100.0 |
| diffuse | underside | 12533 | 9816 | 767 | 1522 | 428 | 65.4 | 96.6 |
| tent | crown | 25999 | 18141 | 489 | 7370 | 0 | 66.6 | 100.0 |
| tent | underside | 12533 | 9470 | 909 | 1731 | 424 | 62.0 | 96.6 |
| balanced | crown | 25999 | 18022 | 288 | 7689 | 0 | 77.7 | 100.0 |
| balanced | underside | 12533 | 9630 | 788 | 1685 | 430 | 71.2 | 96.6 |
| flat | crown | 25999 | 17931 | 488 | 7580 | 0 | 69.2 | 100.0 |
| flat | underside | 12533 | 9565 | 675 | 1860 | 433 | 62.9 | 96.5 |
| metered | crown | 25999 | 16925 | 596 | 8478 | 0 | 62.9 | 100.0 |
| metered | underside | 12533 | 10114 | 642 | 1352 | 425 | 58.2 | 96.6 |
| orbit | crown | 25999 | 16786 | 585 | 8627 | 0 | 66.7 | 100.0 |
| orbit | underside | 12533 | 10228 | 303 | 1573 | 429 | 60.1 | 96.6 |

## How much extra surface has depth support?

The final gauge can differ from the earlier colour-only angle estimate. Here the camera fit starts from the same depth-blind scaffold as the solver. The area reference remains the old exported surface. Three samples per triangle, the final neck cut, view incidence, occlusion and source validity determine whether there is a usable observation. The pole column counts only area newly visible beyond the ring. Its supported subset also has an agreeing depth observation from a second direction. A second direction may corroborate a point at grazing incidence even when it cannot supply a well-sampled patch of its own.

All areas are mm². The last five columns partition the whole region. An agreeing view has at least one match and no contradiction in its peer tests. Partial means an agreeing view and also a disputed view. Disputed includes mixed evidence inside a single view when no view agrees without contradiction. Unknown has no positive or negative peer evidence. Blind requires inference. All measurements concern the exterior. They cannot establish skin shape beneath a beard.

![Coverage and conflicting evidence](reach.jpg)

| Set | Region | Total | Main | + oblique | + pole | Pole supported | Agree | Partial | Disputed | Unknown | Blind |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [saved](saved-reach.json) | crown | 25999 | 16613 | 1009 | 2060 | 0 | 1238 | 5298 | 13136 | 9 | 6316 |
| [saved](saved-reach.json) | forehead | 7178 | 5019 | 691 | 1468 | 0 | 148 | 3544 | 3485 | 0 | 0 |
| [saved](saved-reach.json) | occiput | 18822 | 11594 | 318 | 592 | 0 | 1090 | 1754 | 9651 | 9 | 6316 |
| [saved](saved-reach.json) | underside | 12533 | 10137 | 234 | 1758 | 43 | 70 | 2970 | 7410 | 1680 | 404 |
| [saved](saved-reach.json) | chin | 7618 | 5643 | 59 | 1513 | 43 | 65 | 2672 | 3042 | 1436 | 403 |
| [saved](saved-reach.json) | throat | 4915 | 4494 | 176 | 244 | 0 | 4 | 298 | 4367 | 244 | 1 |
| [saved](saved-reach.json) | headAndNeck | 172341 | 121144 | 3671 | 4830 | 467 | 12730 | 43415 | 70808 | 2693 | 42696 |
| [direct](direct-reach.json) | crown | 25999 | 16782 | 842 | 8339 | 414 | 2039 | 5190 | 15616 | 3118 | 36 |
| [direct](direct-reach.json) | forehead | 7178 | 5078 | 513 | 1586 | 32 | 32 | 1795 | 3797 | 1554 | 0 |
| [direct](direct-reach.json) | occiput | 18822 | 11703 | 329 | 6753 | 382 | 2007 | 3395 | 11819 | 1565 | 36 |
| [direct](direct-reach.json) | underside | 12533 | 10256 | 258 | 1597 | 18 | 50 | 2068 | 8547 | 1444 | 423 |
| [direct](direct-reach.json) | chin | 7618 | 5641 | 111 | 1443 | 18 | 19 | 1673 | 4213 | 1290 | 423 |
| [direct](direct-reach.json) | throat | 4915 | 4615 | 146 | 154 | 0 | 31 | 396 | 4334 | 154 | 0 |
| [direct](direct-reach.json) | headAndNeck | 172341 | 121948 | 3764 | 10929 | 690 | 12786 | 40027 | 78413 | 5415 | 35700 |
| [wide](wide-reach.json) | crown | 25999 | 16782 | 842 | 8339 | 1598 | 2874 | 5207 | 17317 | 566 | 36 |
| [wide](wide-reach.json) | forehead | 7178 | 5078 | 513 | 1586 | 648 | 1396 | 2889 | 2848 | 45 | 0 |
| [wide](wide-reach.json) | occiput | 18822 | 11703 | 329 | 6753 | 951 | 1478 | 2318 | 14469 | 521 | 36 |
| [wide](wide-reach.json) | underside | 12533 | 10257 | 256 | 1597 | 9 | 9 | 119 | 10406 | 1576 | 423 |
| [wide](wide-reach.json) | chin | 7618 | 5641 | 111 | 1443 | 9 | 9 | 119 | 5645 | 1422 | 423 |
| [wide](wide-reach.json) | throat | 4915 | 4616 | 145 | 154 | 0 | 0 | 0 | 4761 | 154 | 0 |
| [wide](wide-reach.json) | headAndNeck | 172341 | 121950 | 3762 | 10929 | 1830 | 10430 | 35702 | 87764 | 2745 | 35700 |

## From pixels to rays

Each fit uses a fixed rigid camera and a positive affine depth conversion per view. The camera reports store the full rotation, scale, offsets, pole search alternatives and support hashes. The native fields record the rescaled camera at exact pixel centres. Held errors below are in mm against the prior on disjoint calibration samples. A good prior fit does not prove that the camera or the real surface is correct.

Rim columns give whole silhouette intersection over union in percent, then symmetric outer-contour P95 distance in native pixels. The three interior checks measure displacement of edge energy. Each entry gives resolved / attempted, then median and P95 displacement in native pixels. Read those distances together with the unresolved counts. Ambiguous templates carry no claim of alignment. No offset enters a fit or changes the scoring rays. The last columns compare the normal map to depth slopes in degrees at two radii.

### Direct evidence

[Whole-camera calibration](direct/cameras.json) · [Per-tile offsets](direct-fields.json) · [Cross-view support](direct-support.json)

| View | Yaw | Pitch | Roll | px/mm | Z scale | Z bias | r | Held | Held P95 | Agree % | Conflict % | Mixed % | Unknown % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Front | 0.0 | 0.0 | 0.0 | 8.82 | 230.44 | 224.17 | 0.990 | 2.32 | 6.75 | 19.5 | 20.6 | 56.9 | 3.1 |
| Left | -89.4 | 0.3 | -2.2 | 8.97 | 137.63 | 169.42 | 0.757 | 4.23 | 13.81 | 14.8 | 48.2 | 20.7 | 16.3 |
| Rear | 181.4 | 3.1 | 0.7 | 8.93 | 196.92 | 231.69 | 0.971 | 1.36 | 6.01 | 33.2 | 35.4 | 24.4 | 7.0 |
| Right | 85.5 | -1.0 | 0.7 | 8.98 | 204.09 | 211.65 | 0.857 | 3.39 | 12.32 | 18.7 | 38.9 | 29.7 | 12.8 |
| Left oblique | -28.7 | 0.3 | -3.2 | 8.80 | 227.06 | 235.98 | 0.983 | 2.59 | 7.33 | 16.1 | 29.6 | 49.0 | 5.3 |
| Left rear | -137.3 | 3.3 | 0.3 | 8.67 | 279.47 | 295.90 | 0.918 | 3.94 | 15.64 | 32.6 | 32.7 | 15.2 | 19.5 |
| Right rear | 122.8 | -1.2 | -0.7 | 8.32 | 259.50 | 267.37 | 0.871 | 4.10 | 15.64 | 24.0 | 34.0 | 28.5 | 13.5 |
| Right oblique | 30.9 | -0.7 | -1.0 | 8.74 | 293.60 | 254.87 | 0.981 | 2.65 | 7.78 | 23.8 | 25.3 | 44.0 | 6.9 |
| Crown | 5.1 | 58.5 | -5.4 | 9.68 | 182.02 | 149.07 | 0.908 | 5.67 | 20.53 | 15.5 | 27.3 | 27.6 | 29.5 |
| Under jaw | -1.1 | -57.6 | -0.3 | 9.83 | 200.87 | 202.97 | 0.901 | 3.96 | 27.16 | 18.6 | 14.7 | 17.9 | 48.7 |


| View | Rim Z | Rim N | RGB to Z | RGB to N | Z to N | 0.4 mm | 1.6 mm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Front | 99.75 / 2.0 | 99.66 / 3.0 | 18/235   2.2 · 8.1 | 108/235   0.0 · 1.3 | 50/235   2.2 · 19.1 | 20.7 | 13.8 |
| Left | 99.71 / 2.2 | 99.65 / 3.2 | 12/258   3.6 · 7.0 | 160/258   0.0 · 1.4 | 35/258   2.0 · 28.9 | 23.8 | 20.0 |
| Rear | 99.72 / 2.0 | 99.68 / 2.2 | 1/199   2.2 · 2.2 | 135/199   0.0 · 0.0 | 0/199   — · — | 19.4 | 13.5 |
| Right | 99.70 / 2.2 | 99.63 / 3.6 | 13/254   3.2 · 17.4 | 147/254   0.0 · 1.4 | 34/254   2.2 · 5.2 | 20.8 | 14.5 |
| Left oblique | 99.71 / 2.0 | 99.61 / 3.0 | 12/259   3.4 · 34.9 | 143/259   0.0 · 1.4 | 29/259   3.2 · 32.7 | 20.7 | 14.3 |
| Left rear | 99.68 / 2.8 | 99.57 / 3.6 | 14/240   2.0 · 4.1 | 147/240   0.0 · 1.3 | 20/240   1.8 · 5.5 | 20.9 | 13.8 |
| Right rear | 99.66 / 2.2 | 99.56 / 3.2 | 7/264   2.0 · 4.1 | 205/264   0.0 · 1.0 | 23/264   1.4 · 8.7 | 18.7 | 12.0 |
| Right oblique | 99.70 / 3.6 | 99.64 / 4.1 | 9/264   5.4 · 34.9 | 124/264   0.0 · 2.0 | 44/264   2.6 · 21.1 | 22.4 | 14.6 |
| Crown | 99.33 / 5.0 | 99.16 / 5.0 | 10/167   2.5 · 5.9 | 66/167   0.0 · 1.0 | 5/167   2.2 · 25.1 | 20.4 | 17.3 |
| Under jaw | 99.79 / 2.0 | 99.77 / 1.4 | 28/172   1.0 · 4.0 | 63/172   1.0 · 4.9 | 46/172   2.2 · 7.1 | 25.7 | 19.8 |

### Saved evidence

[Whole-camera calibration](cameras.json) · [Per-tile offsets](saved-fields.json) · [Cross-view support](saved-support.json)

| View | Yaw | Pitch | Roll | px/mm | Z scale | Z bias | r | Held | Held P95 | Agree % | Conflict % | Mixed % | Unknown % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Front | 0.0 | 0.0 | 0.0 | 8.32 | 225.06 | 220.07 | 0.982 | 2.25 | 10.21 | 47.7 | 12.9 | 27.7 | 11.7 |
| Left | -90.4 | -0.9 | -1.7 | 8.52 | 99.86 | 137.75 | 0.562 | 6.01 | 17.44 | 10.7 | 57.3 | 16.5 | 15.5 |
| Rear | 181.1 | 4.7 | 0.1 | 8.41 | 154.68 | 187.61 | 0.961 | 1.74 | 9.11 | 31.7 | 33.3 | 19.0 | 15.9 |
| Right | 86.0 | -0.8 | 0.3 | 8.63 | 134.03 | 157.39 | 0.679 | 3.97 | 15.82 | 13.8 | 47.9 | 25.5 | 12.8 |
| Portrait | 0.0 | 0.0 | 0.0 | 6.45 | 159.56 | 182.21 | 0.936 | 4.05 | 21.74 | 23.3 | 22.4 | 22.6 | 31.7 |
| Left oblique | -24.3 | 1.7 | -3.2 | 8.29 | 202.06 | 210.04 | 0.969 | 3.57 | 9.64 | 23.3 | 32.0 | 42.7 | 2.0 |
| Left rear | -134.5 | 1.3 | 1.0 | 8.26 | 190.20 | 211.61 | 0.863 | 6.61 | 16.97 | 20.2 | 36.2 | 20.9 | 22.7 |
| Right rear | 128.8 | 1.9 | 0.5 | 8.40 | 230.39 | 231.50 | 0.916 | 5.09 | 14.69 | 28.7 | 30.6 | 24.7 | 15.9 |
| Right oblique | 25.8 | 1.1 | -0.3 | 8.24 | 248.77 | 238.42 | 0.976 | 2.86 | 9.68 | 21.3 | 25.7 | 46.7 | 6.4 |
| Crown | 0.2 | 23.3 | -1.9 | 8.57 | 214.51 | 190.56 | 0.975 | 2.96 | 9.68 | 24.9 | 37.9 | 32.8 | 4.4 |
| Under jaw | -1.5 | -21.7 | -1.1 | 8.56 | 226.41 | 218.05 | 0.976 | 4.22 | 10.78 | 25.1 | 21.3 | 18.5 | 35.2 |


| View | Rim Z | Rim N | RGB to Z | RGB to N | Z to N | 0.4 mm | 1.6 mm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Front | 99.40 / 24.0 | 99.19 / 28.8 | 5/237   3.6 · 8.4 | 96/237   0.0 · 1.0 | 14/237   2.1 · 6.6 | 17.7 | 13.1 |
| Left | 99.06 / 33.7 | 98.26 / 63.9 | 8/256   3.2 · 4.9 | 102/256   0.0 · 1.4 | 29/256   2.2 · 6.0 | 24.2 | 22.7 |
| Rear | 99.25 / 27.7 | 99.29 / 29.0 | 0/193   — · — | 66/193   0.0 · 0.0 | 0/193   — · — | 16.2 | 11.3 |
| Right | 99.19 / 27.7 | 98.17 / 71.3 | 9/253   2.8 · 5.5 | 95/253   0.0 · 2.1 | 34/253   2.2 · 7.0 | 19.6 | 17.3 |
| Portrait | 99.75 / 2.0 | 98.99 / 6.0 | 3/148   14.1 · 16.3 | 99/148   1.0 · 2.2 | 7/148   2.0 · 7.0 | 17.0 | 15.2 |
| Left oblique | 99.29 / 31.1 | 99.01 / 50.0 | 5/257   3.6 · 4.1 | 114/257   0.0 · 1.4 | 19/257   6.7 · 30.7 | 17.4 | 11.5 |
| Left rear | 98.97 / 34.1 | 98.41 / 58.3 | 8/235   3.4 · 20.5 | 70/235   0.0 · 1.0 | 19/235   1.4 · 5.1 | 17.5 | 11.9 |
| Right rear | 99.11 / 29.8 | 98.40 / 59.1 | 11/231   2.2 · 6.3 | 110/231   0.0 · 1.0 | 19/231   2.0 · 10.8 | 15.5 | 9.0 |
| Right oblique | 99.34 / 24.0 | 98.77 / 62.6 | 11/265   4.1 · 13.4 | 100/265   0.0 · 4.2 | 15/265   3.6 · 20.6 | 18.0 | 11.4 |
| Crown | 99.39 / 21.8 | 99.28 / 28.4 | 5/235   16.5 · 25.0 | 104/235   0.0 · 1.9 | 23/235   4.0 · 30.9 | 17.2 | 12.7 |
| Under jaw | 99.62 / 19.4 | 99.57 / 23.3 | 7/229   3.6 · 4.1 | 95/229   0.0 · 2.1 | 18/229   3.2 · 12.4 | 18.4 | 14.4 |

### Wide evidence

[Whole-camera calibration](wide/cameras.json) · [Per-tile offsets](wide-fields.json) · [Cross-view support](wide-support.json)

| View | Yaw | Pitch | Roll | px/mm | Z scale | Z bias | r | Held | Held P95 | Agree % | Conflict % | Mixed % | Unknown % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Front | 0.0 | 0.0 | 0.0 | 8.82 | 67.32 | 147.96 | 0.989 | 1.75 | 7.83 | 20.0 | 25.3 | 52.5 | 2.2 |
| Left | -89.4 | 0.3 | -2.2 | 8.97 | 40.41 | 117.65 | 0.772 | 3.62 | 12.40 | 11.9 | 54.6 | 26.5 | 6.9 |
| Rear | 181.4 | 3.1 | 0.7 | 8.93 | 39.44 | 134.25 | 0.988 | 1.11 | 5.12 | 26.2 | 32.9 | 40.4 | 0.5 |
| Right | 85.5 | -1.0 | 0.7 | 8.98 | 49.41 | 127.98 | 0.854 | 2.34 | 9.62 | 13.9 | 38.8 | 40.3 | 6.9 |
| Left oblique | -28.7 | 0.3 | -3.2 | 8.80 | 64.37 | 146.95 | 0.962 | 4.44 | 10.63 | 14.2 | 35.1 | 44.2 | 6.5 |
| Left rear | -137.3 | 3.3 | 0.3 | 8.67 | 60.01 | 160.22 | 0.837 | 4.04 | 24.93 | 28.7 | 40.4 | 17.5 | 13.4 |
| Right rear | 122.8 | -1.2 | -0.7 | 8.32 | 58.77 | 146.84 | 0.881 | 4.01 | 14.67 | 24.1 | 37.6 | 26.9 | 11.4 |
| Right oblique | 30.9 | -0.7 | -1.0 | 8.74 | 68.88 | 146.07 | 0.957 | 4.61 | 12.50 | 14.9 | 31.9 | 39.7 | 13.5 |
| Crown | 5.1 | 58.5 | -5.4 | 9.68 | 50.53 | 110.80 | 0.936 | 2.53 | 21.15 | 17.5 | 31.5 | 42.1 | 8.9 |
| Under jaw | -1.1 | -57.6 | -0.3 | 9.83 | 49.67 | 136.93 | 0.872 | 4.05 | 32.37 | 14.8 | 10.8 | 11.3 | 63.1 |


| View | Rim Z | Rim N | RGB to Z | RGB to N | Z to N | 0.4 mm | 1.6 mm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Front | 99.72 / 2.0 | 99.66 / 3.0 | 30/235   2.9 · 37.2 | 108/235   0.0 · 1.3 | 57/235   2.2 · 21.3 | 16.0 | 12.9 |
| Left | 99.61 / 4.5 | 99.65 / 3.2 | 34/258   1.0 · 5.5 | 160/258   0.0 · 1.4 | 68/258   2.8 · 6.4 | 19.4 | 18.5 |
| Rear | 99.64 / 3.6 | 99.68 / 2.2 | 0/199   — · — | 135/199   0.0 · 0.0 | 0/199   — · — | 14.0 | 12.7 |
| Right | 99.46 / 8.5 | 99.63 / 3.6 | 23/255   2.0 · 9.6 | 147/255   0.0 · 1.4 | 63/255   2.2 · 17.2 | 14.6 | 12.5 |
| Left oblique | 99.64 / 3.0 | 99.61 / 3.0 | 37/259   0.0 · 3.9 | 143/259   0.0 · 1.4 | 51/259   2.8 · 28.2 | 17.3 | 13.5 |
| Left rear | 99.44 / 10.0 | 99.57 / 3.6 | 25/239   2.0 · 17.8 | 147/239   0.0 · 1.3 | 29/239   1.0 · 4.6 | 16.5 | 15.8 |
| Right rear | 99.48 / 6.3 | 99.56 / 3.2 | 8/264   1.0 · 4.3 | 205/264   0.0 · 1.0 | 25/264   1.0 · 4.2 | 10.5 | 9.2 |
| Right oblique | 99.64 / 5.4 | 99.64 / 4.1 | 39/264   1.0 · 13.1 | 124/264   0.0 · 2.0 | 71/264   2.2 · 11.0 | 15.8 | 12.9 |
| Crown | 98.92 / 11.4 | 99.16 / 5.0 | 6/167   2.2 · 3.6 | 66/167   0.0 · 1.0 | 8/167   1.7 · 11.1 | 13.8 | 13.3 |
| Under jaw | 99.71 / 2.8 | 99.77 / 1.4 | 42/171   0.0 · 3.5 | 63/171   1.0 · 4.9 | 44/171   1.4 · 5.3 | 26.3 | 22.1 |

### All sheet assignments

Each line uses the ten tiles only. The rim and slope figures are medians across cells. Interior percentages pool resolved and attempted matches. Some rows reuse exactly the same images with different camera calibration or supplementary evidence. See [the source assignments](receipts.json).

| Target | Z IoU % | N IoU % | RGB–Z % | RGB–N % | Z–N % | 0.4 mm ° | 1.6 mm ° |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [alternative](alternative-fields.json) | 99.70 | 99.64 | 5.8 | 55.7 | 12.2 | 20.9 | 14.4 |
| [direct](direct-fields.json) | 99.70 | 99.64 | 5.4 | 56.1 | 12.4 | 20.8 | 14.4 |
| [saved](saved-fields.json) | 99.27 | 98.89 | 2.9 | 39.8 | 7.9 | 17.6 | 12.3 |
| [solo](solo-fields.json) | 99.27 | 98.89 | 2.8 | 39.8 | 7.8 | 17.6 | 12.3 |
| [wide](wide-fields.json) | 99.62 | 99.64 | 10.6 | 56.2 | 18.0 | 15.9 | 13.1 |

