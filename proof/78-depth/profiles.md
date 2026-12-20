# 78 · Width and forward projection

[Study](README.md) · [Native results](coupled.csv) · [Run the comparison](reproduction.md)

The transverse ruler can improve while the profile still protrudes. On the saved Orla inputs, the checked width improves from 23.2 to 20.2 mm. Yet at the test row the left profile projects 5.08 mm beyond the observed outline, up from 4.15 mm. The right profile projects 4.84 mm, up from 4.01. A ray outside the observed silhouette has no reference depth to pull it back.

## A second fit, compared on fixed rays

The [follow-up](balance-design.json) was developed on the saved Orla inputs. Both people had already been studied. These are exploratory comparisons. The initial study, evidence, reference cameras, calibration and tolerances stay fixed.

The [surface constraint](../../pipeline/depth/envelope.py) integrates the distance of exterior surface samples beyond the observed outline. A one-pixel diagonal allows for sampling. The [coupled fit](../../pipeline/depth/relative.py) differentiates absolute depth and two scales of local relief together. It weights samples by agreement before pooling errors and derivatives on the same rays. The [head adapter](../../pipeline/clay/balance.py) applies the update through the subdivision basis, rechecks contacts and restores the support of any lost ray with a smooth taper along the surface. Every restored shape is tested again at export precision.

In the [first trial](checks/balance-half-orla.txt) and [a revised taper](checks/balance-taper-orla.txt), the safety checks admitted only a half step. Both left 4.35 and 4.12 mm of excess projection. Restoring support until no more vertices needed protection allowed a full step. Giving the outline [more weight](checks/balance-pressure-orla.txt) reduced the offsets to 1.76 and 1.65 mm, but widened the section to 20.8 mm and cost 0.63 percentage points on rear depth. These exploratory Orla runs are excluded from the paired results.

All distances below are model mm. Each arrow runs from the checked ten-view fit to the additional coupled fit. The transverse width uses the original ruler. Row L and R sample the foremost occupied column 19 mm below the origin of each recovered side camera. Tip is the median signed offset over a fixed range of rows between two registered landmarks. The reference and render each lose one rim pixel. Positive means too far forward. Tilt and roll mean the side rows need not cross the exact centre of the frontal ruler.

| Person | Sheet | Width | Row L | Row R | Tip L | Tip R |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| [Orla](orla/saved-profiles.jpg) | saved | 20.2 → 20.2 | 5.08 → 3.73 | 4.84 → 3.60 | 4.67 → 2.49 | 5.35 → 3.29 |
| [Orla](orla/direct-profiles.jpg) | direct | 18.8 → 18.6 | 0.92 → 0.92 | 0.51 → 0.51 | -0.31 → -0.21 | 0.31 → 0.41 |
| [Arun](arun/saved-profiles.jpg) | saved | 23.2 → 23.4 | 2.93 → 2.35 | 3.71 → 2.90 | -0.23 → 0.00 | 1.62 → 1.85 |
| [Arun](arun/direct-profiles.jpg) | direct | 22.4 → 22.0 | 3.79 → 3.34 | 5.35 → 4.90 | -0.67 → -0.67 | 2.78 → 2.67 |


| Person | Sheet | Step | Hits gained | Excess L mm² | Excess R mm² | Arcs | Chords |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Orla | saved | 1.00 | 56,678 | 703 → 597 | 739 → 636 | 5 | 55 |
| Orla | direct | 1.00 | 41,253 | 535 → 442 | 568 → 469 | 5 | 55 |
| Arun | saved | 1.00 | 51,512 | 1358 → 1326 | 1591 → 1598 | 5 | 55 |
| Arun | direct | 1.00 | 50,262 | 1242 → 1233 | 1692 → 1761 | 5 | 55 |

Every result preserves every previously covered valid source pixel on all its input views. The excess columns count projected area outside the fixed masks, including the neck. The GLBs retain the skinned mesh and joint weights. All 11 sampled poses and all five swept head motions per rig passed.

## Independent portrait depth

The replacement fit sees the identity landmarks and its ten-view sheet. Both candidates are tested in the same saved close camera. The close depth and normals are withheld from both fits.

| Person | Median mm | Depth % | Local % | Fine % | Hit % |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Orla](orla/balanced/withheld.json) | 3.63 → 3.82 | 41.76 → 39.73 | 37.78 → 37.79 | 58.12 → 58.04 | 97.88 → 97.90 |
| [Arun](arun/balanced/withheld.json) | 7.91 → 7.79 | 22.72 → 23.57 | 22.78 → 23.24 | 48.33 → 48.31 | 85.76 → 85.85 |

## Orla · Saved sheet and portrait

[Open in the private viewer](http://127.0.0.1:5202/?person=orla&target=saved&build=ten-balanced&view=left) · [GLB checks and sweeps](orla/balanced/saved.json) · [Native scores and patches](orla/balanced/saved-scores.json) · [Before](orla/saved-outlines.json) · [After](orla/balanced/saved-outlines.json)

![Orla paired side views](orla/saved-profiles.jpg)

Values below refer to the coupled candidate. A dash in P95 means misses reach the 95th percentile.

| Camera | Valid px | Hit % | Median | P95 | Hit P95 | Depth % | Local % | Fine % | Normal ° |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Front | 2,978,448 | 98.7 | 1.24 | 19.09 | 16.21 | 72.4 | 41.9 | 51.5 | 9.8 |
| Left | 3,435,471 | 98.7 | 2.11 | 26.58 | 24.85 | 55.1 | 52.6 | 68.0 | 11.0 |
| Rear | 2,912,735 | 97.5 | 1.57 | 22.54 | 16.52 | 64.0 | 44.9 | 58.7 | 10.9 |
| Right | 3,462,035 | 99.1 | 1.33 | 16.75 | 15.94 | 65.1 | 51.5 | 57.7 | 9.7 |
| Portrait | 1,869,662 | 98.7 | 1.85 | 25.09 | 21.91 | 65.8 | 46.9 | 59.3 | 11.3 |
| Left oblique | 3,135,939 | 96.9 | 2.29 | 13.58 | 9.03 | 60.4 | 40.3 | 50.7 | 11.3 |
| Left rear | 3,136,635 | 96.4 | 4.92 | 39.15 | 21.57 | 34.5 | 36.1 | 43.5 | 11.5 |
| Right rear | 3,116,868 | 95.7 | 6.72 | 82.90 | 24.85 | 20.0 | 41.7 | 50.8 | 9.8 |
| Right oblique | 3,150,285 | 97.7 | 2.59 | 13.74 | 11.30 | 54.8 | 42.5 | 52.3 | 9.8 |
| Crown | 3,035,053 | 96.4 | 4.12 | 32.80 | 18.08 | 34.4 | 38.5 | 49.4 | 11.1 |
| Under jaw | 2,812,471 | 99.0 | 3.88 | 45.24 | 37.75 | 41.1 | 32.9 | 48.3 | 14.0 |

Changes against the checked ten-view export in percentage points. Positive values mean more rays pass.

| Camera | Δ depth | Δ local | Δ fine | Gained px | Lost px |
| --- | ---: | ---: | ---: | ---: | ---: |
| Front | -0.90 | +0.60 | +0.13 | 6,418 | 0 |
| Left | +2.37 | -0.43 | +0.04 | 3,056 | 0 |
| Rear | +2.48 | -0.76 | -0.39 | 5,770 | 0 |
| Right | +3.53 | +2.10 | +0.26 | 3,386 | 0 |
| Portrait | +0.96 | +0.90 | +0.03 | 1,429 | 0 |
| Left oblique | -0.83 | +1.77 | +0.28 | 5,249 | 0 |
| Left rear | +0.60 | -0.53 | +0.01 | 6,525 | 0 |
| Right rear | -2.41 | -0.67 | -0.13 | 6,414 | 0 |
| Right oblique | -1.75 | +0.74 | +0.08 | 8,068 | 0 |
| Crown | -3.04 | -0.04 | -0.15 | 5,891 | 0 |
| Under jaw | +0.73 | +0.44 | -0.13 | 4,472 | 0 |

## Orla · Replacement sheet

[Open in the private viewer](http://127.0.0.1:5202/?person=orla&target=direct&build=direct-balanced&view=left) · [GLB checks and sweeps](orla/balanced/direct.json) · [Native scores and patches](orla/balanced/direct-scores.json) · [Before](orla/direct-outlines.json) · [After](orla/balanced/direct-outlines.json)

![Orla paired side views](orla/direct-profiles.jpg)

Values below refer to the coupled candidate. A dash in P95 means misses reach the 95th percentile.

| Camera | Valid px | Hit % | Median | P95 | Hit P95 | Depth % | Local % | Fine % | Normal ° |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Front | 3,013,137 | 99.2 | 0.88 | 17.52 | 16.66 | 73.4 | 44.1 | 52.8 | 10.3 |
| Left | 3,527,864 | 99.0 | 2.95 | 29.33 | 27.40 | 49.8 | 54.2 | 74.9 | 11.2 |
| Rear | 3,008,100 | 98.3 | 1.97 | 25.57 | 22.25 | 57.2 | 44.7 | 66.6 | 12.3 |
| Right | 3,560,736 | 99.6 | 1.82 | 20.67 | 20.18 | 55.9 | 52.4 | 69.8 | 10.4 |
| Left oblique | 3,226,521 | 97.0 | 2.68 | 19.00 | 12.90 | 53.7 | 41.6 | 55.6 | 11.6 |
| Left rear | 3,227,906 | 96.3 | 6.68 | 44.74 | 28.79 | 25.0 | 38.9 | 53.2 | 12.5 |
| Right rear | 3,232,324 | 97.0 | 9.03 | 60.97 | 37.04 | 16.2 | 41.6 | 58.0 | 11.0 |
| Right oblique | 3,236,922 | 96.2 | 3.97 | 21.64 | 14.12 | 36.7 | 39.3 | 51.3 | 11.1 |
| Crown | 2,386,212 | 98.8 | 6.89 | 31.97 | 26.80 | 22.2 | 48.6 | 61.7 | 11.9 |
| Under jaw | 2,812,320 | 97.7 | 9.05 | 118.81 | 70.94 | 21.2 | 22.9 | 42.0 | 25.4 |

Changes against the checked ten-view export in percentage points. Positive values mean more rays pass.

| Camera | Δ depth | Δ local | Δ fine | Gained px | Lost px |
| --- | ---: | ---: | ---: | ---: | ---: |
| Front | +4.01 | +1.94 | +0.15 | 1,169 | 0 |
| Left | +1.13 | +0.84 | -0.02 | 8,508 | 0 |
| Rear | +1.04 | -1.66 | -0.87 | 1,335 | 0 |
| Right | +0.63 | +1.54 | +0.28 | 6,517 | 0 |
| Left oblique | -0.96 | -0.05 | +0.01 | 4,156 | 0 |
| Left rear | -4.44 | -2.30 | -0.55 | 6,604 | 0 |
| Right rear | -1.06 | -2.00 | -0.67 | 5,315 | 0 |
| Right oblique | +0.88 | +0.14 | +0.05 | 4,725 | 0 |
| Crown | -3.87 | +0.17 | -0.08 | 291 | 0 |
| Under jaw | +0.29 | -1.89 | -0.42 | 2,633 | 0 |

## Arun · Saved sheet and portrait

[Open in the private viewer](http://127.0.0.1:5202/?person=arun&target=saved&build=ten-balanced&view=left) · [GLB checks and sweeps](arun/balanced/saved.json) · [Native scores and patches](arun/balanced/saved-scores.json) · [Before](arun/saved-outlines.json) · [After](arun/balanced/saved-outlines.json)

![Arun paired side views](arun/saved-profiles.jpg)

Values below refer to the coupled candidate. A dash in P95 means misses reach the 95th percentile.

| Camera | Valid px | Hit % | Median | P95 | Hit P95 | Depth % | Local % | Fine % | Normal ° |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Front | 2,593,197 | 86.5 | 2.17 | — | 16.15 | 55.5 | 34.8 | 44.8 | 14.3 |
| Left | 2,833,986 | 96.6 | 6.23 | 45.38 | 33.16 | 36.7 | 53.9 | 80.4 | 12.2 |
| Rear | 2,215,658 | 99.8 | 0.71 | 16.48 | 16.26 | 77.5 | 56.7 | 70.2 | 11.6 |
| Right | 2,887,179 | 97.0 | 4.47 | 36.27 | 29.96 | 42.3 | 53.9 | 74.1 | 11.9 |
| Portrait | 1,580,812 | 85.9 | 6.72 | — | 22.09 | 29.0 | 25.0 | 47.7 | 13.8 |
| Left oblique | 2,674,460 | 86.6 | 4.01 | — | 15.33 | 39.9 | 34.3 | 49.4 | 14.7 |
| Left rear | 2,500,608 | 97.7 | 7.16 | 29.57 | 25.22 | 22.5 | 44.2 | 61.3 | 13.6 |
| Right rear | 2,526,382 | 98.4 | 5.02 | 20.52 | 17.54 | 29.8 | 44.3 | 55.7 | 10.8 |
| Right oblique | 2,708,250 | 86.3 | 3.80 | — | 12.86 | 41.0 | 30.1 | 42.6 | 14.0 |
| Crown | 2,726,753 | 87.6 | 4.69 | — | 24.61 | 34.8 | 37.4 | 47.5 | 14.8 |
| Under jaw | 2,676,265 | 95.1 | 5.24 | 72.76 | 60.76 | 28.7 | 23.6 | 46.9 | 18.2 |

Changes against the checked ten-view export in percentage points. Positive values mean more rays pass.

| Camera | Δ depth | Δ local | Δ fine | Gained px | Lost px |
| --- | ---: | ---: | ---: | ---: | ---: |
| Front | +2.89 | +3.07 | +0.47 | 4,680 | 0 |
| Left | +1.61 | -0.56 | +0.29 | 4,218 | 0 |
| Rear | +3.09 | -0.72 | -0.94 | 5,372 | 0 |
| Right | +1.57 | -1.32 | -0.06 | 5,685 | 0 |
| Portrait | +0.92 | +1.53 | +0.25 | 3,587 | 0 |
| Left oblique | -0.29 | -0.04 | +0.34 | 4,452 | 0 |
| Left rear | +0.13 | -1.84 | -0.19 | 8,017 | 0 |
| Right rear | -0.92 | -1.87 | -0.30 | 4,481 | 0 |
| Right oblique | -0.60 | +0.46 | +0.14 | 4,756 | 0 |
| Crown | -0.53 | +1.41 | +0.18 | 4,081 | 0 |
| Under jaw | -1.01 | +1.41 | +0.23 | 2,183 | 0 |

## Arun · Replacement sheet

[Open in the private viewer](http://127.0.0.1:5202/?person=arun&target=direct&build=direct-balanced&view=left) · [GLB checks and sweeps](arun/balanced/direct.json) · [Native scores and patches](arun/balanced/direct-scores.json) · [Before](arun/direct-outlines.json) · [After](arun/balanced/direct-outlines.json)

![Arun paired side views](arun/direct-profiles.jpg)

Values below refer to the coupled candidate. A dash in P95 means misses reach the 95th percentile.

| Camera | Valid px | Hit % | Median | P95 | Hit P95 | Depth % | Local % | Fine % | Normal ° |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Front | 2,884,798 | 87.5 | 1.51 | — | 14.46 | 61.2 | 34.5 | 39.3 | 16.6 |
| Left | 3,213,035 | 96.3 | 3.43 | 34.68 | 23.84 | 46.8 | 54.7 | 70.7 | 14.3 |
| Rear | 2,504,265 | 99.8 | 0.94 | 15.00 | 14.72 | 80.4 | 56.3 | 60.7 | 13.7 |
| Right | 3,154,349 | 97.2 | 2.40 | 25.23 | 20.44 | 53.6 | 50.0 | 57.3 | 13.0 |
| Left oblique | 3,013,539 | 88.2 | 3.02 | — | 13.39 | 48.4 | 31.5 | 42.0 | 16.3 |
| Left rear | 2,770,652 | 97.0 | 5.68 | 22.87 | 18.56 | 32.5 | 39.4 | 46.6 | 11.9 |
| Right rear | 2,697,445 | 94.4 | 5.21 | — | 27.27 | 29.9 | 37.8 | 49.0 | 15.1 |
| Right oblique | 2,989,307 | 88.6 | 3.54 | — | 12.74 | 42.7 | 26.9 | 35.3 | 16.1 |
| Crown | 2,549,933 | 99.0 | 6.92 | 30.22 | 27.34 | 25.0 | 45.3 | 59.8 | 13.5 |
| Under jaw | 2,738,216 | 97.1 | 16.22 | 156.62 | 132.27 | 11.2 | 18.7 | 39.0 | 27.1 |

Changes against the checked ten-view export in percentage points. Positive values mean more rays pass.

| Camera | Δ depth | Δ local | Δ fine | Gained px | Lost px |
| --- | ---: | ---: | ---: | ---: | ---: |
| Front | +3.71 | +3.46 | +0.34 | 1,992 | 0 |
| Left | +1.50 | -0.41 | +0.00 | 8,047 | 0 |
| Rear | +1.41 | -0.13 | -0.44 | 1,804 | 0 |
| Right | +0.51 | +0.28 | -0.01 | 2,138 | 0 |
| Left oblique | -0.71 | -0.19 | -0.05 | 5,743 | 0 |
| Left rear | +0.97 | +0.78 | +0.29 | 10,849 | 0 |
| Right rear | -1.59 | +0.25 | +0.21 | 6,463 | 0 |
| Right oblique | +0.37 | +0.59 | +0.04 | 9,299 | 0 |
| Crown | -1.81 | -0.18 | +0.08 | 1,878 | 0 |
| Under jaw | -0.46 | -0.05 | -0.28 | 2,049 | 0 |

## A single switched ray on clean geometry

The same [2,756 independent controls](control/free-precision.json) start from the original mesh. This comparison adds the coupled relief operator and omits the photographic prior, outline loss and anatomical regularisation. The table counts **failures** after export. Tolerances, masks, cameras, initial geometry and withheld view stay fixed.

| Controller | Front | Left | Back | Right | Held | Peak point error mm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Unbounded](control/relative/free.json) | 439 | 0 | 0 | 886 | 0 | 0.0470785 |
| [Limited step](control/relative/unfiltered.json) | 7 | 540 | 234 | 0 | 563 | 0.0141469 |
| [Limited step and robust cells](control/relative/bounded.json) | 0 | 0 | 0 | 0 | 0 | 0.0000067 |

In the left view at (292, 236), one hit changes from 77.35844 to 69.05840 mm. Bounded averaging restores the original first triangle at 77.35844 mm. See the [3 × 3 witness](control/relative/edge.json). The corrected controller leaves a correct input exactly unchanged. The [500-site control](control/relative/head.json) also separates wrong camera labels, wrong scales and conflicting maps. On the [body](control/relative/body.json), the oblique recovers the 2 mm hidden patch. The high-resolution head camera recovers the 0.3 mm patch. Each added view passes every valid interior ray only after its evidence becomes available.

[Stress test](checks/coupled-bounded.txt) · [Earlier controller](checks/coupled-unfiltered.txt) · [Independent controls](checks/relative-control.txt) · [Real fits](checks/balanced.txt) · [Regression tests](checks/balance-tests.txt)
