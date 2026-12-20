# 78 · Which depth samples agree across cameras?

[Study](README.md) · [Groups](peer-groups.csv) · [Supported regions](peer-regions.csv) · [Commands](reproduction.md)

The original evidence groups are computed on the solver grid. This follow-up compares each native source pixel with the other native images before using any candidate. The same tests and fixed cameras still score **every valid ray**. The colours diagnose source support. They do not determine acceptance.

## Reading the maps

Project each measured point into the other cameras with at least 22.5° of parallax away from both parallel and opposed directions. Use just the ten sheet cameras as witnesses. The optional portrait receives an independent check and has no vote.

* **Teal** marks at least one match and no contradiction. All four pixel centres surrounding the projected point have to be valid and within the frozen absolute tolerance of its depth.
* **Coral** marks a contradiction with no match. The projected point is nearer than all four valid measurements by more than tolerance, or falls beyond the observed outline by more than tolerance plus the margin for one eroded pixel diagonal and half a pixel diagonal of rounding.
* **Gold** indicates a match in one direction and a contradiction in another.
* **Slate** indicates no decision. This includes points behind a nearer surface, missing depth, projections outside the frame and footprints that straddle a jump.

These tests check consistency under a shared scaffold, camera poses and depth gauges. Other views can repeat a common error. A lone disagreement can be caused by pose or affine conversion. Neither outcome establishes real geometry. The [code](../../pipeline/depth/peers.py) keeps the counts of supporting and opposing views separate. [Tests](checks/peer-tests.txt) cover scale, a foreground occluder, crops, a depth hole, contradictory observations and a false match from interpolation.

The six camera columns give the supported share of valid depth pixels on each sheet. The same camera can have a large region of single-view evidence with no independent measurement.

| Person | Sheet | Front % | Left % | Back % | Right % | High % | Low % |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Orla | [saved](orla/saved-peers.json) | 66.1 | 18.8 | 18.8 | 15.4 | 30.2 | 37.0 |
| Orla | [direct](orla/direct-peers.json) | 21.9 | 13.4 | 11.8 | 13.7 | 14.8 | 12.7 |
| Arun | [saved](arun/saved-peers.json) | 45.8 | 9.6 | 29.1 | 12.4 | 24.6 | 24.3 |
| Arun | [direct](arun/direct-peers.json) | 17.3 | 13.1 | 30.5 | 16.8 | 13.5 | 16.8 |

The new sheet gives less uncontradicted support in the front and both poles for each person. The larger view of the crown and underside does not guarantee reliable new ranges.

## From a misplaced edge to an error of 58 mm

The [Orla trace](orla/saved-edges.json) selects the largest absolute miss in each fixed ear window among supported rays with a visible exported point within the tolerance radius in 3D. A neighbour explains the problem but earns no credit. At (595, 1305) the reference measures +40.12 mm. The checked GLB returns −17.99 mm. A visible sample 14 pixels right and 19 up lies 2.51 mm from the measured 3D point. The exact ray still sees the wrong sheet. Across this window 1,533 of 2,706 wrong hits have such a neighbour. On the other side the number is 2,966 of 6,479.

![Fixed pixels and original range profiles](orla/edge-rows.jpg)

The [two frontal fields](orla/front-edges.json) have parallel axes at different sampling rates. Measure the strongest inward step exceeding twice the limit in each fixed ear window on each sheet row. Compare only when the closest portrait row also has a measured step. The median horizontal separations are 0.61 and 0.91 mm over 321 and 273 sheet rows, against 0.11 mm from half a horizontal pixel in each image. A portrait row may correspond to multiple sheet rows. The two largest jumps can represent different folds. [Arun](arun/front-edges.json) has only 11 and 46 paired rows. Missing or beard-covered observations cannot establish the skin location.

## The visibility experiment

A first-hit range derivative assumes a fixed triangle. The [additional rows](../../pipeline/depth/steps.py) account for the area transferred between a near and a far sheet when the foreground edge moves. Horizontal and vertical scans compare robust depth costs on the exact switching strip. The two directions split the cost by the squared components of the projected normal. A hole interrupts the strip. The derivative acts only on the model.

The boundary-only pilot adds these rows to the [coupled fit](profiles.md) on the saved Orla inputs. The next test multiplies the range terms, including local relief and switching costs, by (1 + matches) / (1 + conflicts) averaged on the fitting cells. Tied observations keep unit weight. Normal and exterior silhouette weights stay fixed. These regularised odds are a heuristic. The observations are correlated. Every candidate starts independently from its checked ten-view export. All follow the [same pre-transfer settings](visibility-design.json). The original split is exhausted at this stage. These comparisons are exploratory.

On the original two marked rays, the absolute errors change from 58.11 to 59.74 mm and 57.86 to 55.15 mm. The first switch moves towards the measured edge but falls just short. See the [raw plotted samples](orla/edge-rows.json).

## Does the additional fit help?

Each entry is the change in percentage points within the frozen tolerance relative to the checked ten-view model. The first three changes cover the whole camera. The last three cover the same tests on native pixels with uncontradicted peer support only. No weights enter the score.

| Person | Sheet | View | All depth | All local | All fine | Supported depth | Supported local | Supported fine |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Orla | saved | Front | +1.28 | +1.10 | +0.42 | +2.75 | +1.22 | +0.48 |
| Orla | saved | Left | +1.42 | -0.91 | +0.05 | +1.79 | -0.50 | +0.04 |
| Orla | saved | Rear | +0.03 | -1.04 | -0.52 | +0.69 | -0.31 | -0.08 |
| Orla | saved | Right | +1.96 | +1.49 | +0.34 | +1.70 | +1.08 | +0.24 |
| Orla | direct | Front | +3.66 | +2.27 | +0.57 | +2.85 | +2.46 | +1.10 |
| Orla | direct | Left | +0.30 | +0.43 | -0.10 | +0.16 | -1.50 | -0.23 |
| Orla | direct | Rear | -0.35 | -1.87 | -0.67 | +0.03 | -0.02 | +0.09 |
| Orla | direct | Right | -0.31 | +0.49 | +0.15 | +0.31 | -0.09 | -0.02 |
| Arun | saved | Front | +3.93 | +3.52 | +0.79 | +6.19 | +4.72 | +0.72 |
| Arun | saved | Left | +1.00 | -0.39 | -0.02 | +6.24 | -3.55 | -0.24 |
| Arun | saved | Rear | +2.30 | -0.39 | -1.27 | +2.22 | -1.83 | -0.94 |
| Arun | saved | Right | +0.51 | -1.34 | -0.09 | +3.61 | -1.93 | +0.11 |
| Arun | direct | Front | +3.42 | +2.50 | +0.57 | +5.82 | +4.14 | +1.74 |
| Arun | direct | Left | +0.74 | -0.90 | -0.00 | +0.36 | -0.52 | -0.10 |
| Arun | direct | Rear | +0.51 | -0.62 | -0.42 | +2.11 | +0.50 | -0.13 |
| Arun | direct | Right | -0.66 | -0.10 | +0.07 | +0.99 | -0.17 | +0.10 |

The visibility test improves absolute depth on 13 of 16 main cameras and on the supported subset of 16. Fine relief improves on 8 whole cameras and on 9 supported subsets. Each loss remains a regression on that camera. The additional fit is a study variant. Neither person clears the required tests.

The held-out close depth gives an external check on the replacement captures. The saved ten-view fits include this depth, so those results are training observations.

| Person | Fit | Median mm | P95 mm | Depth % | Local % | Fine % | Hit % |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Orla](orla/visibility/withheld.json) | Checked | 3.63 | 30.34 | 41.76 | 37.78 | 58.12 | 97.88 |
| [Orla](orla/visibility/withheld.json) | Coupled | 3.82 | 31.27 | 39.73 | 37.79 | 58.04 | 97.90 |
| [Orla](orla/visibility/withheld.json) | Visibility | 3.69 | 30.56 | 41.22 | 37.89 | 58.27 | 97.90 |
| [Arun](arun/visibility/withheld.json) | Checked | 7.91 | — | 22.72 | 22.78 | 48.33 | 85.76 |
| [Arun](arun/visibility/withheld.json) | Coupled | 7.79 | — | 23.57 | 23.24 | 48.31 | 85.85 |
| [Arun](arun/visibility/withheld.json) | Visibility | 7.80 | — | 23.39 | 23.18 | 48.42 | 85.81 |

## Reliability inside the affected features

For the saved Orla inputs the following table isolates the change due to boundary rows before introducing independent support weights. It counts only supported pixels in each fixed region. The total interior size beside it shows how much of the region that subset covers.

| Camera | Feature | Interior | Supported | 75 % | Checked % | Coupled % | Boundary % | Weighted % |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Front | bridge | 56,382 | 31,498 | 66.4 | 93.9 | 96.8 | 96.8 | 98.3 |
| Front | tip | 41,733 | 8,996 | 77.7 | 87.9 | 95.5 | 96.0 | 96.8 |
| Front | wings | 60,416 | 34,297 | 47.8 | 93.3 | 99.1 | 99.3 | 99.5 |
| Front | nostrils | 27,688 | 14,132 | 78.6 | 91.3 | 97.0 | 97.4 | 97.9 |
| Front | lidA | 48,206 | 38,044 | 29.2 | 98.9 | 99.1 | 99.1 | 99.2 |
| Front | lidB | 48,626 | 36,637 | 33.0 | 99.8 | 99.4 | 99.4 | 99.7 |
| Front | lips | 140,141 | 107,665 | 31.7 | 95.5 | 96.2 | 96.3 | 95.9 |
| Front | earA | 54,556 | 2,925 | 15.6 | 7.5 | 9.6 | 27.6 | 37.1 |
| Front | earB | 64,645 | 7,770 | 28.4 | 16.6 | 13.3 | 30.8 | 33.3 |
| Portrait | bridge | 37,253 | 8,408 | 74.3 | 98.5 | 100.0 | 100.0 | 99.9 |
| Portrait | tip | 27,554 | 3,736 | 79.6 | 87.0 | 93.6 | 94.0 | 96.1 |
| Portrait | earA | 33,663 | 1,178 | 15.6 | 0.8 | 0.8 | 0.0 | 0.2 |
| Portrait | earB | 37,254 | 3,407 | 18.8 | 1.6 | 1.4 | 0.0 | 0.0 |
| Left | earB | 293,109 | 27,786 | 29.9 | 43.6 | 37.6 | 37.4 | 45.8 |
| Left | jaw | 360,601 | 16,613 | 61.9 | 100.0 | 100.0 | 100.0 | 100.0 |
| Right | earA | 298,182 | 61,619 | 71.7 | 75.1 | 77.6 | 77.5 | 87.1 |
| Right | jaw | 387,348 | 27,942 | 46.3 | 96.1 | 96.2 | 94.4 | 96.5 |
| Crown | crown | 556,610 | 241,525 | 57.9 | 70.0 | 67.0 | 67.1 | 71.2 |
| Under jaw | underside | 418,836 | 139,414 | 10.5 | 57.3 | 55.3 | 51.3 | 57.8 |

On the two sheet ear regions the boundary correction improves the fraction within tolerance. The portrait ear regions remain mostly wrong. A method can help a group without fixing its largest miss. The [per-feature CSV](peer-regions.csv) contains all nonempty supported regions and three error bands for both people.

## Orla · Saved sheet

[Private viewer](http://127.0.0.1:5202/?person=orla&target=saved&build=ten-visibility&view=front) · [Source votes](orla/saved-peers.json) · [Baseline and coupled groups](orla/saved-peer-scores.json) · [Edge failures](orla/saved-edges.json) · [Rig and coverage](orla/visibility/saved.json) · [Full scores](orla/visibility/saved-scores.json) · [Weighted groups](orla/visibility/saved-peer-scores.json)

![Orla native support, saved](orla/saved-peers.jpg)

Only the calculations in this table use the supported subset. Four is the original four-camera variant before eye clearance. Hit, median, P95, local and fine describe the visibility fit. A missing tail means missed samples reached that quantile.

| Camera | Supported | Share % | Four % | Checked % | Coupled % | Weighted % | Hit % | Median | P95 | Local % | Fine % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Front | 1,969,684 | 66.1 | 82.4 | 85.5 | 84.6 | 88.3 | 99.9 | 0.79 | 5.77 | 52.8 | 59.5 |
| Left | 647,314 | 18.8 | 90.9 | 91.0 | 91.9 | 92.8 | 99.7 | 0.50 | 11.84 | 65.2 | 73.1 |
| Rear | 546,402 | 18.8 | 90.9 | 91.2 | 91.7 | 91.9 | 97.8 | 0.59 | 8.80 | 69.8 | 69.2 |
| Right | 532,634 | 15.4 | 94.2 | 94.9 | 95.1 | 96.6 | 100.0 | 0.47 | 2.20 | 74.6 | 64.0 |
| Portrait | 774,000 | 41.4 | 86.7 | 88.2 | 88.3 | 90.1 | 100.0 | 0.87 | 4.90 | 58.2 | 65.0 |
| Left oblique | 1,074,339 | 34.3 | 82.1 | 85.8 | 85.8 | 88.6 | 100.0 | 1.07 | 4.08 | 56.7 | 58.6 |
| Left rear | 911,226 | 29.1 | 67.6 | 69.2 | 69.2 | 70.8 | 98.1 | 1.56 | 20.01 | 46.1 | 47.6 |
| Right rear | 521,891 | 16.7 | 66.9 | 68.9 | 66.4 | 69.7 | 99.9 | 1.74 | 18.50 | 59.7 | 60.8 |
| Right oblique | 1,261,270 | 40.0 | 72.4 | 82.2 | 78.6 | 85.0 | 100.0 | 1.40 | 4.09 | 58.2 | 59.8 |
| Crown | 916,754 | 30.2 | 59.8 | 66.0 | 61.8 | 67.4 | 100.0 | 1.93 | 5.93 | 51.5 | 54.9 |
| Under jaw | 1,041,757 | 37.0 | 60.4 | 67.7 | 65.9 | 72.0 | 99.3 | 1.78 | 18.94 | 35.0 | 52.1 |

All valid rays in the visibility fit, including opposed, mixed and undecided evidence, with the largest near, far and missing patches in pixels.

| Camera | All valid | Hit % | Median | P95 | Depth % | Local % | Fine % | Near | Far | Hole |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Front | 2,978,448 | 98.7 | 1.07 | 17.91 | 74.6 | 42.4 | 51.8 | 131,661 | 148,772 | 19,794 |
| Left | 3,435,471 | 98.8 | 2.21 | 26.50 | 54.2 | 52.2 | 68.0 | 249,558 | 970,535 | 38,963 |
| Rear | 2,912,735 | 97.4 | 1.67 | 22.99 | 61.6 | 44.6 | 58.6 | 412,445 | 282,996 | 68,357 |
| Right | 3,462,035 | 99.1 | 1.41 | 16.84 | 63.5 | 50.8 | 57.7 | 251,125 | 659,425 | 26,243 |
| Portrait | 1,869,662 | 98.7 | 2.05 | 23.86 | 63.0 | 46.1 | 59.4 | 54,843 | 103,788 | 16,273 |
| Left oblique | 3,135,939 | 96.8 | 2.12 | 14.18 | 63.1 | 39.2 | 50.3 | 96,061 | 387,836 | 68,430 |
| Left rear | 3,136,635 | 96.3 | 4.86 | 40.38 | 35.3 | 35.8 | 43.3 | 855,236 | 544,516 | 72,566 |
| Right rear | 3,116,868 | 95.7 | 6.79 | 83.52 | 21.2 | 41.4 | 50.7 | 1,037,152 | 1,180,713 | 97,382 |
| Right oblique | 3,150,285 | 97.7 | 2.25 | 13.83 | 59.4 | 41.9 | 52.2 | 275,781 | 451,238 | 33,857 |
| Crown | 3,035,053 | 96.4 | 3.97 | 30.44 | 35.0 | 40.1 | 49.7 | 529,351 | 1,140,529 | 54,825 |
| Under jaw | 2,812,471 | 99.0 | 3.83 | 44.27 | 42.1 | 33.1 | 48.5 | 551,697 | 466,181 | 12,014 |


## Orla · Replacement sheet

[Private viewer](http://127.0.0.1:5202/?person=orla&target=direct&build=direct-visibility&view=front) · [Source votes](orla/direct-peers.json) · [Baseline and coupled groups](orla/direct-peer-scores.json) · [Edge failures](orla/direct-edges.json) · [Rig and coverage](orla/visibility/direct.json) · [Full scores](orla/visibility/direct-scores.json) · [Weighted groups](orla/visibility/direct-peer-scores.json)

![Orla native support, direct](orla/direct-peers.jpg)

Only the calculations in this table use the supported subset. Four is the original four-camera variant before eye clearance. Hit, median, P95, local and fine describe the visibility fit. A missing tail means missed samples reached that quantile.

| Camera | Supported | Share % | Four % | Checked % | Coupled % | Weighted % | Hit % | Median | P95 | Local % | Fine % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Front | 661,092 | 21.9 | 81.4 | 83.6 | 84.3 | 86.4 | 99.8 | 0.56 | 8.13 | 53.3 | 53.6 |
| Left | 471,349 | 13.4 | 96.2 | 96.2 | 96.3 | 96.3 | 100.0 | 0.38 | 1.62 | 83.3 | 84.3 |
| Rear | 355,477 | 11.8 | 99.6 | 99.6 | 99.0 | 99.6 | 100.0 | 0.45 | 1.91 | 91.4 | 86.0 |
| Right | 488,335 | 13.7 | 94.2 | 94.5 | 94.6 | 94.8 | 100.0 | 0.43 | 3.29 | 83.1 | 79.3 |
| Left oblique | 646,293 | 20.0 | 75.5 | 85.3 | 81.6 | 86.7 | 100.0 | 1.31 | 4.11 | 66.5 | 67.7 |
| Left rear | 633,453 | 19.6 | 73.7 | 76.0 | 72.8 | 75.5 | 99.8 | 1.72 | 19.17 | 64.9 | 66.4 |
| Right rear | 460,033 | 14.2 | 59.3 | 62.1 | 58.5 | 62.5 | 100.0 | 2.24 | 24.34 | 59.0 | 70.5 |
| Right oblique | 644,411 | 19.9 | 70.1 | 75.2 | 71.7 | 77.3 | 100.0 | 1.79 | 4.58 | 61.9 | 60.7 |
| Crown | 352,837 | 14.8 | 51.9 | 65.4 | 59.0 | 67.2 | 100.0 | 2.00 | 6.54 | 56.3 | 69.4 |
| Under jaw | 356,251 | 12.7 | 38.5 | 41.0 | 40.0 | 41.7 | 98.8 | 4.55 | 64.08 | 8.1 | 30.5 |

All valid rays in the visibility fit, including opposed, mixed and undecided evidence, with the largest near, far and missing patches in pixels.

| Camera | All valid | Hit % | Median | P95 | Depth % | Local % | Fine % | Near | Far | Hole |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Front | 3,013,137 | 99.2 | 0.92 | 16.96 | 73.0 | 44.5 | 53.2 | 397,107 | 121,799 | 7,346 |
| Left | 3,527,864 | 99.1 | 3.14 | 29.24 | 48.9 | 53.8 | 74.8 | 258,855 | 1,148,411 | 27,193 |
| Rear | 3,008,100 | 98.3 | 2.07 | 25.64 | 55.8 | 44.5 | 66.8 | 487,915 | 337,831 | 30,420 |
| Right | 3,560,736 | 99.5 | 1.98 | 20.78 | 55.0 | 51.3 | 69.7 | 246,379 | 1,056,283 | 5,304 |
| Left oblique | 3,226,521 | 97.0 | 2.53 | 19.10 | 55.6 | 41.1 | 55.5 | 138,476 | 459,699 | 64,187 |
| Left rear | 3,227,906 | 96.3 | 7.00 | 45.30 | 25.2 | 38.6 | 53.2 | 964,480 | 1,235,125 | 58,800 |
| Right rear | 3,232,324 | 96.9 | 9.23 | 61.67 | 17.1 | 41.5 | 58.0 | 1,147,806 | 1,313,391 | 53,157 |
| Right oblique | 3,236,922 | 96.1 | 3.82 | 21.88 | 38.8 | 38.9 | 51.2 | 370,500 | 609,932 | 73,576 |
| Crown | 2,386,212 | 98.8 | 6.88 | 29.23 | 22.6 | 48.7 | 61.7 | 595,884 | 1,009,158 | 11,719 |
| Under jaw | 2,812,320 | 97.7 | 8.95 | 118.04 | 21.6 | 22.8 | 42.0 | 641,908 | 867,983 | 22,170 |


## Arun · Saved sheet

[Private viewer](http://127.0.0.1:5202/?person=arun&target=saved&build=ten-visibility&view=front) · [Source votes](arun/saved-peers.json) · [Baseline and coupled groups](arun/saved-peer-scores.json) · [Edge failures](arun/saved-edges.json) · [Rig and coverage](arun/visibility/saved.json) · [Full scores](arun/visibility/saved-scores.json) · [Weighted groups](arun/visibility/saved-peer-scores.json)

![Arun native support, saved](arun/saved-peers.jpg)

Only the calculations in this table use the supported subset. Four is the original four-camera variant before eye clearance. Hit, median, P95, local and fine describe the visibility fit. A missing tail means missed samples reached that quantile.

| Camera | Supported | Share % | Four % | Checked % | Coupled % | Weighted % | Hit % | Median | P95 | Local % | Fine % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Front | 1,188,051 | 45.8 | 71.1 | 72.3 | 76.2 | 78.5 | 100.0 | 1.07 | 9.86 | 49.2 | 57.7 |
| Left | 273,086 | 9.6 | 70.3 | 72.3 | 77.5 | 78.5 | 100.0 | 0.81 | 17.65 | 64.5 | 89.3 |
| Rear | 645,835 | 29.1 | 84.4 | 84.2 | 86.7 | 86.5 | 100.0 | 0.40 | 8.66 | 71.9 | 80.1 |
| Right | 358,139 | 12.4 | 86.3 | 87.7 | 89.6 | 91.3 | 100.0 | 0.67 | 6.63 | 64.2 | 80.7 |
| Portrait | 344,287 | 21.8 | 60.9 | 61.3 | 62.1 | 64.0 | 100.0 | 1.74 | 17.59 | 46.6 | 63.7 |
| Left oblique | 618,448 | 23.1 | 77.2 | 82.2 | 83.2 | 86.4 | 99.9 | 1.13 | 4.82 | 67.4 | 67.2 |
| Left rear | 489,992 | 19.6 | 56.3 | 58.7 | 62.0 | 64.0 | 100.0 | 1.98 | 14.65 | 56.3 | 69.3 |
| Right rear | 690,985 | 27.4 | 67.7 | 71.6 | 71.1 | 74.1 | 99.9 | 1.82 | 10.01 | 61.5 | 61.8 |
| Right oblique | 559,598 | 20.7 | 60.8 | 71.1 | 70.1 | 74.5 | 99.8 | 1.61 | 7.23 | 51.0 | 53.6 |
| Crown | 670,990 | 24.6 | 61.4 | 71.0 | 71.1 | 75.9 | 100.0 | 1.62 | 7.96 | 59.3 | 60.6 |
| Under jaw | 649,683 | 24.3 | 39.7 | 50.4 | 47.5 | 54.3 | 99.4 | 2.65 | 25.95 | 28.0 | 46.2 |

All valid rays in the visibility fit, including opposed, mixed and undecided evidence, with the largest near, far and missing patches in pixels.

| Camera | All valid | Hit % | Median | P95 | Depth % | Local % | Fine % | Near | Far | Hole |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Front | 2,593,197 | 86.5 | 2.07 | — | 56.6 | 35.2 | 45.2 | 135,390 | 209,599 | 347,390 |
| Left | 2,833,986 | 96.5 | 6.29 | 44.60 | 36.1 | 54.0 | 80.1 | 210,537 | 1,292,001 | 94,819 |
| Rear | 2,215,658 | 99.8 | 0.65 | 17.07 | 76.7 | 57.1 | 69.9 | 131,276 | 202,509 | 1,013 |
| Right | 2,887,179 | 96.9 | 4.64 | 36.37 | 41.2 | 53.9 | 74.1 | 97,513 | 1,343,960 | 84,904 |
| Portrait | 1,580,812 | 85.9 | 6.82 | — | 28.3 | 24.4 | 47.9 | 276,397 | 262,777 | 218,540 |
| Left oblique | 2,674,460 | 86.5 | 3.81 | — | 41.9 | 34.1 | 49.0 | 97,204 | 588,881 | 328,612 |
| Left rear | 2,500,608 | 97.7 | 7.13 | 29.40 | 23.1 | 44.3 | 61.3 | 774,318 | 1,017,869 | 32,900 |
| Right rear | 2,526,382 | 98.4 | 4.97 | 20.37 | 30.6 | 44.4 | 55.7 | 545,814 | 772,073 | 36,528 |
| Right oblique | 2,708,250 | 86.3 | 3.69 | — | 42.3 | 29.9 | 42.5 | 104,039 | 590,008 | 334,729 |
| Crown | 2,726,753 | 87.5 | 4.67 | — | 36.1 | 37.5 | 47.5 | 71,213 | 601,800 | 333,604 |
| Under jaw | 2,676,265 | 95.1 | 5.13 | 72.71 | 30.5 | 24.1 | 46.9 | 785,363 | 360,092 | 100,384 |


## Arun · Replacement sheet

[Private viewer](http://127.0.0.1:5202/?person=arun&target=direct&build=direct-visibility&view=front) · [Source votes](arun/direct-peers.json) · [Baseline and coupled groups](arun/direct-peer-scores.json) · [Edge failures](arun/direct-edges.json) · [Rig and coverage](arun/visibility/direct.json) · [Full scores](arun/visibility/direct-scores.json) · [Weighted groups](arun/visibility/direct-peer-scores.json)

![Arun native support, direct](arun/direct-peers.jpg)

Only the calculations in this table use the supported subset. Four is the original four-camera variant before eye clearance. Hit, median, P95, local and fine describe the visibility fit. A missing tail means missed samples reached that quantile.

| Camera | Supported | Share % | Four % | Checked % | Coupled % | Weighted % | Hit % | Median | P95 | Local % | Fine % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Front | 498,709 | 17.3 | 71.6 | 75.2 | 78.4 | 81.0 | 99.9 | 0.86 | 10.30 | 43.5 | 46.5 |
| Left | 420,325 | 13.1 | 82.7 | 82.7 | 83.0 | 83.1 | 100.0 | 0.74 | 12.26 | 73.1 | 81.1 |
| Rear | 764,401 | 30.5 | 93.0 | 93.1 | 94.4 | 95.2 | 100.0 | 0.51 | 2.82 | 66.5 | 67.3 |
| Right | 528,470 | 16.8 | 92.5 | 92.5 | 93.4 | 93.5 | 100.0 | 0.64 | 3.61 | 73.4 | 69.8 |
| Left oblique | 441,997 | 14.7 | 64.7 | 73.1 | 73.5 | 77.0 | 100.0 | 1.63 | 6.21 | 55.7 | 56.0 |
| Left rear | 849,269 | 30.7 | 72.0 | 73.5 | 73.9 | 75.0 | 99.7 | 1.56 | 14.49 | 52.8 | 53.6 |
| Right rear | 607,393 | 22.5 | 67.4 | 69.4 | 67.0 | 70.5 | 99.9 | 1.84 | 10.77 | 58.0 | 57.9 |
| Right oblique | 643,563 | 21.5 | 63.7 | 68.3 | 68.6 | 71.4 | 99.2 | 1.79 | 6.71 | 40.7 | 45.8 |
| Crown | 344,792 | 13.5 | 46.0 | 58.9 | 56.8 | 61.1 | 100.0 | 2.25 | 21.27 | 55.4 | 61.5 |
| Under jaw | 460,720 | 16.8 | 23.2 | 24.7 | 24.4 | 26.1 | 99.4 | 6.39 | 30.33 | 9.1 | 25.8 |

All valid rays in the visibility fit, including opposed, mixed and undecided evidence, with the largest near, far and missing patches in pixels.

| Camera | All valid | Hit % | Median | P95 | Depth % | Local % | Fine % | Near | Far | Hole |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Front | 2,884,798 | 87.5 | 1.56 | — | 60.9 | 33.5 | 39.5 | 150,914 | 276,104 | 355,036 |
| Left | 3,213,035 | 96.3 | 3.61 | 34.58 | 46.1 | 54.2 | 70.7 | 178,747 | 1,296,586 | 107,964 |
| Rear | 2,504,265 | 99.8 | 0.87 | 15.29 | 79.5 | 55.8 | 60.7 | 12,905 | 255,871 | 2,264 |
| Right | 3,154,349 | 97.2 | 2.56 | 25.37 | 52.4 | 49.6 | 57.4 | 98,263 | 1,013,257 | 83,429 |
| Left oblique | 3,013,539 | 88.1 | 2.89 | — | 50.0 | 31.4 | 41.9 | 133,509 | 488,237 | 302,721 |
| Left rear | 2,770,652 | 96.9 | 5.66 | 24.03 | 32.6 | 38.9 | 46.5 | 723,790 | 778,766 | 65,888 |
| Right rear | 2,697,445 | 94.4 | 5.18 | — | 30.9 | 37.6 | 48.9 | 426,666 | 618,534 | 141,438 |
| Right oblique | 2,989,307 | 88.5 | 3.44 | — | 44.1 | 26.7 | 35.3 | 303,332 | 180,521 | 284,473 |
| Crown | 2,549,933 | 99.0 | 6.96 | 29.95 | 25.6 | 45.0 | 59.7 | 518,333 | 1,041,232 | 16,170 |
| Under jaw | 2,738,216 | 97.1 | 15.91 | 156.64 | 11.6 | 18.8 | 39.1 | 1,262,597 | 609,060 | 43,144 |

[Original checks](checks/peer-scores.txt) · [Boundary-only scores](checks/boundary-groups.txt) · [Orla support](checks/visibility-orla.txt) · [Arun support](checks/visibility-arun.txt) · [Motion and native score output](checks/visibility.txt) · [Profile measurements](checks/front-edges.txt)
