# Which pixels changed their verdict?

[Study](README.md) · [Profile experiment](hull.md) · [Visibility](peers.md) · [Commands](reproduction.md)

A single improvement can conceal two large changes in opposite directions. On Orla’s saved sheet, the ten-view solver brings 1,092,686 front pixels inside the frozen depth tolerance and pushes 184,176 previously accurate rays outside it. One newly failing cluster extends over 74,781 pixels. Both directions matter even when the fraction passing rises by more than 30 points.

## The profile change that cost a third of a region

The two examples below compare the [coverage correction](retention.md) with its immediate successor, the [opposing outlines fit](hull.md). They use the same cameras, cut, source depth and limits. Neither loses any measured intersection. The saved frontal tip falls from 94.98% to 59.56%. On the replacement sheet the rear crown falls from 63.26% to 29.68%. The second region includes 265 unavailable source estimates which count as failures in both percentages.

![Same source, clay before and after the outline constraint, gained and lost pixels](orla/changes.jpg)

A second camera can corroborate an interval or contradict it. A ray can also have both kinds of evidence or neither. The largest columns are eight-connected clusters of new failures in the indicated direction. “Gained” and “lost” refer to depth agreement throughout this page.

| Region | Evidence | Measured | Too near | Too far | Gained | Lost | Largest near | Largest far |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Tip | Every measured ray | 41,733 | 198 | 14,735 | 151 | 14,933 | 113 | 13,512 |
| Tip | Corroborated only | 8,996 | 151 | 386 | 47 | 537 | 113 | 238 |
| Tip | Opposed only | 17,380 | 23 | 10,551 | 97 | 10,574 | 11 | 9,552 |
| Tip | Undecided | 1,031 | 24 | 0 | 7 | 24 | 7 | 0 |
| Tip | Both | 14,326 | 0 | 3,798 | 0 | 3,798 | 0 | 1,488 |
| Crown | Every measured ray | 427,834 | 0 | 144,094 | 361 | 144,094 | 0 | 133,050 |
| Crown | Corroborated only | 9,062 | 0 | 158 | 265 | 158 | 0 | 123 |
| Crown | Opposed only | 143,331 | 0 | 32,642 | 0 | 32,642 | 0 | 7,452 |
| Crown | Undecided | 8,633 | 0 | 5 | 96 | 5 | 0 | 1 |
| Crown | Both | 266,808 | 0 | 111,289 | 0 | 111,289 | 0 | 98,151 |

Of 14,933 new failures at the tip, 537 have independent support and no conflict. The corresponding fraction at the crown is 158 of 144,094. The supported crown gains 265 and loses 158. Evaluating that subset alone would reverse the conclusion. Here are the worst new errors on the two populations, at native pixel centres with zero-based column and row. Values are model mm.

| Region | Population | Pixel | Group | Source | Before | After | After − source |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| Tip | Corroborated only | (1154, 1552) | supported | 89.104 | 91.698 | 98.452 | 9.348 |
| Tip | Every measured ray | (1155, 1552) | uncertain | 89.104 | 91.784 | 98.604 | 9.500 |
| Crown | Corroborated only | (1648, 319) | supported | 44.464 | 45.770 | 39.763 | -4.701 |
| Crown | Every measured ray | (1612, 290) | opposed | 48.263 | 45.409 | 39.701 | -8.562 |

[Exact values and component boxes](orla/changes.json) · [Native support rule](peers.md) · [Render output](checks/change-plate.txt)

## Where the original fit was already right

Compare the two unmodified exports on the original evidence. The checked inserts come later. A newly empty ray was previously within tolerance. The last two columns use only uncontradicted corroborated samples. All changes are in percentage points on that population.

| Person | Camera | Measured | Gained | Lost | Now empty | Largest near | Largest far | All Δ | Supported loss | Supported Δ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Orla | Front | 2,978,448 | 1,092,686 | 184,176 | 435 | 3,887 | 74,781 | +30.50 | 36,901 | +41.20 |
| Orla | Left | 3,435,471 | 789,135 | 236,872 | 0 | 48,871 | 79,490 | +16.08 | 4,944 | +31.78 |
| Orla | Rear | 2,912,735 | 1,311,998 | 178,105 | 11 | 80,756 | 81 | +38.93 | 28 | +72.24 |
| Orla | Right | 3,462,035 | 926,947 | 95,971 | 582 | 24,369 | 21,026 | +24.00 | 6,733 | +24.91 |
| Orla | Portrait | 1,869,662 | 710,573 | 160,976 | 3 | 3,797 | 46,134 | +29.40 | 15,227 | +49.88 |
| Arun | Front | 2,593,197 | 536,477 | 129,102 | 534 | 5,995 | 17,515 | +15.71 | 43,897 | +27.47 |
| Arun | Left | 2,833,986 | 368,283 | 115,985 | 33 | 27,386 | 60,717 | +8.90 | 11,272 | +20.23 |
| Arun | Rear | 2,215,658 | 1,164,834 | 15,075 | 817 | 71 | 6,546 | +51.89 | 4,646 | +49.18 |
| Arun | Right | 2,887,179 | 340,329 | 189,816 | 617 | 2,355 | 132,734 | +5.21 | 6,267 | +13.13 |
| Arun | Portrait | 1,580,812 | 161,689 | 101,670 | 481 | 6,148 | 35,139 | +3.80 | 14,344 | +19.56 |

## What changes when extra cameras enter the solve?

Each pair gives gains and losses against the four-view export on that same sheet. For saved inputs, obliques alone and poles alone can be compared with the joint result. Replacement inputs have the four and ten comparison. Local and fine columns give percentage-point changes for the joint result.

| Person | Sheet | View | Obliques | Poles | All six | Depth Δ | Local Δ | Fine Δ |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Orla | saved | Front | +66,206 / −12,591 | +37,355 / −16,368 | +74,567 / −19,307 | +1.86 | +0.51 | +0.01 |
| Orla | saved | Left | +8,914 / −74,612 | +8,456 / −8,913 | +13,039 / −74,886 | -1.80 | +0.59 | +0.09 |
| Orla | saved | Rear | +26,809 / −34,407 | +633 / −568 | +26,574 / −34,308 | -0.27 | +0.11 | +0.08 |
| Orla | saved | Right | +14,372 / −66,684 | +3,018 / −28,659 | +14,276 / −87,058 | -2.10 | -0.05 | -0.06 |
| Orla | direct | Front | — | — | +42,307 / −81,362 | -1.30 | -1.04 | -0.11 |
| Orla | direct | Left | — | — | +8,893 / −51,102 | -1.20 | -0.16 | -0.53 |
| Orla | direct | Rear | — | — | +28,731 / −39,673 | -0.36 | +0.15 | +0.27 |
| Orla | direct | Right | — | — | +13,517 / −74,417 | -1.71 | -2.75 | -0.83 |
| Arun | saved | Front | +30,142 / −11,750 | +28,301 / −32,244 | +38,641 / −31,966 | +0.26 | +0.70 | -0.06 |
| Arun | saved | Left | +14,893 / −21,110 | +986 / −5,710 | +14,277 / −24,020 | -0.34 | +1.04 | +0.17 |
| Arun | saved | Rear | +9,958 / −33,092 | +2,264 / −2,141 | +9,864 / −31,973 | -1.00 | -0.32 | +0.21 |
| Arun | saved | Right | +11,272 / −28,876 | +3,381 / −9,294 | +10,464 / −33,508 | -0.80 | +1.33 | +0.34 |
| Arun | direct | Front | — | — | +39,709 / −58,009 | -0.63 | -0.09 | -0.04 |
| Arun | direct | Left | — | — | +9,808 / −51,797 | -1.31 | -0.25 | -0.11 |
| Arun | direct | Rear | — | — | +11,213 / −36,451 | -1.01 | +0.12 | -0.01 |
| Arun | direct | Right | — | — | +27,369 / −53,378 | -0.82 | -1.20 | -0.17 |

## Same withheld portrait, changed capture

The range observations for both solves come from the selected sheet alone. Test both against the same close depth in the saved camera. Neither solve uses this close depth.

| Person | Measure | Measured | Gained | Lost | Net Δ | Largest near | Largest far |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Orla | depth | 1,869,662 | 95,310 | 339,097 | -13.04 | 140,036 | 42,328 |
| Orla | local | 1,869,662 | 100,398 | 200,742 | -5.37 | 17,875 | 14,260 |
| Orla | fine | 1,869,662 | 60,734 | 76,935 | -0.87 | 5,088 | 1,185 |
| Arun | depth | 1,580,812 | 59,953 | 62,915 | -0.19 | 4,524 | 15,619 |
| Arun | local | 1,580,812 | 73,826 | 46,537 | +1.73 | 1,409 | 4,313 |
| Arun | fine | 1,580,812 | 53,159 | 32,922 | +1.28 | 1,202 | 719 |

## Full ledgers

The [comparator](transitions.py) reads native signed errors or renders the same GLB again. It checks the exact counts against both original scorecards. Whole-camera records cover absolute depth and both relief bands. Regional records here cover absolute depth. The main scorecards retain all three bands at every visible feature. For local and fine residuals, a missing neighbour can invalidate the filtered measurement. Positive residuals are nearer than the reference and negative ones farther.

Each row partitions the measured rays into unchanged passes, unchanged failures, gains and losses. Each newly failing ray is counted once as near, far or missing. The all-ray rows separately list absent source estimates. Whole-frame statistics divide by measured samples. Fixed regional gates conservatively count unavailable source depths as additional failures. Supported rows exclude unavailable estimates by definition. Regions overlap, so their counts cannot be added.

* [Orla · saved](orla/saved-transitions.csv) has 4,141 rows. [Asset hashes](orla/saved-transitions.json)
* [Orla · direct](orla/direct-transitions.csv) has 1,995 rows. [Asset hashes](orla/direct-transitions.json)
* [Arun · saved](arun/saved-transitions.csv) has 4,106 rows. [Asset hashes](arun/saved-transitions.json)
* [Arun · direct](arun/direct-transitions.csv) has 2,219 rows. [Asset hashes](arun/direct-transitions.json)

[Actual comparisons](checks/transitions.txt) · [Report checks](checks/change-report.txt)
