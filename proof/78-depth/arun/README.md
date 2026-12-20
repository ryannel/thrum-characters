# Arun in clay

[Study and method key](../README.md) · [Capture review](capture.md) · [Full views](views.csv) · [Patches](patches.csv) · [Local regions](regions.csv) · [Evidence groups](support.csv)

The first four rows of each detailed scorecard are independent tests. None passes in full. Depth, local and fine percentages are fractions within 2.896, 0.800 and 0.482 mm at the 62.5 mm pupil span. Median and P95 are absolute range errors in model mm over the original valid rays, with missing hits charged as infinite. Hit P95 uses only covered samples. The normal column is the median angular error. All figures come from the re-imported GLB. The four-view fits reserve all six additional cameras.

![Original and oblique comparison](comparison.jpg)

## Saved evidence

Study 75 is the preserved original. The original depth-disabled control is disabled. The new ablation is off. Percentages use the same fixed rays on every row.

**The historic sheet is geometry-only.** All of its reference views use depth in place of colour. Only the chosen portrait and separately reviewed replacement can supply colour.
The first four percentages are independent depth tests. Each row uses exactly the same reference for each column. The last four columns show the corresponding local relief test.

| Candidate | Front | Left | Back | Right | Front L | Left L | Back L | Right L |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [legacy](scores/saved/legacy.json) | 36.8 | 26.2 | 22.5 | 35.5 | 27.6 | 67.3 | 62.9 | 64.2 |
| [disabled](scores/saved/disabled.json) | 35.4 | 20.4 | 57.0 | 29.9 | 26.6 | 65.0 | 63.7 | 61.6 |
| [off](scores/saved/off.json) | 41.8 | 17.8 | 54.2 | 25.7 | 29.7 | 64.6 | 66.7 | 64.0 |
| [four](scores/saved/four.json) | 52.3 | 35.5 | 75.4 | 41.5 | 31.0 | 53.4 | 57.8 | 53.9 |
| [poles](scores/saved/poles.json) | 52.1 | 35.3 | 75.4 | 41.3 | 31.2 | 53.9 | 57.9 | 54.9 |
| [ring](scores/saved/ring.json) | 53.0 | 35.3 | 74.4 | 40.9 | 31.7 | 54.1 | 56.3 | 54.5 |
| [ten](scores/saved/ten.json) | 52.6 | 35.1 | 74.4 | 40.7 | 31.7 | 54.4 | 57.5 | 55.3 |
| [ten-checked](scores/saved/ten-checked.json) | 52.6 | 35.1 | 74.4 | 40.7 | 31.7 | 54.4 | 57.5 | 55.3 |

### Detailed ten-view result after the clearance check


| Camera | Valid px | Hit % | Median | P95 | Hit P95 | Depth % | Local % | Fine % | Normal ° |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Front | 2,593,197 | 86.3 | 2.54 | — | 15.70 | 52.6 | 31.7 | 44.4 | 14.2 |
| Left | 2,833,986 | 96.5 | 6.17 | 44.12 | 32.86 | 35.1 | 54.4 | 80.2 | 11.4 |
| Rear | 2,215,658 | 99.6 | 0.71 | 16.33 | 15.86 | 74.4 | 57.5 | 71.1 | 10.6 |
| Right | 2,887,179 | 96.8 | 4.68 | 36.99 | 30.06 | 40.7 | 55.3 | 74.2 | 11.4 |
| Portrait | 1,580,812 | 85.7 | 6.94 | — | 21.83 | 28.1 | 23.5 | 47.4 | 13.8 |
| Left oblique | 2,674,460 | 86.4 | 3.96 | — | 15.11 | 40.2 | 34.3 | 49.0 | 14.4 |
| Left rear | 2,500,608 | 97.4 | 7.15 | 30.28 | 24.74 | 22.4 | 46.0 | 61.5 | 12.8 |
| Right rear | 2,526,382 | 98.2 | 4.95 | 20.16 | 17.25 | 30.7 | 46.2 | 56.0 | 10.1 |
| Right oblique | 2,708,250 | 86.1 | 3.77 | — | 13.14 | 41.6 | 29.7 | 42.5 | 13.9 |
| Crown | 2,726,753 | 87.4 | 4.70 | — | 24.88 | 35.4 | 36.0 | 47.3 | 14.8 |
| Under jaw | 2,676,265 | 95.0 | 5.23 | — | 61.55 | 29.7 | 22.2 | 46.6 | 18.0 |

Every source pixel belongs to background, the one-pixel rim, a depth omission or a valid ray. A miss is a valid ray with no GLB hit. The three patch columns give the largest eight-connected components in pixels, split by sign and missing hits. The last two columns render the entire dressed GLB without the head cut.

| Camera | All px | Background | Rim | No map | Miss | Near | Far | Hole | Full hit % | Full in % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Front | 6,708,273 | 4,092,117 | 12,369 | 10,590 | 353,994 | 143,589 | 224,803 | 347,415 | 99.8 | 52.6 |
| Left | 6,931,067 | 4,061,897 | 15,818 | 19,366 | 100,595 | 213,132 | 1,277,749 | 94,819 | 99.8 | 34.6 |
| Rear | 6,615,895 | 4,379,309 | 11,248 | 9,680 | 8,821 | 156,732 | 215,289 | 3,562 | 99.7 | 67.6 |
| Right | 6,497,077 | 3,580,034 | 16,442 | 13,422 | 93,057 | 220,511 | 1,320,781 | 84,904 | 99.8 | 39.7 |
| Portrait | 4,194,304 | 2,604,892 | 7,291 | 1,309 | 225,842 | 366,421 | 260,349 | 218,585 | 99.6 | 27.5 |
| Left oblique | 6,447,441 | 3,746,862 | 14,580 | 11,539 | 363,856 | 110,148 | 611,798 | 328,612 | 99.1 | 44.6 |
| Left rear | 6,564,272 | 4,030,704 | 14,964 | 17,996 | 66,256 | 832,966 | 1,004,644 | 37,529 | 98.1 | 22.2 |
| Right rear | 6,087,055 | 3,531,030 | 16,227 | 13,416 | 44,893 | 539,240 | 770,601 | 40,377 | 98.9 | 30.1 |
| Right oblique | 5,988,346 | 3,254,996 | 14,304 | 10,796 | 376,850 | 112,355 | 579,706 | 334,729 | 99.0 | 41.1 |
| Crown | 6,218,667 | 3,470,007 | 12,597 | 9,310 | 343,554 | 96,200 | 601,071 | 333,604 | 99.6 | 35.5 |
| Under jaw | 6,198,419 | 3,504,544 | 11,795 | 5,815 | 133,887 | 776,976 | 360,066 | 100,412 | 99.0 | 29.7 |

The local tests retain the whole fixed region, including unavailable depth. A dash in a tail means missing samples reached that quantile. The raw counts and matching masks are in [regions.csv](regions.csv) and the score JSON.

| Camera | Region | Pixels | 75 % | Off % | Four % | Ten % | Checked % | Local % | Fine % | Median | P95 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Front | bridge | 42,642 | 45.2 | 35.1 | 39.4 | 44.8 | 44.8 | 34.8 | 61.2 | 3.28 | 7.65 |
| Front | tip | 32,378 | 74.0 | 52.0 | 22.7 | 24.3 | 24.3 | 31.6 | 55.4 | 3.83 | 9.29 |
| Front | wings | 44,491 | 54.8 | 46.4 | 40.6 | 44.1 | 44.1 | 19.6 | 40.7 | 3.13 | 11.23 |
| Front | nostrils | 19,657 | 49.0 | 44.3 | 52.0 | 51.6 | 51.6 | 16.7 | 34.2 | 2.82 | 13.92 |
| Front | lidA | 41,146 | 32.0 | 30.9 | 57.9 | 58.2 | 59.6 | 44.7 | 50.1 | 2.24 | 8.43 |
| Front | lidB | 38,996 | 36.3 | 19.8 | 50.3 | 52.6 | 56.2 | 40.3 | 44.1 | 2.47 | 7.74 |
| Front | lips | 91,196 | 62.8 | 56.9 | 64.5 | 65.6 | 65.6 | 32.0 | 49.7 | 1.81 | 6.00 |
| Portrait | bridge | 25,588 | 58.9 | 76.6 | 94.1 | 88.9 | 88.9 | 68.1 | 73.2 | 1.48 | 3.77 |
| Portrait | tip | 19,401 | 0.1 | 10.7 | 31.2 | 25.2 | 25.2 | 56.8 | 66.3 | 4.29 | 14.18 |
| Portrait | wings | 26,707 | 6.8 | 9.0 | 22.9 | 21.3 | 21.3 | 38.1 | 50.0 | 5.33 | 14.83 |
| Portrait | nostrils | 11,784 | 0.0 | 0.0 | 4.4 | 2.6 | 2.6 | 37.3 | 42.3 | 7.35 | 16.59 |
| Portrait | lidA | 24,475 | 52.6 | 47.6 | 86.1 | 76.0 | 76.7 | 42.1 | 60.6 | 1.49 | 4.63 |
| Portrait | lidB | 23,177 | 66.8 | 39.0 | 86.0 | 83.8 | 84.1 | 43.5 | 54.5 | 1.21 | 4.38 |
| Portrait | lips | 54,270 | 0.0 | 0.1 | 2.5 | 2.0 | 2.0 | 37.5 | 59.5 | 7.49 | 11.65 |
| Portrait | cheeks | 139,266 | 57.2 | 49.1 | 77.7 | 70.1 | 70.1 | 55.7 | 79.3 | 1.65 | 7.83 |
| Portrait | forehead | 204,935 | 47.7 | 45.2 | 60.2 | 55.8 | 55.8 | 52.1 | 74.7 | 2.27 | 17.32 |
| Left | earB | 273,109 | 20.8 | 2.0 | 42.8 | 44.7 | 44.7 | 35.9 | 68.4 | 3.41 | 18.84 |
| Right | earA | 274,974 | 29.1 | 4.8 | 49.0 | 50.5 | 50.5 | 33.5 | 62.0 | 2.83 | 13.48 |
| Left | jaw | 396,937 | 27.9 | 18.2 | 36.7 | 36.0 | 36.0 | 53.3 | 88.5 | 5.95 | 28.77 |
| Right | jaw | 425,022 | 30.8 | 25.2 | 32.7 | 31.9 | 31.9 | 62.8 | 82.3 | 9.81 | 33.31 |
| Under jaw | underside | 599,730 | 19.0 | 28.0 | 27.1 | 28.8 | 28.8 | 32.7 | 59.8 | 5.15 | 27.65 |
| Crown | crown | 585,277 | 24.6 | 41.6 | 30.1 | 32.6 | 32.6 | 53.5 | 64.0 | 4.42 | 9.35 |
| Rear | nape | 897,704 | 29.3 | 37.5 | 67.2 | 66.1 | 66.1 | 48.7 | 68.2 | 1.01 | 19.94 |

![Four clay views](saved-clay.jpg)

![Signed error and relief](saved-range.jpg)

[Local enlargements](saved-detail.jpg) · [Complete turnaround](saved-orbit.jpg) · [Original fit](scores/saved/ten.json) · [Checked export](scores/saved/ten-checked.json)

## One portrait and the replacement sheet

The reference front here is the front cell. No extra close depth observation entered these fits.
The first four percentages are independent depth tests. Each row uses exactly the same reference for each column. The last four columns show the corresponding local relief test.

| Candidate | Front | Left | Back | Right | Front L | Left L | Back L | Right L |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [solo](scores/direct/solo.json) | 48.6 | 35.9 | 52.0 | 41.1 | 27.5 | 50.3 | 55.7 | 45.7 |
| [directOff](scores/direct/directOff.json) | 45.5 | 25.4 | 74.6 | 32.8 | 28.5 | 62.3 | 60.2 | 54.3 |
| [directFour](scores/direct/directFour.json) | 58.2 | 46.7 | 80.0 | 53.9 | 31.1 | 55.3 | 56.3 | 50.9 |
| [direct](scores/direct/direct.json) | 57.5 | 45.3 | 78.9 | 53.1 | 31.0 | 55.1 | 56.4 | 49.7 |
| [direct-checked](scores/direct/direct-checked.json) | 57.5 | 45.3 | 78.9 | 53.1 | 31.0 | 55.1 | 56.4 | 49.7 |

### Detailed ten-view result after the clearance check


| Camera | Valid px | Hit % | Median | P95 | Hit P95 | Depth % | Local % | Fine % | Normal ° |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Front | 2,884,798 | 87.5 | 1.93 | — | 15.53 | 57.5 | 31.0 | 38.9 | 16.8 |
| Left | 3,213,035 | 96.1 | 3.77 | 35.89 | 24.23 | 45.3 | 55.1 | 70.7 | 13.9 |
| Rear | 2,504,265 | 99.7 | 0.81 | 14.69 | 14.34 | 78.9 | 56.4 | 61.1 | 13.5 |
| Right | 3,154,349 | 97.1 | 2.46 | 25.73 | 20.68 | 53.1 | 49.7 | 57.3 | 12.9 |
| Left oblique | 3,013,539 | 88.1 | 2.96 | — | 13.83 | 49.2 | 31.7 | 42.1 | 16.1 |
| Left rear | 2,770,652 | 96.6 | 5.53 | 24.79 | 18.44 | 31.5 | 38.7 | 46.3 | 12.0 |
| Right rear | 2,697,445 | 94.2 | 4.98 | — | 27.09 | 31.5 | 37.5 | 48.8 | 14.8 |
| Right oblique | 2,989,307 | 88.3 | 3.65 | — | 13.16 | 42.3 | 26.3 | 35.3 | 16.5 |
| Crown | 2,549,933 | 99.0 | 6.30 | 30.17 | 27.10 | 26.9 | 45.4 | 59.7 | 13.5 |
| Under jaw | 2,738,216 | 97.1 | 15.03 | 156.88 | 131.50 | 11.6 | 18.7 | 39.3 | 27.0 |

Every source pixel belongs to background, the one-pixel rim, a depth omission or a valid ray. A miss is a valid ray with no GLB hit. The three patch columns give the largest eight-connected components in pixels, split by sign and missing hits. The last two columns render the entire dressed GLB without the head cut.

| Camera | All px | Background | Rim | No map | Miss | Near | Far | Hole | Full hit % | Full in % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Front | 6,652,563 | 3,751,665 | 14,793 | 1,307 | 361,404 | 156,891 | 290,955 | 355,038 | 99.8 | 56.9 |
| Left | 6,917,261 | 3,685,603 | 17,528 | 1,095 | 126,648 | 188,312 | 1,278,718 | 107,964 | 99.5 | 44.3 |
| Rear | 6,630,955 | 4,111,770 | 13,437 | 1,483 | 7,662 | 19,884 | 266,829 | 2,594 | 99.8 | 67.1 |
| Right | 6,555,978 | 3,383,648 | 16,190 | 1,791 | 90,100 | 100,109 | 926,310 | 83,429 | 99.9 | 51.8 |
| Left oblique | 6,398,669 | 3,366,332 | 17,065 | 1,733 | 359,979 | 150,155 | 489,893 | 302,723 | 98.9 | 49.5 |
| Left rear | 6,471,596 | 3,684,022 | 15,302 | 1,620 | 94,931 | 711,211 | 770,253 | 70,394 | 97.5 | 30.9 |
| Right rear | 6,087,330 | 3,370,757 | 17,585 | 1,543 | 156,638 | 425,701 | 607,949 | 144,971 | 97.3 | 31.0 |
| Right oblique | 5,929,416 | 2,923,673 | 15,519 | 917 | 350,441 | 305,959 | 179,952 | 284,473 | 98.4 | 42.3 |
| Crown | 6,370,047 | 3,792,216 | 25,845 | 2,053 | 26,116 | 561,988 | 998,429 | 16,590 | 99.4 | 26.9 |
| Under jaw | 6,242,697 | 3,492,752 | 10,269 | 1,460 | 80,460 | 1,277,553 | 609,890 | 43,420 | 98.9 | 11.1 |

The local tests retain the whole fixed region, including unavailable depth. A dash in a tail means missing samples reached that quantile. The raw counts and matching masks are in [regions.csv](regions.csv) and the score JSON.

| Camera | Region | Pixels | Old % | Off % | Four % | Ten % | Checked % | Local % | Fine % | Median | P95 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Front | bridge | 47,953 | 87.5 | 67.8 | 98.4 | 98.3 | 98.3 | 69.6 | 63.6 | 0.62 | 1.91 |
| Front | tip | 36,311 | 13.3 | 46.3 | 80.4 | 80.4 | 80.4 | 62.4 | 54.2 | 1.10 | 11.88 |
| Front | wings | 49,955 | 44.6 | 42.4 | 68.9 | 68.3 | 68.3 | 34.0 | 37.5 | 1.62 | 11.75 |
| Front | nostrils | 22,058 | 27.4 | 22.5 | 50.0 | 50.6 | 50.6 | 28.3 | 29.4 | 2.86 | 14.90 |
| Front | lidA | 46,593 | 64.1 | 20.9 | 67.6 | 67.1 | 66.9 | 37.8 | 44.1 | 1.70 | 6.17 |
| Front | lidB | 42,610 | 87.8 | 57.2 | 87.9 | 87.2 | 86.7 | 46.8 | 46.7 | 1.21 | 4.22 |
| Front | lips | 102,450 | 27.4 | 30.7 | 34.9 | 35.4 | 35.4 | 27.2 | 37.6 | 4.21 | 8.29 |
| Front | cheeks | 260,913 | 76.3 | 73.7 | 98.3 | 98.2 | 98.2 | 69.6 | 62.4 | 0.50 | 1.76 |
| Front | forehead | 381,296 | 89.2 | 88.0 | 98.6 | 99.2 | 99.2 | 69.9 | 63.3 | 0.54 | 1.73 |
| Left | earB | 301,816 | 51.3 | 3.4 | 56.5 | 56.4 | 56.4 | 42.6 | 59.9 | 1.94 | 12.75 |
| Right | earA | 300,068 | 42.8 | 5.6 | 62.7 | 62.0 | 62.0 | 38.5 | 49.0 | 1.70 | 10.64 |
| Left | jaw | 436,409 | 38.6 | 23.4 | 41.2 | 39.9 | 39.9 | 43.4 | 68.7 | 6.46 | 25.24 |
| Right | jaw | 461,705 | 32.2 | 34.4 | 42.0 | 39.1 | 39.1 | 37.6 | 48.5 | 4.96 | 25.04 |
| Under jaw | underside | 924,360 | 5.4 | 5.9 | 5.5 | 5.6 | 5.6 | 36.9 | 49.2 | 14.28 | 27.99 |
| Crown | crown | 1,343,375 | 23.4 | 20.5 | 24.4 | 32.7 | 32.7 | 67.0 | 77.0 | 4.98 | 10.36 |
| Rear | nape | 1,032,594 | 34.3 | 75.1 | 80.9 | 78.8 | 78.8 | 53.2 | 59.4 | 0.94 | 13.59 |

![Four clay views](direct-clay.jpg)

![Signed error and relief](direct-range.jpg)

[Local enlargements](direct-detail.jpg) · [Complete turnaround](direct-orbit.jpg) · [Original fit](scores/direct/direct.json) · [Checked export](scores/direct/direct-checked.json)

## The transverse section

Width at half the relief above a straight chord, in model mm. Each column gives distance down from the pupil line. The 19 mm column uses the original ±21 mm chord. The others have their own fixed chords in [trace.py](../trace.py). A low tip section can change which ridge dominates. Read the whole profile alongside the region errors.

| Surface | 5 | 12 | **19** | 26 | 31 | 35 | 37 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| portrait native | 16.6 | 19.0 | 21.2 | 24.6 | 33.0 | 36.0 | 34.8 |
| portrait packed | 16.6 | 19.2 | 21.2 | 24.6 | 33.2 | 36.0 | 34.2 |
| turnaround native | 17.0 | 20.2 | 22.2 | 25.2 | 34.6 | 38.6 | 37.8 |
| turnaround packed | 17.0 | 20.0 | 22.2 | 25.2 | 34.4 | 38.4 | 37.6 |
| template | 16.4 | 19.6 | 23.6 | 24.4 | 27.2 | 29.6 | 30.4 |
| onlyX | 15.4 | 19.6 | 24.8 | 27.4 | 32.0 | 36.6 | 37.8 |
| onlyY | 16.4 | 20.6 | 22.6 | 24.0 | 27.2 | 29.6 | 30.2 |
| landmarks | 15.8 | 21.0 | 24.4 | 27.8 | 32.6 | 36.6 | 37.8 |
| landmarks front | 16.6 | 19.2 | 21.2 | 24.6 | 33.2 | 36.0 | 34.2 |
| landmarks atlasFront | 17.0 | 20.0 | 22.2 | 25.2 | 34.4 | 38.4 | 37.6 |
| volume-0.66 | 15.8 | 21.2 | 24.4 | 28.4 | 33.4 | 37.0 | 38.2 |
| volume-0.47 | 16.2 | 21.4 | 24.2 | 28.8 | 33.8 | 37.0 | 38.0 |
| volume-0.35 | 16.4 | 21.4 | 23.8 | 28.6 | 33.4 | 36.6 | 37.2 |
| ears | 16.4 | 21.4 | 23.8 | 28.6 | 33.4 | 36.6 | 37.2 |
| tangent integration | 16.0 | 20.6 | 23.4 | 27.8 | 33.0 | 35.8 | 36.4 |
| margin cage | 16.0 | 20.6 | 23.4 | 27.8 | 33.0 | 35.8 | 36.4 |
| second subdivision | 16.0 | 20.6 | 23.4 | 27.8 | 32.6 | 35.8 | 36.4 |
| detailSearch | 15.6 | 20.4 | 23.4 | 27.4 | 32.6 | 35.8 | 36.2 |
| profileSearch | 15.6 | 20.4 | 23.4 | 27.4 | 32.6 | 35.8 | 36.2 |
| lidSearch | 15.6 | 20.4 | 23.4 | 27.4 | 32.6 | 35.8 | 36.2 |
| lipSearch | 15.6 | 20.4 | 23.4 | 27.4 | 32.6 | 35.8 | 36.2 |
| projectionSearch | 15.6 | 20.4 | 23.6 | 27.4 | 32.8 | 36.2 | 36.4 |
| GLB | 15.6 | 20.4 | 23.6 | 27.4 | 32.8 | 36.2 | 36.4 |
| 75 off · margin cage | 15.6 | 21.0 | 24.4 | 28.4 | 33.2 | 37.0 | 37.8 |
| 75 off · GLB | 15.4 | 20.6 | 24.4 | 27.8 | 33.2 | 37.2 | 37.8 |
| off · GLB | 16.8 | 21.8 | 24.4 | 27.4 | 32.2 | 35.8 | 36.2 |
| four · GLB | 15.4 | 21.4 | 23.8 | 27.4 | 32.4 | 36.0 | 36.6 |
| ten · camera scaffold | 15.8 | 21.2 | 24.8 | 28.6 | 33.6 | 37.2 | 38.2 |
| ten · landmark ranges | 14.8 | 20.8 | 23.8 | 27.8 | 32.6 | 36.4 | 37.4 |
| ten · range cage | 14.8 | 21.0 | 23.6 | 26.6 | 31.8 | 35.6 | 36.2 |
| ten · subdivision | 14.8 | 21.0 | 23.4 | 26.6 | 31.8 | 35.6 | 36.2 |
| ten · fine | 14.8 | 21.0 | 23.2 | 26.8 | 32.4 | 36.0 | 36.6 |
| ten · saved cage | 14.8 | 21.0 | 23.6 | 26.6 | 31.8 | 35.6 | 36.2 |
| ten · saved subdivision | 14.8 | 21.0 | 23.4 | 26.6 | 31.8 | 35.6 | 36.2 |
| ten · export input | 14.8 | 21.0 | 23.2 | 26.8 | 32.4 | 36.0 | 36.6 |
| ten · GLB | 14.8 | 21.0 | 23.2 | 26.8 | 32.4 | 36.0 | 36.6 |
| ten-checked · GLB | 14.8 | 21.0 | 23.2 | 26.8 | 32.4 | 36.0 | 36.6 |
| direct · GLB | 16.0 | 20.8 | 22.4 | 26.8 | 33.4 | 36.4 | 36.2 |
| direct-checked · GLB | 16.0 | 20.8 | 22.4 | 26.8 | 33.4 | 36.4 | 36.2 |
| wide · GLB | 16.6 | 20.4 | 20.6 | 24.8 | 30.2 | 33.0 | 33.2 |

[Native strip and coordinate ablations](section.json) · [Study 75 stages and losses](legacy-trace.json) · [Study 75 without depth](disabled-trace.json) · [New fit](fits/ten.json)

![Profiles and signed relief](section.jpg)

## Sensitivity to an edited depth field

Add and subtract prescribed smooth changes on separate forehead patches. Project each change into the measured depth fields without editing a colour, mask, landmark, normal, pose or depth coefficient. The two columns for each patch compare mean change in the core of the input and exported GLB, in mm. Gain is the least-squares coefficient of the entire measured change, with one meaning exact recovery. The remote P95 measures movement away from both features.

| Fit | Test | Raised in | Out | Gain | Recess in | Out | Gain | Remote P95 | Changed hits |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [legacy](intervention/legacy.json) | Portrait | 2.778 | 0.248 | 0.137 | -1.663 | -0.236 | 0.215 | 0.206 | 30 |
| [legacy](intervention/legacy.json) | Front | 2.778 | 0.250 | 0.137 | -1.675 | -0.236 | 0.215 | 0.205 | 33 |
| [disabled](intervention/disabled.json) | Portrait | 2.778 | 0.000 | 0.000 | -1.663 | 0.000 | 0.000 | 0.000 | 0 |
| [disabled](intervention/disabled.json) | Front | 2.778 | 0.000 | 0.000 | -1.675 | 0.000 | 0.000 | 0.000 | 0 |
| [off](intervention/off.json) | Portrait | 2.778 | 0.000 | 0.000 | -1.663 | 0.000 | 0.000 | 0.000 | 0 |
| [off](intervention/off.json) | Front | 2.778 | 0.000 | 0.000 | -1.675 | 0.000 | 0.000 | 0.000 | 0 |
| [four](intervention/four.json) | Portrait | 2.778 | 2.227 | 0.886 | -1.663 | -0.743 | 0.579 | 0.009 | 0 |
| [four](intervention/four.json) | Front | 2.778 | 2.227 | 0.886 | -1.675 | -0.745 | 0.579 | 0.008 | 0 |
| [ten](intervention/ten.json) | Portrait | 2.778 | 2.218 | 0.873 | -1.663 | -0.764 | 0.589 | 0.008 | 0 |
| [ten](intervention/ten.json) | Front | 2.778 | 2.218 | 0.873 | -1.675 | -0.766 | 0.588 | 0.008 | 0 |

## How supplementary views change agreement

Values are percentage points relative to four views, using the original unmodified exports. The first group adds only the obliques. The second adds only the high and low cameras. The last adds both. A negative value marks a regression. The close portrait is an extra frontal map, with the two frontal weights sharing one vote.
### Saved observations

| Camera | ring D | ring L | ring F | ring hit | poles D | poles L | poles F | poles hit | ten D | ten L | ten F | ten hit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Front | +0.71 | +0.74 | +0.07 | -0.01 | -0.15 | +0.22 | -0.08 | -0.01 | +0.26 | +0.70 | -0.06 | -0.01 |
| Left | -0.22 | +0.70 | +0.14 | +0.01 | -0.17 | +0.53 | +0.05 | +0.00 | -0.34 | +1.04 | +0.17 | +0.01 |
| Rear | -1.04 | -1.50 | +0.25 | -0.00 | +0.01 | +0.09 | +0.00 | -0.00 | -1.00 | -0.32 | +0.21 | +0.00 |
| Right | -0.61 | +0.54 | +0.11 | +0.02 | -0.20 | +0.92 | +0.26 | +0.02 | -0.80 | +1.33 | +0.34 | +0.04 |
| Portrait | -1.19 | -0.13 | -0.06 | -0.01 | -1.26 | -0.45 | -0.38 | -0.01 | -1.98 | -0.47 | -0.34 | -0.01 |
| Left oblique | +2.11 | +0.12 | -0.19 | -0.17 | +0.11 | +0.65 | +0.21 | +0.08 | +1.68 | +0.26 | -0.12 | -0.09 |
| Left rear | +1.37 | -0.09 | -0.17 | -0.18 | -0.08 | +0.13 | +0.24 | +0.07 | +1.25 | +0.01 | +0.01 | -0.11 |
| Right rear | +1.89 | +0.43 | +0.01 | -0.03 | +0.17 | +0.10 | +0.11 | +0.03 | +1.89 | +0.45 | +0.08 | -0.01 |
| Right oblique | +2.64 | +0.32 | -0.14 | -0.18 | +1.29 | +0.20 | +0.05 | +0.23 | +3.41 | +0.50 | -0.06 | +0.03 |
| Crown | +1.06 | +0.63 | -0.00 | -0.00 | +2.59 | +0.85 | -0.01 | +0.00 | +3.12 | +1.29 | +0.04 | +0.01 |
| Under jaw | +1.40 | +0.32 | +0.26 | -0.00 | +2.07 | +1.00 | +0.35 | +0.13 | +3.31 | +1.05 | +0.47 | +0.11 |

### Replacement sheet

| Camera | direct D | direct L | direct F | direct hit |
| --- | ---: | ---: | ---: | ---: |
| Front | -0.63 | -0.09 | -0.04 | +0.01 |
| Left | -1.31 | -0.25 | -0.11 | -0.02 |
| Rear | -1.01 | +0.12 | -0.01 | +0.01 |
| Right | -0.82 | -1.20 | -0.17 | -0.02 |
| Left oblique | +2.72 | +0.22 | -0.27 | -0.27 |
| Left rear | +1.01 | -0.73 | -0.39 | -0.15 |
| Right rear | +1.33 | -0.07 | -0.15 | +0.01 |
| Right oblique | +2.06 | -0.09 | -0.23 | -0.33 |
| Crown | +4.57 | +0.04 | -0.00 | +0.01 |
| Under jaw | +0.40 | +0.02 | +0.08 | +0.03 |

### Evidence behind the saved ten-view fit

Each item is the fraction within the absolute tolerance in that evidence class. Support comes from the source maps before fitting. Mixed rays have both corroborating and contradictory peers. All classes, including unclassified native pixels, remain in the main denominator.

| Camera | Agrees | Unconfirmed | Contradicted | Mixed | Unclassified |
| --- | ---: | ---: | ---: | ---: | ---: |
| Portrait | 58.7% of 345,920 | 12.2% of 469,840 | 12.1% of 331,840 | 34.8% of 334,624 | 27.8% of 98,588 |
| Front | 72.0% of 1,212,416 | 38.4% of 298,592 | 19.1% of 326,608 | 44.2% of 703,728 | 4.1% of 51,853 |
| Left | 73.7% of 295,200 | 60.9% of 428,960 | 17.4% of 1,581,904 | 52.9% of 455,312 | 0.2% of 72,610 |
| Rear | 85.0% of 688,256 | 94.2% of 346,016 | 57.4% of 723,584 | 76.5% of 412,736 | 14.1% of 45,066 |
| Right | 88.2% of 387,312 | 62.3% of 360,080 | 15.1% of 1,342,768 | 56.6% of 714,400 | 2.5% of 82,619 |
| Left oblique | 81.9% of 609,456 | 25.0% of 51,824 | 12.7% of 838,720 | 40.4% of 1,119,968 | 6.1% of 54,492 |
| Left rear | 58.5% of 492,976 | 4.6% of 553,328 | 10.0% of 884,832 | 30.1% of 510,992 | 5.9% of 58,480 |
| Right rear | 70.9% of 707,600 | 9.3% of 392,480 | 9.7% of 753,664 | 26.0% of 608,528 | 9.1% of 64,110 |
| Right oblique | 70.8% of 562,448 | 31.6% of 168,656 | 20.0% of 679,344 | 43.2% of 1,235,440 | 5.7% of 62,362 |
| Crown | 70.0% of 665,792 | 45.7% of 116,976 | 5.5% of 1,013,952 | 43.6% of 877,472 | 10.7% of 52,561 |
| Under jaw | 50.2% of 657,616 | 26.4% of 922,816 | 7.7% of 558,912 | 35.6% of 485,392 | 9.1% of 51,529 |

## Swapping captures with the same solver

Every pair of rows uses the same fixed target cameras and depth gauge. The last column is the original close portrait evaluated in the saved frame. That map was withheld from solo, direct, directFour, directOff and wide. The original photograph still supplies identity landmarks. The portrait depth is a training observation for ten, alternative, same and repeat.

| Target | Fit | Front % | Left % | Back % | Right % | High % | Low % | Portrait mm | Portrait % |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| saved | solo | 56.4 | 34.2 | 73.1 | 40.5 | 38.6 | 28.9 | 7.66 | 22.9 |
| saved | direct | 46.7 | 29.7 | 52.3 | 40.8 | 37.8 | 30.4 | 7.91 | 22.7 |
| solo | solo | 56.7 | 34.2 | 75.5 | 41.4 | 39.2 | 29.3 | 7.66 | 22.9 |
| solo | direct | 46.7 | 29.6 | 40.0 | 42.4 | 38.1 | 30.5 | 7.91 | 22.7 |
| direct | solo | 48.6 | 35.9 | 52.0 | 41.1 | 20.8 | 10.1 | 7.66 | 22.9 |
| direct | direct | 57.5 | 45.3 | 78.9 | 53.1 | 26.9 | 11.6 | 7.91 | 22.7 |
| saved | ten | 52.6 | 35.1 | 74.4 | 40.7 | 35.3 | 29.7 | 6.94 | 28.1 |
| saved | alternative | 44.9 | 29.7 | 23.2 | 41.6 | 36.2 | 32.5 | 7.61 | 27.8 |
| alternative | ten | 48.6 | 33.4 | 28.7 | 40.4 | 19.4 | 10.9 | 6.94 | 28.1 |
| alternative | alternative | 56.5 | 44.1 | 77.7 | 51.7 | 21.4 | 12.1 | 7.61 | 27.8 |
| direct | direct | 57.5 | 45.3 | 78.9 | 53.1 | 26.9 | 11.6 | 7.91 | 22.7 |
| direct | wide | 37.8 | 41.5 | 77.7 | 46.5 | 27.0 | 9.8 | 7.36 | 21.8 |
| wide | direct | 39.8 | 51.9 | 74.8 | 54.2 | 48.2 | 5.6 | 7.91 | 22.7 |
| wide | wide | 57.7 | 50.9 | 81.7 | 60.4 | 51.3 | 5.3 | 7.36 | 21.8 |
| saved | direct | 46.7 | 29.7 | 52.3 | 40.8 | 37.8 | 30.4 | 7.91 | 22.7 |
| saved | wide | 43.9 | 24.8 | 49.9 | 41.4 | 32.6 | 22.7 | 7.36 | 21.8 |

Reciprocal comparisons have different evidence on their two axes. Improving the fit on a newly generated map can mean that the map is easier to reproduce. The same-source rows, external portrait and spatial error maps are the checks on that interpretation.
## Read-back and eye clearance

These checks were added after seeing a visible piece of an eye below a lower lid. Each follow-up uses the original fit, calibrated landmarks and the same motion rig. Clearance is a lower bound over both analytic insert envelopes and every exterior skin triangle at rest, half and full excursion in five poses. Contact counts in this table are for the resting mesh. Islands are detached visible areas measured in the portrait frame. IoU compares the two visible openings to the two independently measured portrait polygons.

| Parent | Before | After | Island mm² | After | IoU before | IoU after | Gap mm | Store mm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [off](fits/off-checked.json) | 54 | 0 | 0.00 | 0.00 | 0.935 / 0.923 | 0.915 / 0.923 | 0.0134 | 0.000060 |
| [four](fits/four-checked.json) | 186 | 0 | 41.07 | 0.00 | 0.934 / 0.680 | 0.943 / 0.933 | 0.0131 | 0.000060 |
| [ring](fits/ring-checked.json) | 126 | 0 | 23.11 | 0.00 | 0.735 / 0.627 | 0.939 / 0.934 | 0.0131 | 0.000060 |
| [poles](fits/poles-checked.json) | 127 | 0 | 24.23 | 0.00 | 0.739 / 0.627 | 0.942 / 0.935 | 0.0131 | 0.000060 |
| [ten](fits/ten-checked.json) | 146 | 0 | 27.24 | 0.00 | 0.737 / 0.613 | 0.939 / 0.935 | 0.0131 | 0.000060 |
| [alternative](fits/alternative-checked.json) | 0 | 0 | 0.00 | 0.00 | 0.931 / 0.923 | 0.945 / 0.937 | 0.0131 | 0.000060 |
| [solo](fits/solo-checked.json) | 247 | 0 | 45.97 | 0.00 | 0.908 / 0.651 | 0.939 / 0.935 | 0.0131 | 0.000060 |
| [direct](fits/direct-checked.json) | 0 | 0 | 0.00 | 0.00 | 0.921 / 0.925 | 0.941 / 0.935 | 0.0131 | 0.000060 |
| [directFour](fits/directFour-checked.json) | 0 | 0 | 0.00 | 0.00 | 0.921 / 0.926 | 0.938 / 0.935 | 0.0131 | 0.000060 |
| [directOff](fits/directOff-checked.json) | 87 | 0 | 0.00 | 0.00 | 0.931 / 0.927 | 0.939 / 0.936 | 0.0131 | 0.000060 |

The original and follow-up exports remain separate. The labels ending in -checked indicate verified eye clearance. These assets still fail the strict real-map tests.

![Eye inserts before and after the clearance correction](eyes.jpg)
