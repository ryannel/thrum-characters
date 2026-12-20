# Orla in clay

[Study and method key](../README.md) · [Capture review](capture.md) · [Full views](views.csv) · [Patches](patches.csv) · [Local regions](regions.csv) · [Evidence groups](support.csv)

The first four rows of each detailed scorecard are independent tests. None passes in full. Depth, local and fine percentages are fractions within 2.896, 0.800 and 0.482 mm at the 62.5 mm pupil span. Median and P95 are absolute range errors in model mm over the original valid rays, with missing hits charged as infinite. Hit P95 uses only covered samples. The normal column is the median angular error. All figures come from the re-imported GLB. The four-view fits reserve all six additional cameras.

![Original and oblique comparison](comparison.jpg)

## Saved evidence

Study 75 is the preserved original. The original depth-disabled control is disabled. The new ablation is off. Percentages use the same fixed rays on every row.
The first four percentages are independent depth tests. Each row uses exactly the same reference for each column. The last four columns show the corresponding local relief test.

| Candidate | Front | Left | Back | Right | Front L | Left L | Back L | Right L |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [legacy](scores/saved/legacy.json) | 42.8 | 36.7 | 22.6 | 37.5 | 32.5 | 52.2 | 44.8 | 47.1 |
| [disabled](scores/saved/disabled.json) | 53.0 | 32.8 | 34.4 | 32.6 | 32.6 | 54.0 | 46.7 | 50.0 |
| [off](scores/saved/off.json) | 59.1 | 32.5 | 42.6 | 34.9 | 39.7 | 63.2 | 54.0 | 58.2 |
| [four](scores/saved/four.json) | 71.4 | 54.5 | 61.8 | 63.6 | 40.8 | 52.5 | 45.5 | 49.4 |
| [poles](scores/saved/poles.json) | 72.2 | 54.5 | 61.8 | 62.9 | 41.1 | 52.6 | 45.6 | 49.1 |
| [ring](scores/saved/ring.json) | 73.2 | 52.6 | 61.5 | 62.1 | 41.1 | 53.1 | 45.6 | 49.6 |
| [ten](scores/saved/ten.json) | 73.3 | 52.7 | 61.5 | 61.5 | 41.3 | 53.1 | 45.7 | 49.4 |
| [ten-checked](scores/saved/ten-checked.json) | 73.3 | 52.7 | 61.5 | 61.5 | 41.3 | 53.1 | 45.7 | 49.4 |

### Detailed ten-view result after the clearance check


| Camera | Valid px | Hit % | Median | P95 | Hit P95 | Depth % | Local % | Fine % | Normal ° |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Front | 2,978,448 | 98.5 | 1.24 | 17.88 | 14.69 | 73.3 | 41.3 | 51.4 | 9.6 |
| Left | 3,435,471 | 98.6 | 2.45 | 26.69 | 24.88 | 52.7 | 53.1 | 67.9 | 10.6 |
| Rear | 2,912,735 | 97.3 | 1.54 | 22.49 | 16.29 | 61.5 | 45.7 | 59.1 | 10.3 |
| Right | 3,462,035 | 99.0 | 1.46 | 17.01 | 16.09 | 61.5 | 49.4 | 57.4 | 9.5 |
| Portrait | 1,869,662 | 98.6 | 1.91 | 22.86 | 20.42 | 64.9 | 46.0 | 59.3 | 11.3 |
| Left oblique | 3,135,939 | 96.7 | 2.25 | 13.70 | 8.62 | 61.3 | 38.5 | 50.4 | 11.1 |
| Left rear | 3,136,635 | 96.2 | 4.85 | 41.63 | 22.13 | 34.0 | 36.6 | 43.4 | 11.2 |
| Right rear | 3,116,868 | 95.5 | 6.53 | 88.15 | 25.52 | 22.4 | 42.4 | 51.0 | 9.5 |
| Right oblique | 3,150,285 | 97.4 | 2.46 | 12.84 | 9.99 | 56.5 | 41.8 | 52.3 | 9.9 |
| Crown | 3,035,053 | 96.2 | 3.84 | 33.20 | 16.98 | 37.4 | 38.5 | 49.5 | 10.8 |
| Under jaw | 2,812,471 | 98.9 | 3.97 | 44.49 | 35.46 | 40.4 | 32.5 | 48.5 | 13.9 |

Every source pixel belongs to background, the one-pixel rim, a depth omission or a valid ray. A miss is a valid ray with no GLB hit. The three patch columns give the largest eight-connected components in pixels, split by sign and missing hits. The last two columns render the entire dressed GLB without the head cut.

| Camera | All px | Background | Rim | No map | Miss | Near | Far | Hole | Full hit % | Full in % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Front | 6,897,904 | 3,907,652 | 10,763 | 1,041 | 45,819 | 154,953 | 149,133 | 19,794 | 99.7 | 71.4 |
| Left | 6,551,792 | 3,105,789 | 9,882 | 650 | 46,434 | 260,524 | 927,222 | 42,024 | 99.8 | 50.1 |
| Rear | 6,584,240 | 3,660,224 | 10,398 | 883 | 79,979 | 416,718 | 292,773 | 68,357 | 99.7 | 55.3 |
| Right | 6,268,416 | 2,795,728 | 9,799 | 854 | 34,942 | 256,583 | 660,038 | 32,664 | 99.8 | 58.9 |
| Portrait | 4,194,304 | 2,315,114 | 9,520 | 8 | 26,240 | 56,394 | 98,098 | 17,257 | 99.9 | 65.0 |
| Left oblique | 6,535,568 | 3,385,554 | 12,503 | 1,572 | 102,877 | 136,220 | 371,248 | 68,431 | 99.1 | 57.5 |
| Left rear | 6,538,272 | 3,388,472 | 11,792 | 1,373 | 119,431 | 844,031 | 541,502 | 72,569 | 98.8 | 33.8 |
| Right rear | 6,059,808 | 2,929,773 | 11,524 | 1,643 | 140,123 | 1,065,472 | 1,133,733 | 97,382 | 98.9 | 22.2 |
| Right oblique | 5,978,400 | 2,814,444 | 12,402 | 1,269 | 81,146 | 303,267 | 446,943 | 34,366 | 99.3 | 52.9 |
| Crown | 7,029,072 | 3,981,623 | 11,374 | 1,022 | 115,613 | 489,884 | 1,105,287 | 54,825 | 99.8 | 38.4 |
| Under jaw | 5,813,040 | 2,990,105 | 9,925 | 539 | 31,748 | 551,865 | 396,193 | 12,078 | 99.1 | 40.4 |

The local tests retain the whole fixed region, including unavailable depth. A dash in a tail means missing samples reached that quantile. The raw counts and matching masks are in [regions.csv](regions.csv) and the score JSON.

| Camera | Region | Pixels | 75 % | Off % | Four % | Ten % | Checked % | Local % | Fine % | Median | P95 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Front | bridge | 56,382 | 59.0 | 65.9 | 95.2 | 92.6 | 92.6 | 56.7 | 63.5 | 1.15 | 3.13 |
| Front | tip | 41,733 | 43.1 | 15.2 | 94.6 | 94.8 | 94.8 | 46.2 | 54.0 | 1.12 | 2.94 |
| Front | wings | 60,416 | 48.9 | 67.3 | 90.9 | 91.6 | 91.6 | 48.5 | 48.9 | 0.88 | 3.96 |
| Front | nostrils | 27,688 | 66.6 | 75.0 | 89.0 | 90.3 | 90.3 | 44.9 | 40.6 | 0.98 | 4.43 |
| Front | lidA | 48,206 | 39.1 | 81.7 | 93.8 | 93.4 | 93.3 | 61.7 | 53.9 | 0.69 | 3.18 |
| Front | lidB | 48,626 | 34.0 | 96.1 | 97.0 | 96.8 | 96.8 | 62.0 | 52.8 | 0.63 | 2.53 |
| Front | lips | 140,141 | 31.7 | 50.2 | 94.0 | 93.9 | 93.9 | 57.9 | 52.8 | 0.71 | 3.19 |
| Portrait | bridge | 37,253 | 63.9 | 27.4 | 89.5 | 91.5 | 91.5 | 57.2 | 70.4 | 1.37 | 3.15 |
| Portrait | tip | 27,554 | 25.9 | 8.5 | 57.1 | 47.3 | 47.3 | 29.5 | 50.6 | 3.05 | 7.12 |
| Portrait | wings | 39,916 | 34.0 | 50.1 | 75.0 | 70.1 | 70.1 | 38.2 | 46.6 | 1.84 | 6.40 |
| Portrait | nostrils | 18,282 | 57.3 | 54.3 | 75.5 | 68.1 | 68.1 | 33.8 | 36.6 | 1.98 | 7.89 |
| Portrait | lidA | 31,606 | 71.8 | 27.7 | 31.2 | 27.8 | 27.6 | 37.1 | 50.5 | 4.49 | 7.93 |
| Portrait | lidB | 31,806 | 72.3 | 66.8 | 64.1 | 62.1 | 62.1 | 28.6 | 47.1 | 2.28 | 4.77 |
| Portrait | lips | 91,988 | 31.9 | 51.6 | 87.3 | 86.1 | 86.1 | 58.9 | 61.9 | 1.14 | 5.48 |
| Portrait | cheeks | 209,798 | 49.5 | 49.2 | 89.6 | 83.0 | 83.0 | 58.6 | 74.3 | 0.94 | 6.68 |
| Portrait | forehead | 307,859 | 24.2 | 61.2 | 85.2 | 83.4 | 83.4 | 70.8 | 73.9 | 1.59 | 4.70 |
| Left | earB | 293,109 | 18.7 | 17.9 | 49.7 | 49.0 | 49.0 | 39.7 | 52.7 | 3.02 | 15.94 |
| Right | earA | 298,182 | 24.7 | 4.1 | 52.1 | 52.3 | 52.3 | 39.5 | 46.1 | 2.54 | 9.61 |
| Left | jaw | 360,601 | 27.2 | 40.2 | 54.5 | 50.3 | 50.3 | 51.1 | 68.8 | 2.84 | 23.21 |
| Right | jaw | 387,348 | 26.9 | 29.3 | 66.0 | 62.2 | 62.2 | 38.2 | 56.0 | 1.76 | 14.52 |
| Under jaw | underside | 418,836 | 7.5 | 7.1 | 26.1 | 30.6 | 30.6 | 28.5 | 50.5 | 6.57 | 24.58 |
| Crown | crown | 556,610 | 38.5 | 42.2 | 47.3 | 49.7 | 49.7 | 51.7 | 55.4 | 2.91 | 8.04 |
| Rear | nape | 1,086,743 | 28.7 | 34.9 | 51.9 | 52.2 | 52.2 | 37.8 | 61.8 | 2.62 | 11.24 |

![Four clay views](saved-clay.jpg)

![Signed error and relief](saved-range.jpg)

[Local enlargements](saved-detail.jpg) · [Complete turnaround](saved-orbit.jpg) · [Original fit](scores/saved/ten.json) · [Checked export](scores/saved/ten-checked.json)

## One portrait and the replacement sheet

The reference front here is the front cell. No extra close depth observation entered these fits.
The first four percentages are independent depth tests. Each row uses exactly the same reference for each column. The last four columns show the corresponding local relief test.

| Candidate | Front | Left | Back | Right | Front L | Left L | Back L | Right L |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [solo](scores/direct/solo.json) | 54.2 | 43.8 | 30.3 | 54.0 | 42.8 | 55.2 | 48.0 | 57.2 |
| [directOff](scores/direct/directOff.json) | 54.5 | 25.0 | 38.8 | 29.7 | 46.0 | 66.9 | 59.0 | 63.8 |
| [directFour](scores/direct/directFour.json) | 70.6 | 49.8 | 56.5 | 57.0 | 43.2 | 53.6 | 46.2 | 53.6 |
| [direct](scores/direct/direct.json) | 69.3 | 48.6 | 56.2 | 55.3 | 42.2 | 53.4 | 46.4 | 50.9 |
| [direct-checked](scores/direct/direct-checked.json) | 69.3 | 48.6 | 56.2 | 55.3 | 42.2 | 53.4 | 46.4 | 50.8 |

### Detailed ten-view result after the clearance check


| Camera | Valid px | Hit % | Median | P95 | Hit P95 | Depth % | Local % | Fine % | Normal ° |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Front | 3,013,137 | 99.1 | 1.10 | 17.47 | 16.75 | 69.3 | 42.2 | 52.6 | 10.0 |
| Left | 3,527,864 | 98.8 | 3.20 | 29.61 | 27.38 | 48.6 | 53.4 | 74.9 | 10.7 |
| Rear | 3,008,100 | 98.3 | 1.99 | 24.72 | 21.69 | 56.2 | 46.4 | 67.5 | 11.1 |
| Right | 3,560,736 | 99.4 | 1.96 | 21.03 | 20.35 | 55.3 | 50.8 | 69.5 | 10.3 |
| Left oblique | 3,226,521 | 96.9 | 2.60 | 18.08 | 12.07 | 54.6 | 41.7 | 55.6 | 11.3 |
| Left rear | 3,227,906 | 96.1 | 6.57 | 46.81 | 28.59 | 29.4 | 41.2 | 53.7 | 11.5 |
| Right rear | 3,232,324 | 96.8 | 8.45 | 63.69 | 37.48 | 17.3 | 43.6 | 58.7 | 10.6 |
| Right oblique | 3,236,922 | 96.0 | 4.01 | 22.37 | 14.29 | 35.8 | 39.2 | 51.2 | 11.2 |
| Crown | 2,386,212 | 98.8 | 6.16 | 31.59 | 26.79 | 26.0 | 48.5 | 61.8 | 12.1 |
| Under jaw | 2,812,320 | 97.6 | 9.07 | 120.04 | 69.58 | 20.9 | 24.8 | 42.4 | 25.4 |

Every source pixel belongs to background, the one-pixel rim, a depth omission or a valid ray. A miss is a valid ray with no GLB hit. The three patch columns give the largest eight-connected components in pixels, split by sign and missing hits. The last two columns render the entire dressed GLB without the head cut.

| Camera | All px | Background | Rim | No map | Miss | Near | Far | Hole | Full hit % | Full in % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Front | 6,762,483 | 3,737,459 | 10,420 | 1,467 | 26,057 | 440,528 | 125,183 | 7,357 | 99.8 | 67.8 |
| Left | 6,625,242 | 3,087,002 | 9,757 | 619 | 42,045 | 262,203 | 1,114,845 | 33,556 | 99.7 | 47.1 |
| Rear | 6,488,001 | 3,468,871 | 10,253 | 777 | 51,510 | 519,217 | 349,498 | 30,442 | 99.7 | 52.0 |
| Right | 6,341,360 | 2,769,805 | 9,920 | 899 | 22,474 | 251,565 | 998,611 | 10,175 | 99.7 | 53.5 |
| Left oblique | 6,514,911 | 3,275,099 | 11,755 | 1,536 | 99,930 | 143,914 | 544,560 | 64,196 | 99.3 | 52.4 |
| Left rear | 6,557,967 | 3,317,920 | 11,455 | 686 | 124,957 | 945,299 | 756,536 | 58,813 | 98.8 | 29.3 |
| Right rear | 6,098,445 | 2,854,305 | 11,081 | 735 | 102,938 | 1,155,086 | 1,294,411 | 53,163 | 99.2 | 16.8 |
| Right oblique | 6,341,360 | 3,091,826 | 11,994 | 618 | 128,869 | 403,555 | 625,042 | 73,593 | 98.8 | 35.7 |
| Crown | 6,185,383 | 3,790,964 | 7,728 | 479 | 29,625 | 573,062 | 948,184 | 11,722 | 98.8 | 26.0 |
| Under jaw | 6,341,360 | 3,518,829 | 9,497 | 714 | 67,428 | 656,155 | 862,536 | 22,508 | 98.7 | 18.8 |

The local tests retain the whole fixed region, including unavailable depth. A dash in a tail means missing samples reached that quantile. The raw counts and matching masks are in [regions.csv](regions.csv) and the score JSON.

| Camera | Region | Pixels | Old % | Off % | Four % | Ten % | Checked % | Local % | Fine % | Median | P95 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Front | bridge | 57,273 | 67.1 | 99.9 | 100.0 | 100.0 | 100.0 | 77.5 | 68.8 | 0.47 | 1.30 |
| Front | tip | 42,541 | 4.8 | 70.9 | 82.0 | 81.5 | 81.5 | 55.9 | 57.3 | 0.84 | 8.06 |
| Front | wings | 61,614 | 52.4 | 64.2 | 86.6 | 86.3 | 86.3 | 46.7 | 48.4 | 0.78 | 5.74 |
| Front | nostrils | 28,300 | 15.4 | 11.5 | 66.1 | 65.5 | 65.5 | 44.1 | 42.6 | 2.03 | 12.12 |
| Front | lidA | 48,030 | 85.9 | 86.6 | 90.9 | 90.7 | 90.7 | 56.9 | 46.9 | 0.80 | 4.44 |
| Front | lidB | 47,654 | 54.3 | 71.5 | 80.2 | 80.1 | 79.5 | 50.4 | 42.1 | 1.15 | 6.02 |
| Front | lips | 142,674 | 52.4 | 19.9 | 84.9 | 84.0 | 84.0 | 58.1 | 53.6 | 1.12 | 4.04 |
| Front | cheeks | 324,410 | 97.8 | 65.7 | 98.3 | 98.8 | 98.8 | 58.6 | 69.2 | 0.44 | 1.66 |
| Front | forehead | 478,542 | 82.2 | 97.4 | 97.4 | 97.4 | 97.4 | 68.3 | 66.5 | 0.46 | 1.62 |
| Left | earB | 297,570 | 40.7 | 3.9 | 48.5 | 48.1 | 48.1 | 39.5 | 57.5 | 3.17 | 13.79 |
| Right | earA | 309,751 | 53.0 | 4.3 | 55.7 | 55.7 | 55.7 | 34.7 | 54.2 | 2.13 | 9.86 |
| Left | jaw | 365,662 | 36.3 | 27.1 | 33.6 | 28.9 | 28.9 | 29.3 | 70.0 | 10.56 | 27.48 |
| Right | jaw | 400,137 | 49.2 | 27.5 | 40.8 | 34.5 | 34.5 | 31.1 | 66.7 | 7.69 | 19.03 |
| Under jaw | underside | 710,254 | 33.2 | 48.4 | 28.8 | 42.1 | 42.1 | 53.1 | 64.1 | 3.71 | 21.49 |
| Crown | crown | 1,481,969 | 21.8 | 18.9 | 20.6 | 29.1 | 29.1 | 66.2 | 75.3 | 5.54 | 11.77 |
| Rear | nape | 1,140,382 | 28.4 | 30.6 | 44.5 | 44.5 | 44.5 | 32.4 | 69.5 | 3.98 | 18.61 |

![Four clay views](direct-clay.jpg)

![Signed error and relief](direct-range.jpg)

[Local enlargements](direct-detail.jpg) · [Complete turnaround](direct-orbit.jpg) · [Original fit](scores/direct/direct.json) · [Checked export](scores/direct/direct-checked.json)

## The transverse section

Width at half the relief above a straight chord, in model mm. Each column gives distance down from the pupil line. The 19 mm column uses the original ±21 mm chord. The others have their own fixed chords in [trace.py](../trace.py). A low tip section can change which ridge dominates. Read the whole profile alongside the region errors.

| Surface | 5 | 12 | **19** | 26 | 31 | 35 | 37 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| portrait native | 15.2 | 17.6 | 19.4 | 21.4 | 24.6 | 28.4 | 29.0 |
| portrait packed | 15.2 | 17.6 | 19.4 | 21.4 | 24.6 | 28.4 | 29.0 |
| turnaround native | 15.0 | 16.8 | 18.2 | 21.8 | 25.4 | 28.8 | 29.6 |
| turnaround packed | 15.0 | 16.8 | 18.2 | 21.8 | 25.4 | 28.8 | 29.6 |
| template | 16.4 | 18.8 | 21.2 | 23.6 | 27.2 | 27.2 | 15.6 |
| onlyX | 17.6 | 20.6 | 23.2 | 27.2 | 31.6 | 31.6 | 17.8 |
| onlyY | 16.2 | 18.4 | 21.0 | 21.6 | 23.8 | 26.2 | 27.2 |
| landmarks | 17.6 | 20.0 | 23.2 | 24.2 | 27.2 | 30.4 | 31.4 |
| landmarks front | 15.2 | 17.6 | 19.4 | 21.4 | 24.6 | 28.4 | 29.0 |
| landmarks atlasFront | 15.0 | 16.8 | 18.2 | 21.8 | 25.4 | 28.8 | 29.6 |
| volume-0.66 | 17.8 | 20.2 | 23.0 | 24.8 | 28.2 | 31.6 | 32.4 |
| volume-0.47 | 17.8 | 20.4 | 23.2 | 25.2 | 29.2 | 32.2 | 33.0 |
| volume-0.35 | 18.0 | 20.6 | 23.4 | 25.8 | 29.8 | 32.6 | 33.2 |
| ears | 18.0 | 20.6 | 23.4 | 25.8 | 29.8 | 32.6 | 33.2 |
| tangent integration | 17.4 | 20.4 | 23.0 | 25.4 | 29.4 | 31.8 | 32.2 |
| margin cage | 17.4 | 20.4 | 23.0 | 25.4 | 29.4 | 31.8 | 32.2 |
| second subdivision | 17.4 | 20.4 | 23.0 | 25.4 | 29.4 | 31.8 | 32.0 |
| detailSearch | 17.4 | 20.4 | 23.0 | 25.4 | 29.4 | 31.8 | 32.0 |
| profileSearch | 17.4 | 20.4 | 23.0 | 25.4 | 29.4 | 31.8 | 32.2 |
| lidSearch | 17.4 | 20.4 | 23.0 | 25.4 | 29.4 | 31.8 | 32.2 |
| lipSearch | 17.4 | 20.4 | 23.0 | 25.4 | 29.4 | 31.8 | 32.2 |
| projectionSearch | 16.8 | 20.4 | 23.2 | 25.2 | 28.8 | 30.8 | 31.2 |
| GLB | 16.8 | 20.4 | 23.2 | 25.2 | 28.8 | 30.8 | 31.2 |
| 75 off · margin cage | 17.0 | 19.8 | 22.4 | 24.0 | 27.6 | 30.4 | 31.4 |
| 75 off · GLB | 15.8 | 19.6 | 22.0 | 23.6 | 26.8 | 29.4 | 30.0 |
| off · GLB | 16.0 | 18.2 | 20.4 | 21.8 | 25.4 | 28.6 | 29.6 |
| four · GLB | 16.4 | 18.2 | 20.0 | 22.4 | 26.2 | 28.6 | 28.6 |
| ten · camera scaffold | 17.6 | 20.0 | 22.6 | 24.4 | 28.2 | 31.2 | 32.0 |
| ten · landmark ranges | 16.6 | 18.8 | 20.6 | 22.2 | 25.6 | 28.0 | 28.6 |
| ten · range cage | 16.2 | 18.6 | 20.4 | 22.6 | 26.0 | 28.2 | 28.4 |
| ten · subdivision | 16.2 | 18.6 | 20.4 | 22.6 | 26.0 | 28.0 | 28.2 |
| ten · fine | 16.6 | 18.4 | 20.2 | 22.6 | 26.2 | 28.2 | 28.4 |
| ten · saved cage | 16.2 | 18.6 | 20.4 | 22.6 | 26.0 | 28.2 | 28.4 |
| ten · saved subdivision | 16.2 | 18.6 | 20.4 | 22.6 | 26.0 | 28.0 | 28.2 |
| ten · export input | 16.6 | 18.4 | 20.2 | 22.6 | 26.2 | 28.2 | 28.4 |
| ten · GLB | 16.6 | 18.4 | 20.2 | 22.6 | 26.2 | 28.2 | 28.4 |
| ten-checked · GLB | 16.6 | 18.4 | 20.2 | 22.6 | 26.2 | 28.2 | 28.4 |
| direct · GLB | 16.2 | 17.4 | 18.8 | 21.2 | 25.0 | 27.6 | 28.0 |
| direct-checked · GLB | 16.2 | 17.4 | 18.8 | 21.2 | 25.0 | 27.6 | 28.0 |
| wide · GLB | 16.0 | 17.4 | 19.2 | 21.0 | 24.6 | 27.2 | 27.8 |

[Native strip and coordinate ablations](section.json) · [Study 75 stages and losses](legacy-trace.json) · [Study 75 without depth](disabled-trace.json) · [New fit](fits/ten.json)

![Profiles and signed relief](section.jpg)

## Sensitivity to an edited depth field

Add and subtract prescribed smooth changes on separate forehead patches. Project each change into the measured depth fields without editing a colour, mask, landmark, normal, pose or depth coefficient. The two columns for each patch compare mean change in the core of the input and exported GLB, in mm. Gain is the least-squares coefficient of the entire measured change, with one meaning exact recovery. The remote P95 measures movement away from both features.

| Fit | Test | Raised in | Out | Gain | Recess in | Out | Gain | Remote P95 | Changed hits |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [legacy](intervention/legacy.json) | Portrait | 2.767 | 0.342 | 0.176 | -1.465 | -0.041 | 0.038 | 0.425 | 18 |
| [legacy](intervention/legacy.json) | Front | 2.770 | 0.342 | 0.176 | -1.462 | -0.041 | 0.038 | 0.427 | 84 |
| [disabled](intervention/disabled.json) | Portrait | 2.767 | 0.000 | 0.000 | -1.465 | 0.000 | 0.000 | 0.000 | 0 |
| [disabled](intervention/disabled.json) | Front | 2.770 | 0.000 | 0.000 | -1.462 | 0.000 | 0.000 | 0.000 | 0 |
| [off](intervention/off.json) | Portrait | 2.767 | 0.000 | 0.000 | -1.465 | 0.000 | 0.000 | 0.000 | 0 |
| [off](intervention/off.json) | Front | 2.770 | 0.000 | 0.000 | -1.462 | 0.000 | 0.000 | 0.000 | 0 |
| [four](intervention/four.json) | Portrait | 2.767 | 2.263 | 0.903 | -1.465 | -0.717 | 0.590 | 0.011 | 0 |
| [four](intervention/four.json) | Front | 2.770 | 2.266 | 0.903 | -1.462 | -0.717 | 0.590 | 0.009 | 0 |
| [ten](intervention/ten.json) | Portrait | 2.767 | 2.248 | 0.894 | -1.465 | -0.710 | 0.582 | 0.009 | 0 |
| [ten](intervention/ten.json) | Front | 2.770 | 2.251 | 0.894 | -1.462 | -0.711 | 0.582 | 0.008 | 0 |

## How supplementary views change agreement

Values are percentage points relative to four views, using the original unmodified exports. The first group adds only the obliques. The second adds only the high and low cameras. The last adds both. A negative value marks a regression. The close portrait is an extra frontal map, with the two frontal weights sharing one vote.
### Saved observations

| Camera | ring D | ring L | ring F | ring hit | poles D | poles L | poles F | poles hit | ten D | ten L | ten F | ten hit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Front | +1.80 | +0.30 | +0.01 | -0.00 | +0.70 | +0.29 | -0.01 | +0.00 | +1.86 | +0.51 | +0.01 | +0.01 |
| Left | -1.91 | +0.57 | +0.10 | +0.00 | -0.01 | +0.07 | -0.02 | -0.01 | -1.80 | +0.59 | +0.09 | -0.00 |
| Rear | -0.26 | +0.07 | +0.08 | +0.01 | +0.00 | +0.04 | +0.02 | +0.00 | -0.27 | +0.11 | +0.08 | +0.02 |
| Right | -1.51 | +0.18 | -0.03 | -0.01 | -0.74 | -0.27 | -0.07 | -0.01 | -2.10 | -0.05 | -0.06 | -0.02 |
| Portrait | -1.29 | -0.16 | +0.10 | -0.01 | -1.06 | -0.28 | -0.01 | +0.00 | -1.93 | -0.40 | +0.08 | -0.01 |
| Left oblique | +3.45 | +0.12 | -0.13 | -0.12 | +0.25 | +0.43 | +0.01 | -0.04 | +3.52 | -1.31 | -0.37 | -0.16 |
| Left rear | +1.71 | +0.01 | -0.16 | -0.16 | +0.09 | +0.01 | +0.05 | +0.08 | +1.79 | +0.04 | -0.10 | -0.08 |
| Right rear | +1.07 | -0.11 | -0.13 | -0.13 | -0.01 | -0.06 | -0.05 | -0.01 | +1.06 | -0.40 | -0.18 | -0.15 |
| Right oblique | +3.90 | -1.09 | -0.26 | -0.16 | +1.69 | +0.43 | +0.12 | -0.01 | +4.83 | -0.72 | -0.16 | -0.15 |
| Crown | +0.05 | +0.62 | +0.03 | -0.00 | +2.33 | +0.76 | +0.14 | -0.00 | +2.06 | +1.28 | +0.14 | +0.01 |
| Under jaw | +0.81 | +1.61 | +0.12 | +0.03 | +1.99 | +1.13 | +0.19 | +0.02 | +2.57 | +2.33 | +0.27 | +0.04 |

### Replacement sheet

| Camera | direct D | direct L | direct F | direct hit |
| --- | ---: | ---: | ---: | ---: |
| Front | -1.30 | -1.04 | -0.11 | -0.00 |
| Left | -1.20 | -0.16 | -0.53 | +0.00 |
| Rear | -0.36 | +0.15 | +0.27 | -0.00 |
| Right | -1.71 | -2.75 | -0.83 | -0.08 |
| Left oblique | +2.56 | +0.69 | -0.42 | -0.13 |
| Left rear | +2.29 | +1.86 | -0.05 | -0.19 |
| Right rear | +1.05 | +1.56 | -0.06 | -0.09 |
| Right oblique | +2.08 | -1.45 | -0.56 | -0.13 |
| Crown | +5.41 | +0.39 | +0.05 | +0.02 |
| Under jaw | +3.37 | -1.35 | +0.00 | -0.04 |

### Evidence behind the saved ten-view fit

Each item is the fraction within the absolute tolerance in that evidence class. Support comes from the source maps before fitting. Mixed rays have both corroborating and contradictory peers. All classes, including unclassified native pixels, remain in the main denominator.

| Camera | Agrees | Unconfirmed | Contradicted | Mixed | Unclassified |
| --- | ---: | ---: | ---: | ---: | ---: |
| Portrait | 89.4% of 756,688 | 73.2% of 263,152 | 26.2% of 391,536 | 55.2% of 347,808 | 44.3% of 110,478 |
| Front | 86.4% of 2,031,456 | 79.8% of 125,792 | 33.8% of 345,040 | 50.2% of 405,232 | 11.0% of 70,928 |
| Left | 91.3% of 684,016 | 69.8% of 705,376 | 16.6% of 1,282,176 | 68.3% of 701,488 | 5.4% of 62,415 |
| Rear | 91.8% of 586,800 | 99.3% of 238,912 | 39.3% of 1,125,568 | 63.7% of 892,336 | 7.9% of 69,119 |
| Right | 94.9% of 557,424 | 78.8% of 700,432 | 33.9% of 1,350,672 | 73.6% of 791,520 | 13.8% of 61,987 |
| Left oblique | 84.5% of 1,045,680 | 45.2% of 203,472 | 36.7% of 530,320 | 57.8% of 1,287,424 | 10.9% of 69,043 |
| Left rear | 66.8% of 941,600 | 8.6% of 697,328 | 17.1% of 766,320 | 35.9% of 669,520 | 7.5% of 61,867 |
| Right rear | 66.2% of 565,344 | 7.6% of 649,152 | 3.3% of 1,047,632 | 29.9% of 794,688 | 6.3% of 60,052 |
| Right oblique | 81.8% of 1,192,752 | 11.0% of 26,176 | 30.0% of 435,840 | 46.3% of 1,427,024 | 13.9% of 68,493 |
| Crown | 65.3% of 914,432 | 31.6% of 448,448 | 8.0% of 957,040 | 47.6% of 641,520 | 18.9% of 73,613 |
| Under jaw | 67.4% of 1,029,200 | 5.7% of 544,880 | 18.8% of 304,496 | 39.9% of 869,488 | 10.8% of 64,407 |

## Swapping captures with the same solver

Every pair of rows uses the same fixed target cameras and depth gauge. The last column is the original close portrait evaluated in the saved frame. That map was withheld from solo, direct, directFour, directOff and wide. The original photograph still supplies identity landmarks. The portrait depth is a training observation for ten, alternative, same and repeat.

| Target | Fit | Front % | Left % | Back % | Right % | High % | Low % | Portrait mm | Portrait % |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| saved | solo | 74.8 | 46.7 | 19.4 | 59.9 | 35.0 | 41.4 | 2.59 | 54.8 |
| saved | direct | 64.3 | 50.5 | 55.0 | 54.9 | 24.6 | 49.1 | 3.63 | 41.7 |
| solo | solo | 74.5 | 51.7 | 62.9 | 57.1 | 36.9 | 44.5 | 2.59 | 54.8 |
| solo | direct | 63.1 | 49.1 | 40.8 | 51.9 | 26.5 | 51.1 | 3.63 | 41.7 |
| direct | solo | 54.2 | 43.8 | 30.3 | 54.0 | 23.5 | 18.8 | 2.59 | 54.8 |
| direct | direct | 69.3 | 48.6 | 56.2 | 55.3 | 26.0 | 20.9 | 3.63 | 41.7 |
| saved | ten | 73.3 | 52.7 | 61.5 | 61.5 | 37.4 | 40.4 | 1.91 | 64.9 |
| saved | alternative | 66.4 | 54.0 | 54.4 | 57.9 | 27.5 | 41.7 | 2.30 | 58.6 |
| alternative | ten | 48.9 | 46.5 | 38.8 | 49.6 | 37.4 | 22.2 | 1.91 | 64.9 |
| alternative | alternative | 60.5 | 50.1 | 53.8 | 57.2 | 47.3 | 23.5 | 2.30 | 58.6 |
| direct | direct | 69.3 | 48.6 | 56.2 | 55.3 | 26.0 | 20.9 | 3.63 | 41.7 |
| direct | wide | 30.0 | 29.1 | 43.6 | 35.4 | 24.9 | 30.4 | 3.53 | 42.5 |
| wide | direct | 33.0 | 27.3 | 55.4 | 38.5 | 45.3 | 24.6 | 3.63 | 41.7 |
| wide | wide | 74.8 | 53.2 | 60.5 | 63.3 | 41.8 | 25.9 | 3.53 | 42.5 |
| saved | direct | 64.3 | 50.5 | 55.0 | 54.9 | 24.6 | 49.1 | 3.63 | 41.7 |
| saved | wide | 40.5 | 32.5 | 43.3 | 40.3 | 48.6 | 24.6 | 3.53 | 42.5 |
| saved | ten | 73.3 | 52.7 | 61.5 | 61.5 | 37.4 | 40.4 | 1.91 | 64.9 |
| saved | same | 65.7 | 55.0 | 59.6 | 62.2 | 29.7 | 41.9 | 2.37 | 58.5 |
| same | ten | 48.0 | 51.4 | 59.1 | 62.3 | 42.1 | 25.9 | 1.91 | 64.9 |
| same | same | 61.6 | 55.5 | 59.0 | 66.3 | 45.1 | 28.9 | 2.37 | 58.5 |
| alternative | alternative | 60.5 | 50.1 | 53.8 | 57.2 | 47.3 | 23.5 | 2.30 | 58.6 |
| alternative | repeat | 58.4 | 46.2 | 51.5 | 57.7 | 48.4 | 21.1 | 2.34 | 57.8 |
| repeat | alternative | 48.0 | 54.5 | 53.8 | 57.5 | 37.2 | 27.4 | 2.30 | 58.6 |
| repeat | repeat | 52.7 | 59.0 | 53.3 | 59.0 | 38.9 | 26.5 | 2.34 | 57.8 |

Reciprocal comparisons have different evidence on their two axes. Improving the fit on a newly generated map can mean that the map is easier to reproduce. The same-source rows, external portrait and spatial error maps are the checks on that interpretation.
## Read-back and eye clearance

These checks were added after seeing a visible piece of an eye below a lower lid. Each follow-up uses the original fit, calibrated landmarks and the same motion rig. Clearance is a lower bound over both analytic insert envelopes and every exterior skin triangle at rest, half and full excursion in five poses. Contact counts in this table are for the resting mesh. Islands are detached visible areas measured in the portrait frame. IoU compares the two visible openings to the two independently measured portrait polygons.

| Parent | Before | After | Island mm² | After | IoU before | IoU after | Gap mm | Store mm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [off](fits/off-checked.json) | 85 | 0 | 0.00 | 0.00 | 0.958 / 0.961 | 0.959 / 0.961 | 0.0127 | 0.000060 |
| [four](fits/four-checked.json) | 2 | 0 | 0.00 | 0.00 | 0.960 / 0.956 | 0.962 / 0.961 | 0.0127 | 0.000060 |
| [ring](fits/ring-checked.json) | 8 | 0 | 0.00 | 0.00 | 0.959 / 0.956 | 0.961 / 0.961 | 0.0127 | 0.000060 |
| [poles](fits/poles-checked.json) | 8 | 0 | 0.00 | 0.00 | 0.959 / 0.957 | 0.961 / 0.961 | 0.0127 | 0.000060 |
| [ten](fits/ten-checked.json) | 8 | 0 | 0.00 | 0.00 | 0.958 / 0.956 | 0.961 / 0.961 | 0.0127 | 0.000060 |
| [alternative](fits/alternative-checked.json) | 62 | 0 | 0.00 | 0.00 | 0.955 / 0.955 | 0.956 / 0.957 | 0.0127 | 0.000060 |
| [solo](fits/solo-checked.json) | 22 | 0 | 0.00 | 0.00 | 0.906 / 0.931 | 0.955 / 0.959 | 0.0127 | 0.000060 |
| [direct](fits/direct-checked.json) | 10 | 0 | 0.00 | 0.00 | 0.902 / 0.908 | 0.955 / 0.959 | 0.0127 | 0.000060 |
| [same](fits/same-checked.json) | 8 | 0 | 0.00 | 0.00 | 0.957 / 0.957 | 0.959 / 0.960 | 0.0127 | 0.000060 |
| [repeat](fits/repeat-checked.json) | 61 | 0 | 0.00 | 0.00 | 0.954 / 0.954 | 0.956 / 0.956 | 0.0127 | 0.000060 |
| [directFour](fits/directFour-checked.json) | 10 | 0 | 0.00 | 0.00 | 0.902 / 0.909 | 0.954 / 0.960 | 0.0127 | 0.000060 |
| [directOff](fits/directOff-checked.json) | 10 | 0 | 0.00 | 0.00 | 0.904 / 0.911 | 0.957 / 0.956 | 0.0127 | 0.000060 |

The original and follow-up exports remain separate. The labels ending in -checked indicate verified eye clearance. These assets still fail the strict real-map tests.

![Eye inserts before and after the clearance correction](eyes.jpg)
