# Missing measurements and visibility

[Study](README.md) · [Full accounting](missing.csv) · [Method](missing.py)

The default comparison uses every triangle of the exported skin down to a fixed neck cut, plus both eye inserts. It compares all valid source rays, including the long neck visible in some colour cells. The alternative renders every triangle of the dressed file, including the rest of the skin, suit and boots. Both use identical poses, samples, depth scales, masks and limits. A low camera can see clothing in front of the chin. A full export can therefore cover more rays and be less accurate.

## Where did the missed rays go?

Every missing ray belongs to one of three disjoint groups. Skin hits only the omitted lower skin. Other hits another exported part. Empty still sees no triangle in the full model. Rescued counts the subset of previously missing samples within the depth limit on that full export. Replaced counts previously covered samples whose depth changes by more than 0.001 mm in the full render. All rows use the checked ten-view exports.

| Subject | Set | View | Miss | Skin | Other | Empty | Rescued | Replaced | Cut % | Full % |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [orla](orla/saved-misses.json) | saved | Front | 45,819 | 7 | 36,003 | 9,809 | 12 | 227,156 | 73.3 | 71.4 |
| [orla](orla/saved-misses.json) | saved | Left | 46,434 | 0 | 40,638 | 5,796 | 0 | 365,900 | 52.7 | 50.1 |
| [orla](orla/saved-misses.json) | saved | Rear | 79,979 | 0 | 69,971 | 10,008 | 0 | 623,147 | 61.5 | 55.3 |
| [orla](orla/saved-misses.json) | saved | Right | 34,942 | 0 | 29,390 | 5,552 | 0 | 348,839 | 61.5 | 58.9 |
| [orla](orla/saved-misses.json) | saved | Crown | 115,613 | 49 | 108,570 | 6,994 | 3,111 | 237,990 | 37.4 | 38.4 |
| [orla](orla/saved-misses.json) | saved | Under jaw | 31,748 | 0 | 6,738 | 25,010 | 0 | 324,657 | 40.4 | 40.4 |
| [orla](orla/direct-misses.json) | direct | Front | 26,057 | 1,818 | 17,667 | 6,572 | 0 | 200,279 | 69.3 | 67.8 |
| [orla](orla/direct-misses.json) | direct | Left | 42,045 | 0 | 31,664 | 10,381 | 0 | 356,220 | 48.6 | 47.1 |
| [orla](orla/direct-misses.json) | direct | Rear | 51,510 | 0 | 43,932 | 7,578 | 0 | 627,098 | 56.2 | 52.0 |
| [orla](orla/direct-misses.json) | direct | Right | 22,474 | 0 | 13,326 | 9,148 | 0 | 323,016 | 55.3 | 53.5 |
| [orla](orla/direct-misses.json) | direct | Crown | 29,625 | 0 | 813 | 28,812 | 0 | 16,045 | 26.0 | 26.0 |
| [orla](orla/direct-misses.json) | direct | Under jaw | 67,428 | 0 | 31,165 | 36,263 | 0 | 1,040,022 | 20.9 | 18.8 |
| [arun](arun/saved-misses.json) | saved | Front | 353,994 | 161,036 | 187,387 | 5,571 | 2,199 | 26,692 | 52.6 | 52.6 |
| [arun](arun/saved-misses.json) | saved | Left | 100,595 | 660 | 95,661 | 4,274 | 0 | 166,609 | 35.1 | 34.6 |
| [arun](arun/saved-misses.json) | saved | Rear | 8,821 | 0 | 1,441 | 7,380 | 0 | 300,243 | 74.4 | 67.6 |
| [arun](arun/saved-misses.json) | saved | Right | 93,057 | 3,078 | 84,114 | 5,865 | 24 | 131,912 | 40.7 | 39.7 |
| [arun](arun/saved-misses.json) | saved | Crown | 343,554 | 173,894 | 159,710 | 9,950 | 2,175 | 3,584 | 35.4 | 35.5 |
| [arun](arun/saved-misses.json) | saved | Under jaw | 133,887 | 18,333 | 87,871 | 27,683 | 3 | 401,066 | 29.7 | 29.7 |
| [arun](arun/direct-misses.json) | direct | Front | 361,404 | 165,717 | 190,758 | 4,929 | 102 | 28,582 | 57.5 | 56.9 |
| [arun](arun/direct-misses.json) | direct | Left | 126,648 | 1,932 | 109,616 | 15,100 | 0 | 178,038 | 45.3 | 44.3 |
| [arun](arun/direct-misses.json) | direct | Rear | 7,662 | 0 | 3,440 | 4,222 | 0 | 358,757 | 78.9 | 67.1 |
| [arun](arun/direct-misses.json) | direct | Right | 90,100 | 4,149 | 81,931 | 4,020 | 2,310 | 148,817 | 53.1 | 51.8 |
| [arun](arun/direct-misses.json) | direct | Crown | 26,116 | 0 | 10,568 | 15,548 | 0 | 91 | 26.9 | 26.9 |
| [arun](arun/direct-misses.json) | direct | Under jaw | 80,460 | 0 | 51,659 | 28,801 | 0 | 751,838 | 11.6 | 11.1 |

## Agreement where another view supports the observation

The full score includes every pixel. This second diagnostic selects the subset with corroborating evidence from at least one sufficiently different camera and no first-hit contradiction. The support decision is made on complete solver-grid cells before a fit. Its labels are expanded to the native pixel grid. The depth and error samples themselves are native. A hidden point behind another surface is inconclusive. The [classification](support.py) treats two frontal observations as a single direction.

Share refers to the percentage of all valid samples in the view. Prior is the original solver for saved inputs and the checked four-view candidate for the one-portrait set. Depth, local and fine show the corresponding checked ten-view fractions in percent. Median and P95 use model mm. Corroboration is conditional on the poses and depth calibration. Shared systematic errors can survive it.

| Subject | Set | View | Supported | Share | Prior | Depth | Local | Fine | Hit | Median | P95 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| orla | saved | Front | 2,031,456 | 68.2 | 44.3 | 86.4 | 52.4 | 59.2 | 100.0 | 0.95 | 6.00 |
| orla | saved | Left | 684,016 | 19.9 | 60.8 | 91.3 | 67.2 | 73.1 | 99.7 | 0.45 | 13.15 |
| orla | saved | Rear | 586,800 | 20.1 | 21.9 | 91.8 | 72.2 | 70.5 | 98.1 | 0.46 | 8.55 |
| orla | saved | Right | 557,424 | 16.1 | 70.0 | 94.9 | 74.2 | 63.7 | 100.0 | 0.48 | 2.93 |
| orla | saved | Crown | 914,432 | 30.1 | 38.8 | 65.3 | 52.1 | 55.6 | 100.0 | 2.03 | 6.24 |
| orla | saved | Under jaw | 1,029,200 | 36.6 | 28.7 | 67.4 | 33.9 | 52.8 | 99.6 | 1.97 | 19.41 |
| orla | direct | Front | 658,496 | 21.9 | 83.4 | 85.3 | 52.1 | 54.1 | 100.0 | 0.66 | 9.99 |
| orla | direct | Left | 503,408 | 14.3 | 96.3 | 96.3 | 86.6 | 84.9 | 100.0 | 0.36 | 1.59 |
| orla | direct | Rear | 369,904 | 12.3 | 99.8 | 99.8 | 93.1 | 86.7 | 100.0 | 0.43 | 1.91 |
| orla | direct | Right | 522,288 | 14.7 | 94.1 | 94.3 | 83.9 | 79.4 | 100.0 | 0.38 | 3.98 |
| orla | direct | Crown | 355,952 | 14.9 | 49.9 | 63.7 | 58.0 | 70.3 | 100.0 | 2.15 | 6.93 |
| orla | direct | Under jaw | 340,048 | 12.1 | 36.9 | 39.5 | 9.9 | 32.6 | 99.2 | 5.17 | 62.11 |
| arun | saved | Front | 1,212,416 | 46.8 | 44.6 | 72.1 | 43.4 | 56.9 | 100.0 | 1.38 | 10.51 |
| arun | saved | Left | 295,200 | 10.4 | 53.2 | 73.7 | 69.8 | 89.7 | 100.0 | 1.48 | 18.42 |
| arun | saved | Rear | 688,256 | 31.1 | 33.5 | 85.0 | 75.2 | 81.0 | 100.0 | 0.39 | 10.05 |
| arun | saved | Right | 387,312 | 13.4 | 74.2 | 88.2 | 69.4 | 81.7 | 100.0 | 0.73 | 8.47 |
| arun | saved | Crown | 665,792 | 24.4 | 25.0 | 70.1 | 60.2 | 60.8 | 100.0 | 1.96 | 8.66 |
| arun | saved | Under jaw | 657,616 | 24.6 | 39.9 | 50.2 | 24.9 | 46.5 | 99.8 | 2.88 | 24.90 |
| arun | direct | Front | 550,960 | 19.1 | 74.8 | 77.9 | 42.5 | 47.0 | 100.0 | 1.01 | 10.56 |
| arun | direct | Left | 465,440 | 14.5 | 83.3 | 83.3 | 75.9 | 81.8 | 100.0 | 0.63 | 12.46 |
| arun | direct | Rear | 814,464 | 32.5 | 93.8 | 94.0 | 67.9 | 67.9 | 100.0 | 0.50 | 3.37 |
| arun | direct | Right | 578,080 | 18.3 | 93.3 | 93.3 | 75.3 | 69.9 | 100.0 | 0.52 | 3.57 |
| arun | direct | Crown | 389,696 | 15.3 | 46.6 | 58.4 | 56.8 | 62.8 | 100.0 | 2.33 | 19.97 |
| arun | direct | Under jaw | 500,160 | 18.3 | 23.6 | 24.9 | 9.4 | 28.2 | 99.6 | 6.61 | 28.85 |

[Full Orla support table](orla/support.csv) · [Full Arun support table](arun/support.csv)
