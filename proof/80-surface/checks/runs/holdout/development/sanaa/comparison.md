# Matched export review

Shared recipe `39c714006660bdc1` → `433c775deaeb1c3f` across 1 subjects.

Each row uses the same source, camera, scale, valid pixels and limits for both meshes. Parentheses give the change in percentage points from the earlier surface. Each valid pixel stays in the denominator, even where the new surface has disappeared. The last column requires every valid pixel to agree for depth, both relief scales and normals.

Lateral tables show the earlier result and the new one. Normals and depth are median absolute errors on shared pixels. Extra and lost show the strongest patch of excess or missing curvature in degrees. Within counts all source neighbourhoods, including failures from missing coverage. Top and bottom are fixed subregions. A lower peak can accompany lost shape elsewhere.

## Sanaa

Sheet `6af6bdb9200b9a19` · Earlier `5679a5728d646fbf` · New `8db517bbcae748c9`

| View | Coverage % | Missing | Extra | Depth % | Local % | Fine % | Normals % | All pixels |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Front | 98.07 (+0.29) | 66508 | 32674 | 57.34 (-6.20) | 41.29 (-0.01) | 52.31 (+0.26) | 60.71 (+1.47) | No |
| Left ¾ | 98.82 (+0.12) | 44485 | 65567 | 59.86 (-5.13) | 44.12 (+1.40) | 53.70 (+0.21) | 47.55 (-0.62) | No |
| Left | 99.18 (-0.14) | 33505 | 140888 | 46.81 (+0.42) | 47.87 (-4.56) | 61.30 (-1.24) | 52.15 (+4.38) | No |
| Left rear | 97.26 (+0.00) | 95427 | 159847 | 47.07 (-1.24) | 36.00 (+0.16) | 46.75 (+0.29) | 44.04 (-0.89) | No |
| Back | 95.70 (-0.29) | 132307 | 238614 | 43.66 (+5.10) | 42.00 (+0.01) | 51.26 (-0.14) | 60.05 (+3.46) | No |
| Right rear | 95.61 (-0.57) | 154978 | 139396 | 32.45 (+0.06) | 37.24 (+0.11) | 47.20 (-0.16) | 60.58 (+2.87) | No |
| Right | 98.85 (-0.04) | 46714 | 129901 | 43.40 (-4.75) | 46.01 (-0.90) | 57.10 (-0.41) | 71.22 (-0.31) | No |
| Right ¾ | 98.20 (+0.30) | 68033 | 55213 | 61.03 (-3.38) | 41.85 (-0.89) | 53.22 (+0.37) | 40.87 (-0.15) | No |
| Crown | 97.35 (+0.12) | 76100 | 46177 | 64.41 (-2.51) | 41.97 (-0.17) | 50.22 (+0.22) | 53.80 (+0.77) | No |
| Under jaw | 96.83 (+0.00) | 87214 | 695540 | 15.90 (-0.41) | 24.75 (-1.10) | 44.68 (-0.55) | 17.51 (-2.55) | No |

### Side views

| View | Band | Normal ° | Depth mm | Coverage % | Outline spill px | Extra ° | Lost ° | Within % | Missing neighbourhood px |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Left ¾ | whole | 27.3 → 29.1 | 3.4 → 4.5 | 94.64 → 96.59 | 754 → 3068 | 19.5 → 16.8 | 26.9 → 31.1 | 39.4 → 40.6 | 11631 → 7283 |
| Left ¾ | top | 24.4 → 23.9 | 2.9 → 3.5 | 95.94 → 96.80 | 754 → 1564 | 19.2 → 16.8 | 26.9 → 31.1 | 41.1 → 44.1 | 3895 → 3056 |
| Left ¾ | bottom | 18.8 → 22.0 | 3.6 → 8.1 | 96.03 → 99.43 | 0 → 1504 | 7.6 → 4.5 | 21.3 → 24.6 | 50.9 → 48.6 | 1773 → 114 |
| Right ¾ | whole | 23.2 → 21.7 | 2.6 → 2.6 | 88.15 → 87.09 | 0 → 0 | 20.8 → 14.5 | 31.2 → 29.6 | 37.0 → 38.7 | 29985 → 32328 |
| Right ¾ | top | 19.4 → 18.5 | 1.9 → 2.0 | 92.39 → 91.74 | 0 → 0 | 20.8 → 14.5 | 31.2 → 29.6 | 46.7 → 48.8 | 7818 → 8647 |
| Right ¾ | bottom | 20.8 → 21.4 | 2.7 → 2.9 | 82.61 → 86.62 | 0 → 0 | 13.7 → 14.3 | 31.0 → 29.1 | 32.5 → 33.5 | 10601 → 7972 |
| Left | whole | 7.1 → 7.2 | 5.2 → 5.8 | 100.00 → 100.00 | 0 → 0 | 11.9 → 10.5 | 13.7 → 18.9 | 88.7 → 88.6 | 0 → 0 |
| Left | top | 8.7 → 7.6 | 5.0 → 5.5 | 100.00 → 100.00 | 0 → 0 | 9.6 → 7.3 | 13.7 → 18.9 | 86.3 → 84.1 | 0 → 0 |
| Left | bottom | 7.0 → 7.3 | 4.9 → 5.4 | 100.00 → 100.00 | 0 → 0 | 11.2 → 2.7 | 10.3 → 6.6 | 93.3 → 94.5 | 0 → 0 |
| Right | whole | 6.0 → 6.1 | 5.1 → 5.9 | 100.00 → 100.00 | 0 → 0 | 14.3 → 10.2 | 19.3 → 25.5 | 86.6 → 82.3 | 0 → 0 |
| Right | top | 5.6 → 6.1 | 5.1 → 5.2 | 100.00 → 100.00 | 0 → 0 | 3.3 → 10.2 | 16.7 → 25.5 | 86.4 → 78.8 | 0 → 0 |
| Right | bottom | 6.3 → 6.7 | 5.4 → 6.3 | 100.00 → 100.00 | 0 → 0 | 2.4 → 3.4 | 10.9 → 7.2 | 91.8 → 92.0 | 0 → 0 |
| Left rear | whole | 19.0 → 19.6 | 5.0 → 5.4 | 100.00 → 100.00 | 0 → 0 | 28.3 → 17.8 | 46.9 → 47.8 | 57.5 → 60.3 | 0 → 0 |
| Left rear | top | 19.1 → 20.2 | 4.4 → 5.3 | 100.00 → 100.00 | 0 → 0 | 24.9 → 16.7 | 46.9 → 47.4 | 61.8 → 62.7 | 0 → 0 |
| Left rear | bottom | 15.7 → 16.3 | 4.8 → 4.8 | 100.00 → 100.00 | 0 → 0 | 27.4 → 10.0 | 23.9 → 33.5 | 63.2 → 65.9 | 0 → 0 |
| Right rear | whole | 12.8 → 12.1 | 4.0 → 4.5 | 100.00 → 100.00 | 0 → 0 | 18.0 → 17.8 | 32.8 → 41.4 | 69.1 → 68.0 | 0 → 0 |
| Right rear | top | 10.9 → 10.3 | 2.9 → 3.2 | 100.00 → 100.00 | 0 → 0 | 15.4 → 17.8 | 32.8 → 41.4 | 71.8 → 69.0 | 0 → 0 |
| Right rear | bottom | 11.5 → 11.8 | 4.5 → 5.2 | 100.00 → 100.00 | 0 → 0 | 18.0 → 14.8 | 23.5 → 23.6 | 71.7 → 71.3 | 0 → 0 |
