# Matched export review

Shared recipe `bb7183bec73a6a4e` → `b4d70f63af062d57` across 1 subjects.

Each row uses the same source, camera, scale, valid pixels and limits for both meshes. Parentheses give the change in percentage points from the earlier surface. Each valid pixel stays in the denominator, even where the new surface has disappeared. The last column requires every valid pixel to agree for depth, both relief scales and normals.

Lateral tables show the earlier result and the new one. Normals and depth are median absolute errors on shared pixels. Extra and lost show the strongest patch of excess or missing curvature in degrees. Within counts all source neighbourhoods, including failures from missing coverage. Top and bottom are fixed subregions. A lower peak can accompany lost shape elsewhere.

## Lev

Sheet `9c7ef9af04dac253` · Earlier `d9158d553d9c8271` · New `709b74f788d75d9b`

| View | Coverage % | Missing | Extra | Depth % | Local % | Fine % | Normals % | All pixels |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Front | 93.60 (+0.27) | 174367 | 24036 | 48.12 (-6.25) | 29.52 (-1.93) | 39.53 (-0.17) | 42.48 (+2.06) | No |
| Left ¾ | 94.15 (-0.36) | 174744 | 22115 | 56.54 (+1.67) | 31.68 (-1.72) | 39.83 (-0.60) | 50.37 (+0.09) | No |
| Left | 98.05 (-0.34) | 64852 | 80552 | 39.92 (+0.34) | 41.07 (-2.56) | 46.19 (-0.79) | 37.06 (+6.02) | No |
| Left rear | 91.66 (-0.48) | 241061 | 29834 | 23.19 (+0.10) | 26.42 (-0.69) | 32.12 (-0.25) | 40.93 (-2.80) | No |
| Back | 94.50 (-0.25) | 138697 | 42942 | 26.86 (+1.67) | 32.19 (-0.01) | 39.29 (-0.16) | 41.19 (-3.25) | No |
| Right rear | 92.79 (-0.59) | 212147 | 32581 | 26.92 (+0.62) | 31.89 (-1.54) | 36.89 (-0.42) | 46.38 (+0.54) | No |
| Right | 97.27 (-0.63) | 91099 | 53705 | 43.50 (-1.56) | 34.50 (-1.92) | 39.50 (-0.74) | 49.79 (-0.10) | No |
| Right ¾ | 95.49 (-0.06) | 134885 | 39158 | 48.55 (-0.52) | 33.25 (-2.73) | 38.40 (-0.66) | 27.27 (-2.48) | No |
| Crown | 95.78 (-0.30) | 88649 | 15403 | 42.13 (-7.86) | 35.88 (-1.67) | 41.20 (-0.49) | 40.87 (+1.84) | No |
| Under jaw | 99.10 (+0.14) | 19296 | 599464 | 13.76 (-1.53) | 18.69 (-1.31) | 34.02 (-0.29) | 18.91 (+0.69) | No |

### Side views

| View | Band | Normal ° | Depth mm | Coverage % | Outline spill px | Extra ° | Lost ° | Within % | Missing neighbourhood px |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Left ¾ | whole | 20.7 → 18.0 | 5.8 → 5.5 | 94.51 → 94.60 | 1408 → 1476 | 24.0 → 23.4 | 37.7 → 41.3 | 57.7 → 60.8 | 13142 → 12940 |
| Left ¾ | top | 12.7 → 11.1 | 3.0 → 2.8 | 93.21 → 93.22 | 362 → 572 | 22.1 → 23.4 | 25.9 → 35.2 | 67.1 → 67.3 | 6734 → 6765 |
| Left ¾ | bottom | 24.6 → 20.2 | 8.6 → 8.0 | 97.81 → 98.22 | 1046 → 904 | 24.0 → 21.7 | 37.7 → 41.3 | 47.9 → 52.9 | 1132 → 851 |
| Right ¾ | whole | 19.7 → 19.1 | 4.9 → 4.6 | 97.70 → 97.36 | 1741 → 1861 | 23.1 → 24.9 | 37.5 → 45.5 | 63.9 → 64.9 | 6182 → 7304 |
| Right ¾ | top | 19.7 → 19.0 | 5.0 → 4.7 | 98.62 → 98.79 | 1741 → 1861 | 17.0 → 17.9 | 37.5 → 45.5 | 71.9 → 71.8 | 1326 → 1190 |
| Right ¾ | bottom | 20.1 → 19.3 | 4.0 → 3.2 | 97.61 → 96.53 | 0 → 0 | 23.1 → 24.9 | 32.5 → 32.4 | 58.0 → 56.8 | 1729 → 2681 |
| Left | whole | 10.9 → 9.6 | 4.1 → 4.7 | 100.00 → 100.00 | 0 → 0 | 15.6 → 11.8 | 17.9 → 40.2 | 82.0 → 72.9 | 0 → 0 |
| Left | top | 10.9 → 9.1 | 4.0 → 4.4 | 100.00 → 100.00 | 0 → 0 | 13.6 → 6.8 | 17.9 → 22.7 | 82.1 → 82.2 | 0 → 0 |
| Left | bottom | 8.8 → 7.6 | 4.7 → 4.9 | 100.00 → 100.00 | 0 → 0 | 8.7 → 11.8 | 16.3 → 40.2 | 85.6 → 74.4 | 0 → 0 |
| Right | whole | 7.4 → 6.7 | 3.7 → 3.8 | 100.00 → 100.00 | 0 → 0 | 24.9 → 23.9 | 46.1 → 45.0 | 82.8 → 78.7 | 0 → 0 |
| Right | top | 7.2 → 6.5 | 3.3 → 3.2 | 100.00 → 100.00 | 0 → 0 | 24.9 → 23.9 | 46.1 → 45.0 | 82.1 → 75.1 | 0 → 0 |
| Right | bottom | 8.0 → 6.8 | 4.9 → 4.7 | 100.00 → 100.00 | 0 → 0 | 4.4 → 2.5 | 13.6 → 12.8 | 85.6 → 86.3 | 0 → 0 |
| Left rear | whole | 23.9 → 22.4 | 6.2 → 6.4 | 99.32 → 99.04 | 1327 → 1219 | 24.2 → 19.1 | 40.6 → 48.4 | 69.2 → 66.4 | 5357 → 6669 |
| Left rear | top | 19.4 → 19.1 | 4.3 → 4.6 | 99.81 → 99.40 | 76 → 76 | 15.9 → 12.0 | 35.7 → 45.2 | 74.7 → 73.8 | 1782 → 2664 |
| Left rear | bottom | 28.2 → 26.3 | 7.1 → 7.2 | 98.21 → 97.82 | 1238 → 1130 | 18.3 → 17.1 | 19.5 → 23.2 | 69.5 → 68.3 | 3575 → 4005 |
| Right rear | whole | 11.3 → 10.7 | 5.0 → 4.8 | 100.00 → 100.00 | 0 → 0 | 24.2 → 20.4 | 36.3 → 40.9 | 73.4 → 75.8 | 0 → 0 |
| Right rear | top | 9.5 → 9.6 | 3.7 → 3.6 | 100.00 → 100.00 | 0 → 0 | 24.2 → 17.2 | 36.3 → 40.9 | 78.1 → 80.9 | 0 → 0 |
| Right rear | bottom | 12.1 → 11.4 | 5.6 → 5.5 | 100.00 → 100.00 | 0 → 0 | 14.6 → 12.1 | 25.1 → 27.5 | 74.2 → 77.5 | 0 → 0 |
