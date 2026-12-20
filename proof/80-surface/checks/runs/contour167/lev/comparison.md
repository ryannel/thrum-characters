# Matched export review

Shared recipe `0caf3a1d297ab8a6` → `429bf608cc2f641b` across 1 subjects.

Each row uses the same source, camera, scale, valid pixels and limits for both meshes. Parentheses give the change in percentage points from the earlier surface. Each valid pixel stays in the denominator, even where the new surface has disappeared. The last column requires every valid pixel to agree for depth, both relief scales and normals.

Lateral tables show the earlier result and the new one. Normals and depth are median absolute errors on shared pixels. Extra and lost show the strongest patch of excess or missing curvature in degrees. Within counts all source neighbourhoods, including failures from missing coverage. Top and bottom are fixed subregions. A lower peak can accompany lost shape elsewhere.

## Lev

Sheet `9c7ef9af04dac253` · Earlier `24f5c8e8afa5276e` · New `dfe4ca0ff2b78a38`

| View | Coverage % | Missing | Extra | Depth % | Local % | Fine % | Normals % | All pixels |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Front | 97.66 (-0.44) | 63732 | 20778 | 49.75 (-6.23) | 32.09 (-1.09) | 42.02 (-0.32) | 47.85 (+3.52) | No |
| Left ¾ | 97.06 (-0.96) | 87912 | 30863 | 58.45 (-1.09) | 33.58 (-1.31) | 41.58 (-0.56) | 50.96 (-3.50) | No |
| Left | 98.69 (-0.04) | 43497 | 81590 | 43.17 (-0.13) | 40.95 (-2.32) | 46.49 (-0.60) | 40.66 (+3.75) | No |
| Left rear | 90.40 (-0.53) | 277733 | 74095 | 27.01 (-1.22) | 26.44 (-0.38) | 31.75 (-0.20) | 43.17 (-1.25) | No |
| Back | 94.40 (-0.35) | 141353 | 122034 | 32.19 (-0.02) | 33.68 (-0.35) | 39.58 (-0.07) | 45.75 (-1.50) | No |
| Right rear | 91.37 (-0.22) | 253741 | 62912 | 29.39 (-0.48) | 31.81 (-0.90) | 36.42 (-0.22) | 49.13 (+1.30) | No |
| Right | 97.42 (-0.38) | 86168 | 51983 | 45.64 (-1.48) | 34.29 (-1.49) | 39.42 (-0.48) | 49.68 (-1.85) | No |
| Right ¾ | 97.66 (-0.59) | 70140 | 34233 | 50.28 (-2.11) | 33.37 (-2.92) | 39.57 (-0.83) | 28.42 (-3.39) | No |
| Crown | 95.24 (-0.55) | 100120 | 9399 | 42.54 (-9.13) | 33.91 (-2.42) | 40.85 (-0.54) | 41.03 (-0.65) | No |
| Under jaw | 98.89 (+0.00) | 23722 | 590195 | 13.86 (-1.36) | 19.12 (-2.57) | 34.05 (-0.78) | 19.30 (-0.39) | No |

### Side views

| View | Band | Normal ° | Depth mm | Coverage % | Outline spill px | Extra ° | Lost ° | Within % | Missing neighbourhood px |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Left ¾ | whole | 21.1 → 19.1 | 5.9 → 6.0 | 94.14 → 94.30 | 811 → 375 | 25.6 → 22.8 | 39.0 → 41.4 | 57.4 → 60.5 | 14064 → 13652 |
| Left ¾ | top | 12.4 → 12.0 | 2.9 → 3.0 | 92.75 → 92.51 | 0 → 0 | 21.7 → 22.8 | 24.4 → 33.2 | 66.8 → 66.8 | 7197 → 7465 |
| Left ¾ | bottom | 26.0 → 21.2 | 8.9 → 8.4 | 97.55 → 98.24 | 811 → 375 | 25.6 → 19.9 | 39.0 → 41.4 | 47.4 → 53.9 | 1264 → 862 |
| Right ¾ | whole | 19.7 → 19.2 | 4.9 → 5.1 | 97.45 → 97.32 | 889 → 257 | 24.9 → 27.1 | 38.1 → 41.3 | 63.2 → 64.1 | 6857 → 7474 |
| Right ¾ | top | 19.7 → 18.8 | 5.1 → 5.3 | 98.60 → 98.40 | 889 → 257 | 15.7 → 17.2 | 38.1 → 41.3 | 71.4 → 71.6 | 1353 → 1771 |
| Right ¾ | bottom | 19.9 → 19.0 | 4.2 → 3.6 | 97.21 → 97.08 | 0 → 0 | 24.9 → 27.1 | 31.9 → 32.5 | 56.4 → 55.7 | 2013 → 2198 |
| Left | whole | 10.5 → 8.9 | 4.1 → 4.5 | 100.00 → 100.00 | 0 → 0 | 13.4 → 9.7 | 18.6 → 40.2 | 82.5 → 74.0 | 0 → 0 |
| Left | top | 10.5 → 8.3 | 4.0 → 4.1 | 100.00 → 100.00 | 0 → 0 | 12.6 → 4.7 | 18.6 → 22.1 | 82.4 → 83.0 | 0 → 0 |
| Left | bottom | 8.5 → 7.0 | 4.5 → 4.7 | 100.00 → 100.00 | 0 → 0 | 7.2 → 9.7 | 15.3 → 40.2 | 86.1 → 75.1 | 0 → 0 |
| Right | whole | 7.1 → 6.7 | 3.6 → 3.6 | 100.00 → 100.00 | 0 → 0 | 24.4 → 23.2 | 46.3 → 42.4 | 82.5 → 78.8 | 0 → 0 |
| Right | top | 6.7 → 5.8 | 3.3 → 2.9 | 100.00 → 100.00 | 0 → 0 | 24.4 → 23.2 | 46.3 → 42.4 | 82.0 → 75.5 | 0 → 0 |
| Right | bottom | 7.9 → 7.3 | 4.6 → 4.7 | 100.00 → 100.00 | 0 → 0 | 3.6 → 2.6 | 12.3 → 11.8 | 85.7 → 86.8 | 0 → 0 |
| Left rear | whole | 23.7 → 22.8 | 6.4 → 7.0 | 99.26 → 99.03 | 1263 → 1192 | 24.6 → 18.5 | 39.8 → 47.8 | 69.1 → 66.7 | 5632 → 6768 |
| Left rear | top | 19.2 → 18.8 | 4.4 → 5.4 | 99.75 → 99.37 | 76 → 76 | 17.4 → 11.7 | 36.0 → 44.5 | 74.6 → 73.9 | 1952 → 2767 |
| Left rear | bottom | 28.2 → 26.7 | 7.2 → 7.2 | 98.11 → 97.82 | 1174 → 1103 | 20.8 → 16.8 | 21.9 → 25.3 | 68.9 → 68.8 | 3680 → 4001 |
| Right rear | whole | 11.5 → 10.8 | 5.1 → 5.4 | 100.00 → 100.00 | 0 → 0 | 23.9 → 20.3 | 35.5 → 42.9 | 73.3 → 75.7 | 0 → 0 |
| Right rear | top | 9.2 → 9.4 | 3.7 → 4.3 | 100.00 → 100.00 | 0 → 0 | 23.9 → 20.3 | 35.5 → 42.9 | 78.2 → 80.1 | 0 → 0 |
| Right rear | bottom | 12.8 → 11.7 | 5.8 → 5.8 | 100.00 → 100.00 | 0 → 0 | 14.4 → 12.3 | 25.5 → 29.5 | 74.2 → 77.2 | 0 → 0 |
