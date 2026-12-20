# Matched export review

Shared recipe `2703f6bc28d27975` → `4688001a46245d03` across 1 subjects.

Each row uses the same source, camera, scale, valid pixels and limits for both meshes. Parentheses give the change in percentage points from the earlier surface. Each valid pixel stays in the denominator, even where the new surface has disappeared. The last column requires every valid pixel to agree for depth, both relief scales and normals.

Lateral tables show the earlier result and the new one. Normals and depth are median absolute errors on shared pixels. Extra and lost show the strongest patch of excess or missing curvature in degrees. Within counts all source neighbourhoods, including failures from missing coverage. Top and bottom are fixed subregions. A lower peak can accompany lost shape elsewhere.

## Lev

Sheet `9c7ef9af04dac253` · Earlier `bd785a2335f6e151` · New `9ca1601af089410a`

| View | Coverage % | Missing | Extra | Depth % | Local % | Fine % | Normals % | All pixels |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Front | 93.89 (+0.25) | 166383 | 22900 | 49.27 (-4.93) | 28.79 (-2.69) | 39.70 (-0.56) | 43.22 (+2.09) | No |
| Left ¾ | 93.75 (-0.64) | 186715 | 19180 | 56.91 (+2.03) | 31.53 (-1.63) | 39.73 (-0.63) | 50.62 (-0.09) | No |
| Left | 98.19 (-0.22) | 60097 | 85010 | 39.92 (+0.37) | 41.07 (-2.03) | 46.30 (-0.57) | 35.82 (+5.08) | No |
| Left rear | 91.42 (-0.55) | 248230 | 30959 | 22.49 (-0.02) | 26.61 (-0.60) | 32.20 (-0.26) | 42.16 (-1.98) | No |
| Back | 94.15 (-0.47) | 147621 | 45235 | 25.74 (+0.60) | 32.11 (+0.09) | 39.11 (-0.14) | 40.72 (-2.81) | No |
| Right rear | 92.88 (-0.69) | 209434 | 33921 | 26.59 (-0.73) | 31.68 (-1.61) | 36.72 (-0.43) | 46.16 (+1.17) | No |
| Right | 97.41 (-0.56) | 86205 | 52809 | 43.32 (-1.64) | 34.38 (-2.08) | 39.55 (-0.73) | 48.88 (-1.36) | No |
| Right ¾ | 95.57 (-0.18) | 132476 | 35443 | 49.32 (+1.35) | 33.17 (-3.04) | 38.56 (-0.83) | 27.13 (-2.63) | No |
| Crown | 96.11 (-0.33) | 81744 | 17953 | 41.27 (-7.86) | 35.62 (-2.27) | 41.66 (-0.60) | 37.44 (+0.98) | No |
| Under jaw | 96.02 (+0.10) | 85260 | 568360 | 24.68 (-1.21) | 22.25 (+0.29) | 62.43 (+0.48) | 4.25 (+0.18) | No |

### Side views

| View | Band | Normal ° | Depth mm | Coverage % | Outline spill px | Extra ° | Lost ° | Within % | Missing neighbourhood px |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Left ¾ | whole | 20.9 → 18.2 | 6.0 → 5.5 | 93.50 → 93.54 | 965 → 805 | 25.2 → 23.3 | 39.9 → 41.1 | 56.5 → 60.2 | 15709 → 15595 |
| Left ¾ | top | 12.9 → 11.4 | 3.2 → 2.7 | 92.45 → 92.03 | 13 → 135 | 23.5 → 23.3 | 25.3 → 35.2 | 65.7 → 66.3 | 7560 → 8027 |
| Left ¾ | bottom | 25.4 → 19.4 | 8.8 → 7.9 | 96.51 → 97.51 | 952 → 670 | 25.2 → 21.6 | 39.9 → 41.1 | 46.6 → 53.1 | 1883 → 1242 |
| Right ¾ | whole | 19.3 → 18.8 | 4.6 → 4.2 | 97.58 → 97.19 | 1208 → 1451 | 22.2 → 24.0 | 35.1 → 40.0 | 63.8 → 65.3 | 6419 → 7700 |
| Right ¾ | top | 19.4 → 18.8 | 4.8 → 4.2 | 98.51 → 98.67 | 1208 → 1451 | 16.9 → 17.2 | 35.1 → 40.0 | 72.0 → 71.8 | 1405 → 1295 |
| Right ¾ | bottom | 19.6 → 19.3 | 3.8 → 3.2 | 97.46 → 96.19 | 0 → 0 | 22.2 → 24.0 | 31.2 → 31.7 | 57.8 → 58.7 | 1850 → 2888 |
| Left | whole | 10.9 → 9.9 | 4.0 → 4.7 | 100.00 → 100.00 | 0 → 0 | 16.1 → 11.0 | 22.5 → 40.0 | 81.4 → 71.9 | 0 → 0 |
| Left | top | 10.9 → 9.2 | 3.8 → 4.3 | 100.00 → 100.00 | 0 → 0 | 16.1 → 5.1 | 22.5 → 24.1 | 80.6 → 81.4 | 0 → 0 |
| Left | bottom | 8.5 → 7.9 | 4.6 → 5.1 | 100.00 → 100.00 | 0 → 0 | 6.2 → 11.0 | 15.5 → 40.0 | 86.6 → 74.7 | 0 → 0 |
| Right | whole | 7.3 → 6.9 | 4.0 → 4.2 | 100.00 → 100.00 | 0 → 0 | 25.9 → 21.1 | 47.6 → 44.1 | 83.1 → 78.9 | 0 → 0 |
| Right | top | 7.2 → 6.7 | 3.5 → 3.7 | 100.00 → 100.00 | 0 → 0 | 25.9 → 21.1 | 47.6 → 44.1 | 82.1 → 75.1 | 0 → 0 |
| Right | bottom | 7.9 → 6.9 | 4.9 → 4.9 | 100.00 → 100.00 | 0 → 0 | 2.6 → 3.6 | 11.6 → 12.8 | 86.5 → 87.1 | 0 → 0 |
| Left rear | whole | 23.9 → 22.3 | 6.1 → 6.3 | 99.63 → 99.29 | 1235 → 1009 | 23.9 → 18.0 | 36.2 → 45.5 | 69.5 → 67.5 | 4191 → 6145 |
| Left rear | top | 19.8 → 19.3 | 4.2 → 4.5 | 99.94 → 99.62 | 0 → 0 | 15.4 → 11.6 | 33.7 → 41.5 | 75.3 → 75.4 | 1273 → 2516 |
| Left rear | bottom | 27.9 → 26.3 | 7.2 → 7.2 | 98.98 → 98.33 | 1235 → 1009 | 16.3 → 18.0 | 18.2 → 24.0 | 70.9 → 69.6 | 2918 → 3629 |
| Right rear | whole | 11.4 → 10.8 | 4.6 → 4.1 | 100.00 → 100.00 | 0 → 0 | 20.5 → 19.3 | 38.0 → 39.9 | 73.4 → 75.6 | 0 → 0 |
| Right rear | top | 9.6 → 9.7 | 3.2 → 2.6 | 100.00 → 100.00 | 0 → 0 | 20.5 → 16.9 | 38.0 → 39.9 | 77.8 → 80.4 | 0 → 0 |
| Right rear | bottom | 12.3 → 11.6 | 5.3 → 4.9 | 100.00 → 100.00 | 0 → 0 | 15.9 → 13.3 | 24.4 → 26.4 | 75.4 → 77.9 | 0 → 0 |
