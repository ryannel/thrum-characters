# Matched export review

Shared recipe `0caf3a1d297ab8a6` → `429bf608cc2f641b` across 1 subjects.

Each row uses the same source, camera, scale, valid pixels and limits for both meshes. Parentheses give the change in percentage points from the earlier surface. Each valid pixel stays in the denominator, even where the new surface has disappeared. The last column requires every valid pixel to agree for depth, both relief scales and normals.

Lateral tables show the earlier result and the new one. Normals and depth are median absolute errors on shared pixels. Extra and lost show the strongest patch of excess or missing curvature in degrees. Within counts all source neighbourhoods, including failures from missing coverage. Top and bottom are fixed subregions. A lower peak can accompany lost shape elsewhere.

## Orla

Sheet `381ebdeb1bb725e0` · Earlier `3fd0d96c0befbddc` · New `4d7aa8c74a4cf136`

| View | Coverage % | Missing | Extra | Depth % | Local % | Fine % | Normals % | All pixels |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Front | 98.62 (+0.42) | 41708 | 14533 | 62.47 (+1.88) | 35.92 (-0.04) | 54.36 (+0.60) | 63.38 (+1.49) | No |
| Left ¾ | 98.09 (-0.03) | 62440 | 66282 | 52.05 (-6.07) | 45.96 (-2.23) | 57.28 (-0.18) | 51.79 (+1.57) | No |
| Left | 99.00 (-0.47) | 36232 | 45701 | 48.99 (+2.44) | 53.19 (-1.13) | 60.57 (-0.72) | 28.90 (-1.00) | No |
| Left rear | 96.45 (-0.42) | 115936 | 48202 | 58.40 (-0.22) | 41.08 (+2.27) | 46.48 (+0.14) | 31.30 (-0.88) | No |
| Back | 98.90 (-0.27) | 32993 | 85311 | 62.90 (+0.92) | 55.63 (+2.34) | 57.21 (-0.24) | 50.04 (+0.57) | No |
| Right rear | 98.03 (+0.06) | 64709 | 27526 | 51.41 (-3.02) | 41.38 (-1.00) | 48.94 (-0.16) | 49.57 (-1.27) | No |
| Right | 99.35 (-0.17) | 23528 | 28688 | 44.69 (-1.78) | 43.86 (-0.96) | 50.08 (-0.38) | 54.50 (+0.69) | No |
| Right ¾ | 98.39 (-0.16) | 52890 | 58034 | 55.78 (-1.43) | 47.41 (-1.64) | 55.42 (-0.29) | 41.22 (-2.01) | No |
| Crown | 99.46 (-0.09) | 13409 | 96655 | 69.73 (-4.64) | 46.25 (-0.98) | 56.91 (-0.39) | 38.13 (+1.43) | No |
| Under jaw | 96.61 (+0.29) | 100808 | 94488 | 23.31 (+1.05) | 29.71 (+0.33) | 45.27 (-0.49) | 24.69 (+0.56) | No |

### Side views

| View | Band | Normal ° | Depth mm | Coverage % | Outline spill px | Extra ° | Lost ° | Within % | Missing neighbourhood px |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Left ¾ | whole | 23.4 → 20.4 | 4.1 → 4.6 | 86.45 → 89.03 | 0 → 0 | 20.4 → 14.1 | 26.2 → 33.9 | 40.9 → 48.4 | 26544 → 21239 |
| Left ¾ | top | 18.7 → 19.6 | 2.9 → 4.2 | 90.95 → 91.96 | 0 → 0 | 20.4 → 14.1 | 26.2 → 33.9 | 47.0 → 54.5 | 8831 → 7754 |
| Left ¾ | bottom | 14.0 → 12.8 | 5.0 → 5.3 | 83.62 → 92.65 | 0 → 0 | 6.1 → 7.8 | 13.4 → 15.1 | 51.5 → 56.3 | 4614 → 1756 |
| Right ¾ | whole | 23.7 → 23.5 | 4.2 → 4.2 | 88.74 → 89.50 | 7 → 0 | 22.1 → 19.2 | 20.5 → 21.3 | 42.7 → 45.6 | 24837 → 23002 |
| Right ¾ | top | 22.3 → 22.9 | 3.9 → 3.6 | 93.33 → 92.03 | 7 → 0 | 22.1 → 19.2 | 20.5 → 21.3 | 48.8 → 53.2 | 7166 → 8318 |
| Right ¾ | bottom | 11.6 → 10.8 | 4.7 → 5.6 | 86.82 → 89.72 | 0 → 0 | 9.4 → 6.0 | 11.6 → 11.2 | 55.2 → 58.2 | 4742 → 3581 |
| Left | whole | 8.4 → 7.5 | 4.9 → 5.6 | 99.97 → 99.75 | 0 → 0 | 17.5 → 15.8 | 20.4 → 35.8 | 88.1 → 79.5 | 891 → 2883 |
| Left | top | 10.8 → 9.5 | 5.4 → 5.9 | 100.00 → 100.00 | 0 → 0 | 17.5 → 10.7 | 14.3 → 26.0 | 83.2 → 74.9 | 0 → 0 |
| Left | bottom | 6.7 → 5.6 | 4.4 → 5.3 | 99.92 → 99.28 | 0 → 0 | 4.4 → 8.1 | 9.4 → 20.0 | 96.2 → 90.9 | 891 → 2883 |
| Right | whole | 10.1 → 9.8 | 4.1 → 4.8 | 100.00 → 100.00 | 0 → 0 | 14.5 → 7.8 | 20.5 → 27.2 | 87.6 → 82.8 | 110 → 207 |
| Right | top | 9.8 → 9.2 | 4.2 → 4.9 | 100.00 → 100.00 | 0 → 0 | 14.5 → 6.3 | 10.2 → 20.5 | 84.2 → 75.6 | 0 → 0 |
| Right | bottom | 11.3 → 11.2 | 4.3 → 4.9 | 100.00 → 100.00 | 0 → 0 | 4.4 → 2.7 | 8.1 → 10.7 | 95.8 → 96.4 | 110 → 207 |
| Left rear | whole | 16.8 → 14.4 | 2.7 → 2.9 | 100.00 → 100.00 | 0 → 0 | 27.0 → 19.4 | 34.8 → 41.0 | 80.3 → 78.9 | 0 → 0 |
| Left rear | top | 18.9 → 15.7 | 2.3 → 2.7 | 100.00 → 100.00 | 0 → 0 | 27.0 → 15.0 | 31.2 → 41.0 | 74.1 → 72.1 | 0 → 0 |
| Left rear | bottom | 13.0 → 12.3 | 2.4 → 2.3 | 100.00 → 100.00 | 0 → 0 | 17.2 → 12.5 | 8.2 → 12.5 | 95.3 → 93.4 | 0 → 0 |
| Right rear | whole | 8.8 → 8.6 | 3.1 → 3.2 | 100.00 → 100.00 | 0 → 0 | 23.1 → 19.9 | 29.2 → 35.1 | 83.1 → 82.9 | 0 → 0 |
| Right rear | top | 6.2 → 6.3 | 3.6 → 4.1 | 100.00 → 100.00 | 0 → 0 | 23.1 → 19.9 | 25.6 → 32.5 | 76.4 → 75.9 | 0 → 0 |
| Right rear | bottom | 9.9 → 9.7 | 2.7 → 2.4 | 100.00 → 100.00 | 0 → 0 | 9.8 → 6.9 | 7.4 → 8.5 | 96.6 → 96.5 | 0 → 0 |
