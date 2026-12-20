# Matched export review

Shared recipe `0caf3a1d297ab8a6` → `429bf608cc2f641b` across 1 subjects.

Each row uses the same source, camera, scale, valid pixels and limits for both meshes. Parentheses give the change in percentage points from the earlier surface. Each valid pixel stays in the denominator, even where the new surface has disappeared. The last column requires every valid pixel to agree for depth, both relief scales and normals.

Lateral tables show the earlier result and the new one. Normals and depth are median absolute errors on shared pixels. Extra and lost show the strongest patch of excess or missing curvature in degrees. Within counts all source neighbourhoods, including failures from missing coverage. Top and bottom are fixed subregions. A lower peak can accompany lost shape elsewhere.

## Ivar

Sheet `0934bbb0cc83de1f` · Earlier `e91b1721087ffad4` · New `6a6494200542a412`

| View | Coverage % | Missing | Extra | Depth % | Local % | Fine % | Normals % | All pixels |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Front | 99.38 (-0.07) | 16157 | 44169 | 67.52 (-1.23) | 39.53 (-1.22) | 51.63 (+0.11) | 71.05 (+1.37) | No |
| Left ¾ | 98.85 (+0.04) | 31678 | 46740 | 71.85 (-2.06) | 44.71 (-0.45) | 53.94 (+0.06) | 50.05 (-1.19) | No |
| Left | 99.00 (-0.43) | 30146 | 108792 | 52.72 (+0.13) | 48.72 (-0.38) | 56.98 (-0.42) | 56.90 (-1.73) | No |
| Left rear | 95.25 (+0.12) | 123410 | 141950 | 50.73 (+0.34) | 37.69 (+0.33) | 45.55 (+0.10) | 48.80 (+0.33) | No |
| Back | 94.26 (-0.40) | 129479 | 241571 | 53.22 (-2.29) | 41.27 (+0.01) | 49.28 (-0.03) | 62.03 (+0.08) | No |
| Right rear | 94.83 (-0.01) | 134305 | 130036 | 34.34 (-3.97) | 35.63 (+0.43) | 41.39 (-0.04) | 66.28 (+2.58) | No |
| Right | 98.89 (-0.15) | 33372 | 83514 | 63.12 (-2.87) | 41.82 (-1.02) | 49.44 (-0.35) | 67.01 (-2.55) | No |
| Right ¾ | 98.24 (-0.05) | 49117 | 46507 | 65.70 (-4.90) | 42.04 (+1.12) | 47.93 (+0.01) | 45.98 (-1.89) | No |
| Crown | 95.02 (-0.04) | 100524 | 69512 | 67.04 (-2.45) | 39.61 (-0.42) | 46.47 (-0.11) | 67.01 (+1.42) | No |
| Under jaw | 98.42 (-0.22) | 32510 | 587908 | 17.92 (+0.69) | 24.25 (+0.34) | 40.54 (-0.93) | 25.44 (-1.68) | No |

### Side views

| View | Band | Normal ° | Depth mm | Coverage % | Outline spill px | Extra ° | Lost ° | Within % | Missing neighbourhood px |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Left ¾ | whole | 18.2 → 15.9 | 3.4 → 3.2 | 92.80 → 92.36 | 248 → 197 | 16.5 → 15.5 | 35.9 → 35.9 | 46.4 → 53.7 | 15023 → 15811 |
| Left ¾ | top | 15.4 → 14.8 | 3.1 → 3.1 | 93.74 → 91.95 | 117 → 136 | 14.1 → 15.5 | 21.7 → 23.1 | 55.9 → 62.4 | 5449 → 7140 |
| Left ¾ | bottom | 13.9 → 13.3 | 4.8 → 3.9 | 95.69 → 95.89 | 131 → 61 | 16.5 → 7.9 | 35.9 → 35.9 | 47.6 → 54.4 | 1796 → 1781 |
| Right ¾ | whole | 20.1 → 18.9 | 3.4 → 3.2 | 93.41 → 90.42 | 116 → 329 | 18.9 → 19.5 | 25.8 → 27.3 | 50.2 → 49.6 | 14960 → 21535 |
| Right ¾ | top | 16.1 → 15.3 | 2.0 → 1.9 | 94.91 → 90.71 | 116 → 329 | 18.7 → 15.9 | 23.7 → 27.3 | 61.5 → 59.8 | 4620 → 8537 |
| Right ¾ | bottom | 17.2 → 17.5 | 3.3 → 3.3 | 92.47 → 91.44 | 0 → 0 | 18.9 → 19.5 | 25.8 → 25.9 | 48.0 → 47.0 | 4148 → 4623 |
| Left | whole | 8.3 → 8.1 | 5.3 → 5.4 | 100.00 → 100.00 | 0 → 0 | 14.9 → 14.1 | 18.0 → 35.4 | 82.3 → 68.9 | 0 → 0 |
| Left | top | 8.7 → 7.5 | 4.7 → 4.8 | 100.00 → 100.00 | 0 → 0 | 14.9 → 14.1 | 18.0 → 30.1 | 80.8 → 73.1 | 0 → 0 |
| Left | bottom | 8.3 → 8.6 | 5.9 → 5.8 | 100.00 → 100.00 | 0 → 0 | 5.4 → 10.3 | 10.5 → 31.0 | 89.2 → 74.9 | 0 → 0 |
| Right | whole | 8.1 → 7.6 | 3.2 → 3.5 | 100.00 → 100.00 | 0 → 0 | 9.7 → 5.4 | 18.9 → 15.7 | 80.9 → 81.6 | 0 → 0 |
| Right | top | 7.9 → 6.9 | 3.4 → 3.8 | 100.00 → 100.00 | 0 → 0 | 9.6 → 5.4 | 11.0 → 14.8 | 84.3 → 84.4 | 0 → 0 |
| Right | bottom | 8.7 → 8.6 | 3.0 → 3.1 | 100.00 → 100.00 | 0 → 0 | 1.9 → 3.6 | 15.8 → 15.7 | 83.2 → 83.1 | 0 → 0 |
| Left rear | whole | 15.9 → 15.0 | 3.6 → 3.7 | 100.00 → 100.00 | 0 → 0 | 17.8 → 19.8 | 32.6 → 42.5 | 65.1 → 67.5 | 0 → 0 |
| Left rear | top | 14.6 → 13.9 | 2.9 → 2.9 | 100.00 → 100.00 | 0 → 0 | 17.8 → 19.8 | 30.8 → 42.5 | 69.7 → 70.8 | 0 → 0 |
| Left rear | bottom | 16.4 → 15.8 | 4.0 → 4.2 | 100.00 → 100.00 | 0 → 0 | 13.7 → 12.9 | 19.8 → 22.2 | 68.5 → 69.2 | 0 → 0 |
| Right rear | whole | 12.5 → 11.6 | 4.4 → 4.6 | 100.00 → 100.00 | 0 → 0 | 33.3 → 23.3 | 25.9 → 27.1 | 67.3 → 65.8 | 0 → 0 |
| Right rear | top | 11.1 → 9.5 | 3.5 → 3.3 | 100.00 → 100.00 | 0 → 0 | 33.3 → 23.3 | 25.9 → 27.1 | 70.9 → 67.9 | 0 → 0 |
| Right rear | bottom | 11.7 → 10.8 | 4.8 → 5.2 | 100.00 → 100.00 | 0 → 0 | 12.0 → 17.0 | 19.9 → 20.9 | 68.9 → 67.8 | 0 → 0 |
