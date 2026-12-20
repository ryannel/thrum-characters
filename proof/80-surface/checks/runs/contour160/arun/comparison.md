# Matched export review

Shared recipe `406b08ba468147fe` → `bf584e14b0be8577` across 1 subjects.

Each row uses the same source, camera, scale, valid pixels and limits for both meshes. Parentheses give the change in percentage points from the earlier surface. Each valid pixel stays in the denominator, even where the new surface has disappeared. The last column requires every valid pixel to agree for depth, both relief scales and normals.

Lateral tables show the earlier result and the new one. Normals and depth are median absolute errors on shared pixels. Extra and lost show the strongest patch of excess or missing curvature in degrees. Within counts all source neighbourhoods, including failures from missing coverage. Top and bottom are fixed subregions. A lower peak can accompany lost shape elsewhere.

## Arun

Sheet `48f79af519a876dc` · Earlier `43dae87235b9d555` · New `6411aa2208eba2ed`

| View | Coverage % | Missing | Extra | Depth % | Local % | Fine % | Normals % | All pixels |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Front | 98.74 (+0.29) | 32055 | 37480 | 60.22 (-3.99) | 35.62 (-0.25) | 45.38 (+0.38) | 63.37 (+1.11) | No |
| Left ¾ | 97.54 (-0.12) | 66687 | 33877 | 59.62 (-3.99) | 37.04 (-1.23) | 46.32 (-0.52) | 47.03 (-0.58) | No |
| Left | 99.33 (-0.17) | 19098 | 85605 | 50.76 (-0.89) | 47.71 (-2.01) | 53.41 (-0.43) | 41.13 (+1.55) | No |
| Left rear | 94.52 (-0.11) | 137106 | 86883 | 55.51 (-1.34) | 36.03 (-0.12) | 41.32 (+0.09) | 40.92 (+1.67) | No |
| Back | 94.27 (-0.54) | 128503 | 189252 | 64.12 (+0.36) | 38.67 (-0.20) | 43.45 (-0.13) | 46.23 (+3.30) | No |
| Right rear | 93.84 (-0.31) | 152702 | 96551 | 43.98 (-1.33) | 33.95 (-0.16) | 38.55 (-0.17) | 48.75 (+1.58) | No |
| Right | 98.98 (-0.22) | 29286 | 75132 | 44.26 (-6.60) | 44.96 (-0.17) | 50.40 (+0.02) | 65.90 (-2.07) | No |
| Right ¾ | 98.33 (+0.13) | 45134 | 35611 | 60.47 (-4.60) | 38.04 (+1.43) | 44.35 (+0.41) | 39.88 (-3.01) | No |
| Crown | 99.94 (-0.01) | 1206 | 222079 | 51.57 (+2.85) | 51.66 (-0.39) | 60.00 (-0.04) | 27.25 (-0.96) | No |
| Under jaw | 94.35 (+0.18) | 119446 | 410481 | 17.53 (-0.19) | 29.32 (-0.63) | 39.96 (-0.43) | 19.84 (-1.66) | No |

### Side views

| View | Band | Normal ° | Depth mm | Coverage % | Outline spill px | Extra ° | Lost ° | Within % | Missing neighbourhood px |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Left ¾ | whole | 16.0 → 13.8 | 3.6 → 3.7 | 91.13 → 91.83 | 0 → 8 | 33.4 → 20.3 | 33.0 → 42.7 | 55.4 → 61.8 | 22328 → 20469 |
| Left ¾ | top | 12.0 → 10.8 | 3.6 → 3.7 | 94.91 → 95.10 | 0 → 0 | 33.4 → 20.3 | 33.0 → 42.7 | 67.7 → 70.0 | 5147 → 5036 |
| Left ¾ | bottom | 18.2 → 14.5 | 2.0 → 1.9 | 91.81 → 94.28 | 0 → 8 | 19.3 → 7.7 | 28.9 → 25.7 | 55.9 → 67.6 | 5360 → 3542 |
| Right ¾ | whole | 18.1 → 16.8 | 3.8 → 3.0 | 94.85 → 93.36 | 32 → 188 | 28.5 → 20.0 | 30.2 → 31.0 | 60.2 → 62.8 | 12327 → 15817 |
| Right ¾ | top | 13.5 → 13.4 | 3.2 → 1.9 | 99.13 → 98.98 | 32 → 178 | 20.9 → 14.1 | 24.4 → 26.5 | 82.6 → 84.8 | 635 → 838 |
| Right ¾ | bottom | 29.3 → 25.5 | 3.6 → 3.6 | 92.00 → 89.84 | 0 → 10 | 28.5 → 20.0 | 30.0 → 25.4 | 41.3 → 42.7 | 5650 → 7138 |
| Left | whole | 9.3 → 8.5 | 4.6 → 5.1 | 100.00 → 100.00 | 0 → 0 | 15.8 → 15.4 | 19.8 → 41.1 | 81.3 → 74.5 | 0 → 0 |
| Left | top | 10.1 → 9.0 | 3.1 → 3.7 | 100.00 → 100.00 | 0 → 0 | 4.8 → 5.2 | 18.1 → 30.9 | 84.2 → 81.8 | 0 → 0 |
| Left | bottom | 7.5 → 7.5 | 6.5 → 6.3 | 100.00 → 100.00 | 0 → 0 | 15.8 → 13.1 | 16.6 → 35.0 | 86.5 → 77.7 | 0 → 0 |
| Right | whole | 7.5 → 7.5 | 4.5 → 5.2 | 100.00 → 100.00 | 0 → 0 | 9.3 → 8.2 | 18.5 → 29.5 | 85.5 → 79.2 | 0 → 0 |
| Right | top | 7.2 → 6.9 | 4.4 → 5.1 | 100.00 → 100.00 | 0 → 0 | 2.4 → 5.2 | 18.5 → 29.5 | 90.4 → 86.4 | 0 → 0 |
| Right | bottom | 7.4 → 7.4 | 4.2 → 4.8 | 100.00 → 100.00 | 0 → 0 | 9.3 → 4.8 | 14.0 → 25.5 | 83.8 → 75.8 | 0 → 0 |
| Left rear | whole | 20.6 → 17.8 | 3.3 → 3.1 | 100.00 → 100.00 | 0 → 0 | 32.7 → 24.2 | 30.1 → 34.4 | 66.2 → 69.0 | 0 → 0 |
| Left rear | top | 18.9 → 16.1 | 2.2 → 2.0 | 100.00 → 100.00 | 0 → 0 | 32.7 → 24.2 | 26.3 → 34.4 | 73.0 → 74.8 | 0 → 0 |
| Left rear | bottom | 20.8 → 18.9 | 4.4 → 4.1 | 100.00 → 100.00 | 0 → 0 | 18.7 → 10.5 | 30.1 → 32.0 | 64.6 → 63.0 | 0 → 0 |
| Right rear | whole | 11.3 → 9.8 | 3.4 → 3.6 | 100.00 → 100.00 | 0 → 0 | 30.2 → 27.6 | 46.0 → 45.3 | 65.8 → 66.4 | 0 → 0 |
| Right rear | top | 7.0 → 5.6 | 1.9 → 1.6 | 100.00 → 100.00 | 0 → 0 | 29.1 → 26.3 | 41.9 → 41.5 | 84.0 → 85.4 | 0 → 0 |
| Right rear | bottom | 16.5 → 16.8 | 6.0 → 6.5 | 100.00 → 100.00 | 0 → 0 | 30.2 → 22.8 | 40.8 → 44.9 | 56.4 → 55.9 | 0 → 0 |
