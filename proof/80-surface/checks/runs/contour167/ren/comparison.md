# Matched export review

Shared recipe `0caf3a1d297ab8a6` → `429bf608cc2f641b` across 1 subjects.

Each row uses the same source, camera, scale, valid pixels and limits for both meshes. Parentheses give the change in percentage points from the earlier surface. Each valid pixel stays in the denominator, even where the new surface has disappeared. The last column requires every valid pixel to agree for depth, both relief scales and normals.

Lateral tables show the earlier result and the new one. Normals and depth are median absolute errors on shared pixels. Extra and lost show the strongest patch of excess or missing curvature in degrees. Within counts all source neighbourhoods, including failures from missing coverage. Top and bottom are fixed subregions. A lower peak can accompany lost shape elsewhere.

## Ren

Sheet `c8e360ae4bf0f691` · Earlier `8414a467685024ec` · New `f8ce4027036a6756`

| View | Coverage % | Missing | Extra | Depth % | Local % | Fine % | Normals % | All pixels |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Front | 99.18 (+0.11) | 20528 | 24364 | 61.25 (-1.20) | 42.40 (+1.04) | 56.73 (+0.41) | 70.45 (+2.49) | No |
| Left ¾ | 98.15 (-0.35) | 48072 | 55440 | 50.03 (-7.67) | 44.27 (-1.38) | 58.39 (-0.35) | 45.98 (-0.24) | No |
| Left | 98.68 (-0.48) | 34781 | 91523 | 50.97 (-1.95) | 48.19 (-1.96) | 60.93 (-0.95) | 31.55 (-1.04) | No |
| Left rear | 96.82 (+0.22) | 78693 | 94905 | 59.14 (-2.18) | 44.01 (+2.17) | 55.50 (+0.63) | 55.13 (+1.37) | No |
| Back | 98.54 (-0.20) | 35053 | 101948 | 57.23 (-3.80) | 51.16 (+2.48) | 59.40 (-0.12) | 40.79 (-1.15) | No |
| Right rear | 97.31 (+0.12) | 66646 | 75405 | 51.46 (-4.80) | 46.65 (+1.22) | 53.38 (+0.32) | 41.81 (+0.22) | No |
| Right | 98.70 (-0.08) | 34460 | 72947 | 52.12 (-3.10) | 42.11 (-1.59) | 51.29 (-0.16) | 62.46 (-1.53) | No |
| Right ¾ | 98.46 (+0.11) | 39691 | 65902 | 60.96 (+0.35) | 46.80 (+2.58) | 54.87 (+0.52) | 50.21 (-3.14) | No |
| Crown | 98.75 (-0.14) | 24326 | 50386 | 68.17 (-5.92) | 57.47 (-1.06) | 66.76 (-0.40) | 38.99 (+4.04) | No |
| Under jaw | 93.68 (+0.28) | 124197 | 623076 | 21.35 (+1.03) | 28.56 (+0.78) | 44.84 (-0.18) | 26.12 (-0.79) | No |

### Side views

| View | Band | Normal ° | Depth mm | Coverage % | Outline spill px | Extra ° | Lost ° | Within % | Missing neighbourhood px |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Left ¾ | whole | 17.0 → 14.2 | 2.8 → 2.9 | 90.20 → 89.26 | 92 → 0 | 23.5 → 14.5 | 26.6 → 26.5 | 45.7 → 56.5 | 15777 → 17065 |
| Left ¾ | top | 12.5 → 12.1 | 1.9 → 2.5 | 95.17 → 91.89 | 92 → 0 | 21.6 → 13.8 | 23.7 → 26.5 | 58.9 → 65.3 | 3719 → 6085 |
| Left ¾ | bottom | 16.1 → 12.8 | 7.6 → 7.2 | 88.86 → 87.94 | 0 → 0 | 11.9 → 2.9 | 16.7 → 10.1 | 48.8 → 61.1 | 2372 → 2780 |
| Right ¾ | whole | 18.2 → 17.7 | 3.6 → 3.2 | 88.99 → 89.34 | 6 → 0 | 21.2 → 17.6 | 22.4 → 22.2 | 49.3 → 51.9 | 18234 → 17609 |
| Right ¾ | top | 14.4 → 14.1 | 2.9 → 2.5 | 93.80 → 92.69 | 6 → 0 | 21.2 → 17.6 | 20.1 → 20.3 | 59.4 → 62.3 | 4627 → 5482 |
| Right ¾ | bottom | 10.4 → 11.2 | 2.0 → 1.9 | 82.13 → 84.56 | 0 → 0 | 11.7 → 10.3 | 10.5 → 10.7 | 47.7 → 51.1 | 4924 → 4189 |
| Left | whole | 10.2 → 10.7 | 3.5 → 4.8 | 99.98 → 99.90 | 0 → 0 | 39.5 → 17.8 | 17.5 → 32.0 | 85.9 → 80.9 | 819 → 1484 |
| Left | top | 9.7 → 10.7 | 3.0 → 4.5 | 100.00 → 100.00 | 0 → 0 | 39.5 → 16.6 | 17.5 → 32.0 | 77.8 → 74.8 | 0 → 0 |
| Left | bottom | 12.6 → 11.5 | 6.5 → 6.3 | 99.94 → 99.70 | 0 → 0 | 9.7 → 8.1 | 7.0 → 10.2 | 95.2 → 93.2 | 819 → 1484 |
| Right | whole | 7.8 → 7.6 | 3.0 → 3.4 | 100.00 → 100.00 | 0 → 0 | 7.9 → 7.4 | 9.9 → 18.3 | 91.0 → 86.6 | 0 → 0 |
| Right | top | 7.3 → 6.9 | 2.2 → 2.5 | 100.00 → 100.00 | 0 → 0 | 7.9 → 5.7 | 9.9 → 18.3 | 86.8 → 82.3 | 0 → 0 |
| Right | bottom | 9.7 → 9.3 | 4.6 → 5.1 | 100.00 → 100.00 | 0 → 0 | 2.8 → 2.5 | 5.3 → 4.6 | 97.8 → 98.2 | 0 → 0 |
| Left rear | whole | 13.5 → 13.4 | 3.4 → 4.3 | 99.77 → 99.96 | 0 → 49 | 32.4 → 17.9 | 28.4 → 42.9 | 77.8 → 77.9 | 1194 → 211 |
| Left rear | top | 14.2 → 16.4 | 2.3 → 3.6 | 100.00 → 100.00 | 0 → 0 | 32.4 → 9.6 | 24.0 → 33.7 | 79.7 → 74.8 | 0 → 0 |
| Left rear | bottom | 12.8 → 11.9 | 4.9 → 4.8 | 99.34 → 99.89 | 0 → 49 | 14.6 → 8.1 | 9.4 → 8.9 | 87.9 → 92.5 | 1194 → 211 |
| Right rear | whole | 9.6 → 9.8 | 2.9 → 3.3 | 99.70 → 99.62 | 0 → 0 | 20.5 → 16.9 | 27.6 → 33.0 | 83.7 → 83.5 | 1858 → 2250 |
| Right rear | top | 7.2 → 7.2 | 2.5 → 3.0 | 100.00 → 100.00 | 0 → 0 | 20.5 → 16.9 | 22.3 → 26.0 | 81.6 → 80.1 | 0 → 0 |
| Right rear | bottom | 10.9 → 11.4 | 3.3 → 3.5 | 99.14 → 98.91 | 0 → 0 | 10.4 → 10.8 | 13.1 → 11.4 | 93.0 → 92.7 | 1858 → 2250 |
