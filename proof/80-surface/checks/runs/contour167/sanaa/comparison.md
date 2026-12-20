# Matched export review

Shared recipe `0caf3a1d297ab8a6` → `429bf608cc2f641b` across 1 subjects.

Each row uses the same source, camera, scale, valid pixels and limits for both meshes. Parentheses give the change in percentage points from the earlier surface. Each valid pixel stays in the denominator, even where the new surface has disappeared. The last column requires every valid pixel to agree for depth, both relief scales and normals.

Lateral tables show the earlier result and the new one. Normals and depth are median absolute errors on shared pixels. Extra and lost show the strongest patch of excess or missing curvature in degrees. Within counts all source neighbourhoods, including failures from missing coverage. Top and bottom are fixed subregions. A lower peak can accompany lost shape elsewhere.

## Sanaa

Sheet `6af6bdb9200b9a19` · Earlier `e553124a26f49c3a` · New `08cb6af69da62eec`

| View | Coverage % | Missing | Extra | Depth % | Local % | Fine % | Normals % | All pixels |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Front | 98.20 (+0.19) | 61958 | 32355 | 58.35 (-7.19) | 40.69 (-0.44) | 52.50 (+0.34) | 60.07 (+1.27) | No |
| Left ¾ | 98.60 (+0.20) | 52783 | 82037 | 60.55 (-5.41) | 41.54 (-1.29) | 53.14 (-0.37) | 47.17 (-0.88) | No |
| Left | 99.14 (-0.22) | 35033 | 152314 | 48.53 (-0.13) | 47.82 (-3.16) | 61.25 (-0.78) | 52.24 (+4.43) | No |
| Left rear | 97.23 (+0.05) | 96331 | 168689 | 49.84 (-1.00) | 35.98 (+0.19) | 46.74 (+0.24) | 44.53 (-1.06) | No |
| Back | 95.52 (-0.41) | 137921 | 248452 | 46.58 (+4.03) | 41.99 (-0.22) | 51.20 (-0.05) | 60.68 (+2.20) | No |
| Right rear | 95.51 (-0.47) | 158357 | 139712 | 33.46 (+0.16) | 37.27 (+0.13) | 47.21 (-0.12) | 60.94 (+2.78) | No |
| Right | 98.82 (-0.06) | 47979 | 125202 | 45.15 (-3.74) | 45.82 (-0.95) | 57.10 (-0.47) | 70.94 (-0.61) | No |
| Right ¾ | 98.05 (+0.17) | 73403 | 57712 | 60.95 (-3.96) | 41.03 (-1.11) | 52.81 (+0.20) | 40.91 (-0.21) | No |
| Crown | 97.11 (-0.13) | 82844 | 40677 | 64.81 (-3.04) | 41.64 (+0.15) | 50.11 (+0.14) | 54.53 (-0.23) | No |
| Under jaw | 96.61 (-0.10) | 93138 | 699545 | 15.95 (-0.54) | 24.45 (-1.19) | 44.28 (-0.91) | 17.24 (-2.83) | No |

### Side views

| View | Band | Normal ° | Depth mm | Coverage % | Outline spill px | Extra ° | Lost ° | Within % | Missing neighbourhood px |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Left ¾ | whole | 26.8 → 28.7 | 3.0 → 3.9 | 91.45 → 95.07 | 347 → 1411 | 19.9 → 15.2 | 26.8 → 31.6 | 37.6 → 40.9 | 18882 → 10666 |
| Left ¾ | top | 24.0 → 23.8 | 2.5 → 3.2 | 94.27 → 95.92 | 347 → 922 | 19.6 → 15.0 | 26.6 → 31.6 | 40.7 → 44.3 | 5689 → 3958 |
| Left ¾ | bottom | 18.8 → 21.4 | 3.0 → 5.3 | 92.82 → 98.66 | 0 → 489 | 8.0 → 5.0 | 21.9 → 24.1 | 46.6 → 48.9 | 3321 → 387 |
| Right ¾ | whole | 23.7 → 22.5 | 2.6 → 2.7 | 87.94 → 86.52 | 0 → 0 | 20.6 → 14.4 | 31.0 → 29.8 | 36.6 → 36.8 | 30516 → 33830 |
| Right ¾ | top | 19.7 → 18.8 | 2.0 → 2.2 | 92.29 → 91.07 | 0 → 0 | 20.6 → 13.9 | 31.0 → 29.1 | 46.3 → 47.1 | 7914 → 9353 |
| Right ¾ | bottom | 21.2 → 21.7 | 2.5 → 2.9 | 82.26 → 85.58 | 0 → 0 | 14.1 → 14.4 | 31.0 → 29.8 | 32.0 → 32.4 | 10861 → 8648 |
| Left | whole | 7.2 → 7.0 | 4.8 → 5.3 | 100.00 → 100.00 | 0 → 0 | 18.9 → 10.7 | 13.4 → 20.9 | 87.8 → 88.5 | 0 → 0 |
| Left | top | 7.9 → 7.7 | 4.7 → 5.3 | 100.00 → 100.00 | 0 → 0 | 18.9 → 6.0 | 13.4 → 20.9 | 84.3 → 85.5 | 0 → 0 |
| Left | bottom | 7.3 → 6.8 | 4.6 → 4.9 | 100.00 → 100.00 | 0 → 0 | 12.1 → 5.8 | 7.5 → 6.7 | 93.6 → 93.8 | 0 → 0 |
| Right | whole | 6.1 → 6.0 | 5.0 → 5.6 | 100.00 → 100.00 | 0 → 0 | 14.5 → 8.5 | 18.8 → 26.6 | 86.8 → 83.8 | 0 → 0 |
| Right | top | 5.7 → 6.1 | 4.9 → 4.8 | 100.00 → 100.00 | 0 → 0 | 2.8 → 8.5 | 16.5 → 26.6 | 86.5 → 79.9 | 0 → 0 |
| Right | bottom | 6.3 → 6.6 | 5.3 → 6.0 | 100.00 → 100.00 | 0 → 0 | 2.3 → 3.0 | 10.3 → 7.1 | 92.0 → 92.6 | 0 → 0 |
| Left rear | whole | 18.8 → 19.6 | 4.9 → 5.5 | 100.00 → 100.00 | 0 → 0 | 28.8 → 19.4 | 39.4 → 46.9 | 57.3 → 60.6 | 0 → 0 |
| Left rear | top | 18.6 → 20.2 | 4.2 → 5.3 | 100.00 → 100.00 | 0 → 0 | 24.4 → 18.2 | 39.4 → 46.9 | 61.7 → 62.4 | 0 → 0 |
| Left rear | bottom | 15.6 → 16.4 | 4.7 → 4.9 | 100.00 → 100.00 | 0 → 0 | 27.9 → 9.4 | 26.5 → 29.4 | 63.0 → 66.8 | 0 → 0 |
| Right rear | whole | 13.0 → 12.1 | 3.9 → 4.2 | 100.00 → 100.00 | 0 → 0 | 19.2 → 18.4 | 31.3 → 40.9 | 69.3 → 67.9 | 0 → 0 |
| Right rear | top | 11.4 → 10.3 | 2.8 → 2.9 | 100.00 → 100.00 | 0 → 0 | 16.6 → 18.4 | 31.3 → 40.9 | 72.4 → 68.8 | 0 → 0 |
| Right rear | bottom | 11.3 → 11.7 | 4.4 → 4.8 | 100.00 → 100.00 | 0 → 0 | 17.3 → 14.0 | 24.0 → 23.4 | 71.9 → 71.7 | 0 → 0 |
