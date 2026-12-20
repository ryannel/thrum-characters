# Matched export review

Shared recipe `0caf3a1d297ab8a6` → `429bf608cc2f641b` across 1 subjects.

Each row uses the same source, camera, scale, valid pixels and limits for both meshes. Parentheses give the change in percentage points from the earlier surface. Each valid pixel stays in the denominator, even where the new surface has disappeared. The last column requires every valid pixel to agree for depth, both relief scales and normals.

Lateral tables show the earlier result and the new one. Normals and depth are median absolute errors on shared pixels. Extra and lost show the strongest patch of excess or missing curvature in degrees. Within counts all source neighbourhoods, including failures from missing coverage. Top and bottom are fixed subregions. A lower peak can accompany lost shape elsewhere.

## Mara

Sheet `e22156251a8591d8` · Earlier `1b4a58a085ac50ca` · New `081e68267ff3ae75`

| View | Coverage % | Missing | Extra | Depth % | Local % | Fine % | Normals % | All pixels |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Front | 97.81 (+0.61) | 64474 | 32398 | 44.60 (+0.54) | 38.82 (+1.14) | 58.35 (+0.45) | 52.48 (+1.85) | No |
| Left ¾ | 97.96 (-0.27) | 66210 | 63020 | 58.50 (-3.82) | 47.41 (-2.02) | 57.91 (-0.27) | 50.60 (+1.78) | No |
| Left | 98.65 (-0.50) | 47828 | 39497 | 33.17 (+1.94) | 48.63 (-3.71) | 64.28 (-1.33) | 37.50 (-0.38) | No |
| Left rear | 96.52 (-0.25) | 112653 | 37514 | 45.34 (-0.44) | 36.78 (-1.43) | 47.55 (-0.30) | 41.77 (+0.15) | No |
| Back | 97.28 (+0.22) | 80341 | 108328 | 52.05 (+3.45) | 43.36 (-2.41) | 51.87 (-0.53) | 48.09 (-1.82) | No |
| Right rear | 97.07 (-0.26) | 95295 | 16681 | 35.31 (-0.74) | 38.08 (-0.92) | 48.43 (-0.53) | 42.95 (+1.28) | No |
| Right | 98.83 (-0.40) | 41561 | 31453 | 30.04 (-5.25) | 46.58 (-2.17) | 58.67 (-0.53) | 52.40 (-0.97) | No |
| Right ¾ | 96.01 (+0.29) | 130489 | 49809 | 50.17 (+0.42) | 41.42 (-0.93) | 52.77 (-0.08) | 28.64 (-1.64) | No |
| Crown | 94.83 (-0.35) | 118247 | 6953 | 54.66 (-11.78) | 40.28 (+0.09) | 53.24 (-0.14) | 28.87 (-2.83) | No |
| Under jaw | 97.52 (-0.06) | 59120 | 619653 | 21.64 (-0.49) | 28.17 (-2.15) | 43.82 (-0.26) | 24.19 (-0.55) | No |

### Side views

| View | Band | Normal ° | Depth mm | Coverage % | Outline spill px | Extra ° | Lost ° | Within % | Missing neighbourhood px |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Left ¾ | whole | 20.5 → 16.6 | 3.1 → 3.3 | 90.51 → 93.20 | 302 → 256 | 18.3 → 9.5 | 24.3 → 26.0 | 44.6 → 53.3 | 15792 → 11130 |
| Left ¾ | top | 15.9 → 13.0 | 2.3 → 2.6 | 96.55 → 96.68 | 302 → 256 | 18.3 → 9.5 | 24.3 → 26.0 | 52.7 → 59.5 | 3137 → 2927 |
| Left ¾ | bottom | 10.7 → 11.9 | 11.5 → 11.4 | 74.26 → 80.59 | 0 → 0 | 2.0 → 2.4 | 4.6 → 4.7 | 47.4 → 53.2 | 5324 → 4071 |
| Right ¾ | whole | 33.3 → 27.8 | 3.4 → 2.9 | 70.40 → 73.14 | 0 → 0 | 26.2 → 22.4 | 26.9 → 27.8 | 25.8 → 29.4 | 53676 → 50901 |
| Right ¾ | top | 28.9 → 24.2 | 3.1 → 2.4 | 82.01 → 80.30 | 0 → 0 | 26.2 → 22.4 | 24.4 → 27.8 | 34.5 → 39.2 | 17138 → 18306 |
| Right ¾ | bottom | 19.0 → 14.5 | 2.2 → 5.3 | 20.46 → 39.17 | 0 → 0 | 1.7 → 2.8 | 1.2 → 4.2 | 7.2 → 13.6 | 20353 → 17721 |
| Left | whole | 5.7 → 5.7 | 6.0 → 6.7 | 99.70 → 99.12 | 0 → 0 | 11.5 → 11.0 | 14.5 → 27.2 | 91.4 → 84.2 | 1352 → 4556 |
| Left | top | 5.4 → 5.3 | 5.6 → 6.1 | 100.00 → 100.00 | 0 → 0 | 11.5 → 9.7 | 13.3 → 27.2 | 87.3 → 78.0 | 0 → 0 |
| Left | bottom | 6.0 → 5.7 | 8.1 → 8.2 | 99.10 → 97.37 | 0 → 0 | 1.5 → 5.2 | 4.4 → 4.6 | 97.8 → 94.9 | 1352 → 4436 |
| Right | whole | 12.8 → 12.2 | 5.0 → 7.1 | 99.66 → 99.37 | 0 → 0 | 10.2 → 8.1 | 13.5 → 33.3 | 90.0 → 84.0 | 1740 → 3373 |
| Right | top | 13.0 → 11.0 | 4.9 → 6.5 | 100.00 → 100.00 | 0 → 0 | 10.2 → 5.7 | 13.5 → 22.2 | 87.2 → 79.6 | 0 → 0 |
| Right | bottom | 15.0 → 14.1 | 5.6 → 8.0 | 98.99 → 98.15 | 0 → 0 | 5.0 → 1.1 | 6.7 → 7.0 | 95.0 → 94.2 | 1608 → 2919 |
| Left rear | whole | 21.1 → 19.4 | 3.7 → 3.6 | 100.00 → 100.00 | 0 → 0 | 17.2 → 18.4 | 33.5 → 38.8 | 83.2 → 82.7 | 0 → 0 |
| Left rear | top | 20.6 → 19.8 | 3.7 → 4.1 | 100.00 → 100.00 | 0 → 0 | 17.2 → 12.8 | 23.1 → 35.2 | 77.6 → 78.0 | 0 → 0 |
| Left rear | bottom | 19.5 → 19.3 | 3.2 → 2.9 | 100.00 → 100.00 | 0 → 0 | 9.1 → 13.7 | 7.9 → 7.7 | 95.8 → 95.9 | 0 → 0 |
| Right rear | whole | 11.2 → 12.4 | 4.3 → 6.1 | 99.97 → 99.94 | 0 → 0 | 19.6 → 17.2 | 32.5 → 33.6 | 79.1 → 78.8 | 541 → 820 |
| Right rear | top | 9.9 → 10.1 | 4.8 → 6.6 | 100.00 → 100.00 | 0 → 0 | 10.8 → 10.8 | 26.4 → 32.0 | 74.9 → 74.0 | 0 → 0 |
| Right rear | bottom | 12.2 → 12.9 | 3.4 → 4.4 | 99.90 → 99.82 | 0 → 0 | 8.6 → 7.3 | 7.6 → 9.3 | 96.4 → 95.5 | 541 → 820 |
