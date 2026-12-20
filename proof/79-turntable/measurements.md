# Turntable measurements

[Protocol](protocol.md) · [Per view](views.csv) · [Per pair](pairs.csv) · [Costs](ledger.json)

Each run name links to the complete sheet. A blocked sheet is included only for diagnosing capture failures. The first row per method and person checks the prompt. The three following rows test repeatability. All angles are estimates on the same frozen mesh per person. The front is fixed at zero. The first and last diagonals give the angle away from front in each direction. The remaining columns show the largest absolute yaw error anywhere on the ring, the shortest and longest turn between neighbours, and estimated camera elevation for the two end views.

| Run | Colour | Front ID median / P95 mm | Left / right diagonals | Max miss | Steps | Above | Below |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [pilot/orla/137](pilot-orla-137-sheet.jpg) · [data](pilot/orla/137/metrics.json) · [receipt](pilot/orla/137/receipt.json) | blocked | 0.81 / 1.47 | 32.3° / 34.5° | 12.7° | 32.3°–65.7° | 59.3° | -49.0° |
| [orla/137](orla-137-sheet.jpg) · [data](orla/137/metrics.json) · [receipt](orla/137/receipt.json) | clear | 0.94 / 1.61 | 32.4° / 38.3° | 12.6° | 32.4°–60.1° | 76.8° | -56.2° |
| [orla/2801](orla-2801-sheet.jpg) · [data](orla/2801/metrics.json) · [receipt](orla/2801/receipt.json) | clear | 1.46 / 2.84 | 34.3° / 35.1° | 10.7° | 34.3°–62.8° | 79.4° | -58.6° |
| [orla/4919](orla-4919-sheet.jpg) · [data](orla/4919/metrics.json) · [receipt](orla/4919/receipt.json) | clear | 0.81 / 1.32 | 35.4° / 28.9° | 16.1° | 28.9°–66.0° | 79.1° | -85.3° |
| [orla/8179](orla-8179-sheet.jpg) · [data](orla/8179/metrics.json) · [receipt](orla/8179/receipt.json) | clear | 0.62 / 1.07 | 36.9° / 36.1° | 8.9° | 36.1°–60.9° | 79.8° | -65.0° |
| [arun/137](arun-137-sheet.jpg) · [data](arun/137/metrics.json) · [receipt](arun/137/receipt.json) | blocked | 0.40 / 0.71 | 31.4° / 31.8° | 13.6° | 31.4°–62.7° | 79.4° | -59.6° |
| [arun/2801](arun-2801-sheet.jpg) · [data](arun/2801/metrics.json) · [receipt](arun/2801/receipt.json) | blocked | 0.31 / 0.60 | 35.0° / 34.9° | 10.1° | 34.9°–59.3° | 80.9° | -23.5° |
| [arun/4919](arun-4919-sheet.jpg) · [data](arun/4919/metrics.json) · [receipt](arun/4919/receipt.json) | blocked | 1.35 / 3.46 | 32.6° / 30.4° | 14.6° | 30.4°–65.8° | 81.4° | -60.0° |
| [arun/8179](arun-8179-sheet.jpg) · [data](arun/8179/metrics.json) · [receipt](arun/8179/receipt.json) | blocked | 0.35 / 0.75 | 33.3° / 30.0° | 15.0° | 30.0°–60.1° | 73.2° | -60.9° |
| [hybrid/orla/137](hybrid-orla-137-sheet.jpg) · [data](hybrid/orla/137/metrics.json) · [receipt](hybrid/orla/137/receipt.json) | clear | 0.59 / 1.46 | 34.7° / 35.3° | 10.3° | 34.7°–56.2° | 75.4° | -72.3° |
| [hybrid/orla/2801](hybrid-orla-2801-sheet.jpg) · [data](hybrid/orla/2801/metrics.json) · [receipt](hybrid/orla/2801/receipt.json) | clear | 0.50 / 1.25 | 37.3° / 36.7° | 9.3° | 36.7°–62.6° | 77.9° | -65.7° |
| [hybrid/orla/4919](hybrid-orla-4919-sheet.jpg) · [data](hybrid/orla/4919/metrics.json) · [receipt](hybrid/orla/4919/receipt.json) | clear | 1.52 / 2.50 | 34.9° / 36.6° | 10.1° | 34.9°–60.7° | 78.4° | -70.6° |
| [hybrid/orla/8179](hybrid-orla-8179-sheet.jpg) · [data](hybrid/orla/8179/metrics.json) · [receipt](hybrid/orla/8179/receipt.json) | clear | 1.41 / 2.00 | 35.4° / 35.6° | 9.6° | 35.4°–61.4° | 81.3° | -74.0° |
| [hybrid/arun/137](hybrid-arun-137-sheet.jpg) · [data](hybrid/arun/137/metrics.json) · [receipt](hybrid/arun/137/receipt.json) | blocked | 0.76 / 1.52 | 32.0° / 32.0° | 13.0° | 32.0°–60.0° | 82.7° | -73.2° |
| [hybrid/arun/2801](hybrid-arun-2801-sheet.jpg) · [data](hybrid/arun/2801/metrics.json) · [receipt](hybrid/arun/2801/receipt.json) | blocked | 0.82 / 1.51 | 34.2° / 27.3° | 17.7° | 27.3°–65.5° | 79.9° | -63.2° |
| [hybrid/arun/4919](hybrid-arun-4919-sheet.jpg) · [data](hybrid/arun/4919/metrics.json) · [receipt](hybrid/arun/4919/receipt.json) | blocked | 0.63 / 1.51 | 33.7° / 36.1° | 11.3° | 33.7°–58.5° | 77.3° | -56.5° |
| [hybrid/arun/8179](hybrid-arun-8179-sheet.jpg) · [data](hybrid/arun/8179/metrics.json) · [receipt](hybrid/arun/8179/receipt.json) | blocked | 0.48 / 1.23 | 31.0° / 29.7° | 15.3° | 29.7°–61.3° | 78.1° | -71.1° |

## Fresh seeds

The next table excludes the first run. Error is the mean absolute yaw error across the seven non-front stops and three fresh seeds. Spread is the standard deviation at each stop across seeds, reported as the median and maximum. The diagonal means use both estimates of the angle away from front. The width columns pool the absolute differences for every pair of fresh seeds over 188 rows at each of the eight level stops. A different pitch or scale can change this number.

| Person | Method | Error | Spread median / max | Diagonal mean | Width median / P95 mm | Missing row pairs |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| orla | fixed | 5.17° | 0.98° / 3.19° | 34.5° | 2.53 / 8.40 | 0 / 4512 |
| orla | hybrid | 4.94° | 0.99° / 1.81° | 36.1° | 1.52 / 6.66 | 0 / 4512 |
| arun | fixed | 4.58° | 1.01° / 4.16° | 32.7° | 4.78 / 15.79 | 0 / 4512 |
| arun | hybrid | 5.05° | 1.80° / 3.72° | 32.0° | 2.55 / 7.63 | 0 / 4512 |

## Direct eye spacing check

Measure the distance between the two eye centres, each the midpoint of the two lid corners. Divide the diagonal spacing by front spacing from the same sheet. For level orthographic cameras, one magnification and an eye line parallel to the front image, the ratio at 45° would be cos(45°) or 70.7%. The calculation needs no mesh. A wider ratio could result from a shallower turn, local facial distortion or a larger head in the second cell. Landmark detection also has error. [Individual ratios and alternate landmarks](spacing.csv).

| Person | Method | Mean across all eight diagonals | Range |
| --- | --- | ---: | ---: |
| orla | fixed | 83.7% | 78.6–87.8% |
| orla | hybrid | 82.2% | 80.0–84.5% |
| arun | fixed | 85.8% | 84.0–89.4% |
| arun | hybrid | 84.6% | 82.9–86.2% |

## Pole coverage and detail

Mean over fresh seeds. Gain counts new area over the eight level views on the fixed comparison head. Blind area is what remains after both steep views. Counts are potential line of sight at incidence cosine at least 0.5. They do not verify skin, beard or depth. A wide uninformative mask can score well. The last column is median high frequency contrast inside the original cells, which includes noise and hair.

| Person | Method | Region | Pitch range | Extra mm² | Still blind mm² | Projected px/mm² | Fine contrast |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| orla | fixed | above | 79.1° to 79.8° | 6436 | 0 | 83.9 | 1.49% |
| orla | fixed | below | -85.3° to -58.6° | 2863 | 440 | 86.2 | 0.77% |
| orla | hybrid | above | 77.9° to 81.3° | 6200 | 0 | 84.7 | 1.57% |
| orla | hybrid | below | -74.0° to -65.7° | 2950 | 439 | 83.9 | 0.89% |
| arun | fixed | above | 73.2° to 81.4° | 7940 | 0 | 67.6 | 2.93% |
| arun | fixed | below | -60.9° to -23.5° | 1503 | 418 | 60.7 | 10.21% |
| arun | hybrid | above | 77.3° to 79.9° | 8317 | 0 | 63.8 | 2.96% |
| arun | hybrid | below | -71.1° to -56.5° | 1537 | 442 | 58.8 | 9.82% |

## Earlier orbit comparison

One earlier portrait-only request per person, without matched seeds. This gives context for magnitude only.

| Person | Diagonals | Left / right profiles | Above | Below | Lighting |
| --- | ---: | ---: | ---: | ---: | --- |
| [orla](../78-depth/orla/coverage.json) | 33.2° / 33.8° | 92.3° / 97.4° | 71.3° | -59.6° | clear |
| [arun](../78-depth/arun/coverage.json) | 33.4° / 24.1° | 89.2° / 91.2° | 75.9° | -59.4° | blocked |
