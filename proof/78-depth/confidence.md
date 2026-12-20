# What happens if a conflicting range loses its direct weight?

[Study](README.md) · [Plan](confidence-protocol.md) · [Input test](cells.md) · [All views](confidence.csv) · [Regions](confidence-regions.csv)

**Keep this as a diagnostic.** Removing direct range pressure at a measured conflict improves joint agreement in 13 of 16 main views. Only 2 improve on the original depth test, 3 on local relief and 6 on fine relief. Across all 42 cameras the trials lose 48,647 covered rays and gain 22,760. The export can fit other outlines better while moving further from the source surface.

The [ablation](confidence_fit.py) changes one weight in the original solve from the first range correction onwards. It targets rays that could fit all other relaxed silhouettes at some depth, but cannot fit them within the recorded range interval. The tests flag 15,233,304 samples across the four sets. Some already have zero range weight. A packed observation retains the fraction of unflagged sites in its four-by-four footprint. At native resolution the flagged value loses its direct range term. The source depth can still affect low-pass filtering and adjacent relief. The cameras, normals, original masks, all acceptance thresholds and all denominators stay fixed. Each trial starts again from registration with the original recipe. Both people had been examined before this trial.

## Each main view after eye clearance

Changes in percentage points relative to the checked ten-view export on the same input. Joint requires the actual GLB hit to satisfy the original depth tolerance and project inside every other relaxed sheet outline. Lost and gained count changes in surface coverage on measured rays.

| Input | View | Depth | Local | Fine | Joint | Lost | Gained |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Orla saved | Front | +0.16 | -0.44 | -0.07 | +0.93 | 843 | 40 |
| Orla saved | Left | -0.37 | -0.09 | -0.01 | -0.09 | 57 | 16 |
| Orla saved | Rear | -0.76 | -0.31 | -0.06 | +0.39 | 935 | 54 |
| Orla saved | Right | -0.34 | -0.16 | -0.04 | +0.75 | 78 | 27 |
| Orla replacement | Front | -2.73 | -0.42 | +0.00 | +0.68 | 138 | 226 |
| Orla replacement | Left | -0.95 | -0.55 | -0.03 | +0.52 | 641 | 836 |
| Orla replacement | Rear | -3.59 | -0.76 | -0.02 | +0.59 | 456 | 174 |
| Orla replacement | Right | -1.07 | -0.37 | +0.01 | +0.53 | 889 | 379 |
| Arun saved | Front | +0.46 | +0.38 | +0.04 | +1.00 | 262 | 7 |
| Arun saved | Left | -0.46 | +0.39 | -0.04 | -0.31 | 264 | 48 |
| Arun saved | Rear | -0.17 | -3.63 | -0.53 | +0.23 | 517 | 43 |
| Arun saved | Right | -0.62 | -0.07 | -0.01 | -0.24 | 248 | 17 |
| Arun replacement | Front | -0.74 | -0.23 | +0.00 | +0.12 | 135 | 142 |
| Arun replacement | Left | -0.51 | +0.06 | +0.04 | +0.06 | 979 | 941 |
| Arun replacement | Rear | -1.12 | -0.39 | -0.02 | +0.03 | 90 | 20 |
| Arun replacement | Right | -1.57 | -0.34 | +0.02 | +0.04 | 255 | 930 |


## Largest regional losses

These are the lowest changes across all main views and the three error bands. Region denominators include source omissions, counted against both fits. Regions can overlap.

| Input | View | Window | Band | Pixels | Before % | After % | Change, pp |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| Arun saved | Rear | crown | local | 294,686 | 69.62 | 43.06 | -26.56 |
| Orla replacement | Rear | crown | depth | 428,099 | 63.08 | 38.80 | -24.29 |
| Orla replacement | Front | underside | depth | 306,938 | 38.80 | 22.76 | -16.05 |
| Orla replacement | Front | lips | depth | 142,674 | 83.96 | 69.01 | -14.95 |
| Orla replacement | Front | jaw | depth | 484,948 | 44.69 | 30.55 | -14.15 |
| Arun replacement | Right | crown | depth | 346,413 | 46.11 | 34.36 | -11.75 |


## Original section and side views

Values in model mm before and after the ablation. The section and both silhouette offsets use the row 19 mm below the pupil line. Positive offsets mean the profile projects forward of its reference.

| Input | Half-relief width | Left offset | Right offset |
| --- | ---: | ---: | ---: |
| Orla saved | 20.2 → 20.2 | 5.08 → 4.77 | 4.84 → 4.53 |
| Orla replacement | 18.8 → 18.8 | 0.92 → 0.92 | 0.51 → 0.51 |
| Arun saved | 23.2 → 23.6 | 2.93 → 1.99 | 3.71 → 2.66 |
| Arun replacement | 22.4 → 22.4 | 3.79 → 3.57 | 5.35 → 5.23 |


## Unused portrait measurements

The replacement fits use no close portrait depth. These percentages compare both exports in the unchanged close camera.

| Person | Depth % | Local % | Fine % |
| --- | ---: | ---: | ---: |
| Orla | 41.76 → 40.60 | 37.78 → 37.98 | 58.12 → 58.18 |
| Arun | 22.72 → 22.74 | 22.78 → 22.72 | 48.33 → 48.34 |


## Audit

The [camera](confidence.csv) and [region](confidence-regions.csv) files contain counts. Divide agreeing counts by measured sites for full views, and by measured sites plus missing source values for regional scores. A missing mesh hit never agrees. The JSON files preserve per-band distributions, coherent patches, exclusions and the actual GLB hashes.

| Trial | Geometry | Evaluation |
| --- | --- | --- |
| Orla saved | [Fit and motion](orla/conflicts/saved.json) | [Per-pixel scores](orla/conflicts/saved-scores.json) |
| Orla replacement | [Fit and motion](orla/conflicts/direct.json) | [Per-pixel scores](orla/conflicts/direct-scores.json) |
| Arun saved | [Fit and motion](arun/conflicts/saved.json) | [Per-pixel scores](arun/conflicts/saved-scores.json) |
| Arun replacement | [Fit and motion](arun/conflicts/direct.json) | [Per-pixel scores](arun/conflicts/direct-scores.json) |


The four experimental exports remain private. All four passed the same pose and swept motion checks. The [validator](checks/glb-confidence.txt) covered the four raw files and their four checked versions. See the [first fit](checks/confidence-orla.txt), [transfer](checks/confidence-others.txt) and native evaluations for [Orla saved](checks/confidence-eval-orla.txt), [Arun saved and Orla replacement](checks/confidence-eval-pair.txt) and [Arun replacement](checks/confidence-eval-direct.txt).
