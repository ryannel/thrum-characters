# How much of the correction comes from depth?

[Study](README.md) · [Test design](stage-protocol.md) · [Signed intervention](section-response.md) · [Numerical results](stage.csv) · [Reproduction](reproduction.md)

The narrow section alone overstates the contribution of the initial range update. On Orla, a ten-view fit with all depth removed finishes at 20.4 mm, only one ruler sample wider than the full fit. The height above the same chord changes from 21.00 to 23.42 mm. A width at half height cannot show this change. The two unaltered source heights are 25.51 and 23.27 mm in the frozen calibrations.

The [ablation](stage.py) keeps the saved inputs, the depth-blind scaffold and the frozen registration. The early stage consists of three frontal updates along camera rays. Both image coordinates stay exactly fixed. The later stages are the joint cage, the subdivided surface and the export adjustments. The following comparisons use raw GLBs before separate insert clearance, with the original rig checks. They do not change any experiment in the private viewer.

## Remove one input at the frontal update

“Skip” bypasses only the first stage. “Normals first” and “Depth first” isolate one term at that stage. All three then use both terms in the joint updates. “Depth only early” uses both for the first stage and suppresses range observations thereafter. “No depth” uses the normal terms in both stages. The normal maps also help camera recovery for every row, including the no-depth control.

### Orla

Widths and final height are model mm. Area is the integral of relief in square mm. Source rows report the original measurements on the same axis. “First” gives the unchanged scaffold for the bypass row.

| Fit | First | Joint | Cage | Fine | Final width | Height | Area |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Portrait depth | — | — | — | — | 19.4 | 25.51 | 520.6 |
| Sheet depth | — | — | — | — | 18.2 | 23.27 | 452.0 |
| [No depth](orla/scores/saved/off.json) | 22.2 | 20.4 | 20.4 | 20.4 | 20.4 | 21.00 | 447.7 |
| [Skip first step](orla/stage/saved-bypass.json) | 22.6 | 20.8 | 20.8 | 20.4 | 20.4 | 22.82 | 484.0 |
| [Normals first](orla/stage/saved-normals.json) | 22.2 | 20.8 | 20.8 | 20.4 | 20.4 | 22.89 | 484.2 |
| [Depth first](orla/stage/saved-ranges.json) | 20.8 | 20.4 | 20.4 | 20.2 | 20.2 | 23.41 | 490.4 |
| [Depth only early](orla/stage/saved-early.json) | 20.6 | 20.2 | 20.2 | 20.4 | 20.4 | 22.85 | 481.4 |
| [Full ten](orla/scores/saved/ten.json) | 20.6 | 20.4 | 20.4 | 20.2 | 20.2 | 23.42 | 489.8 |

### Arun

Widths and final height are model mm. Area is the integral of relief in square mm. Source rows report the original measurements on the same axis. “First” gives the unchanged scaffold for the bypass row.

| Fit | First | Joint | Cage | Fine | Final width | Height | Area |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Portrait depth | — | — | — | — | 21.2 | 21.20 | 469.6 |
| Sheet depth | — | — | — | — | 22.2 | 29.62 | 665.7 |
| [No depth](arun/scores/saved/off.json) | 24.2 | 24.2 | 24.2 | 24.4 | 24.4 | 21.08 | 508.8 |
| [Skip first step](arun/stage/saved-bypass.json) | 24.8 | 23.8 | 23.8 | 23.6 | 23.6 | 22.69 | 537.6 |
| [Normals first](arun/stage/saved-normals.json) | 24.2 | 23.6 | 23.6 | 23.2 | 23.2 | 22.90 | 539.5 |
| [Depth first](arun/stage/saved-ranges.json) | 24.2 | 23.6 | 23.6 | 23.2 | 23.2 | 23.09 | 540.4 |
| [Depth only early](arun/stage/saved-early.json) | 23.8 | 24.0 | 24.0 | 24.0 | 24.0 | 22.85 | 544.8 |
| [Full ten](arun/scores/saved/ten.json) | 23.8 | 23.6 | 23.6 | 23.2 | 23.2 | 23.14 | 540.4 |

## How much remains after the joint fit?

With normal terms enabled, turn frontal ranges and later ranges on and off separately. The early effect is the change in the final export when the first update gains range values. The late effect does the same for subsequent stages. Interaction is the change in the early effect when later ranges are present. Total compares full ten with no depth. A negative width change is a narrowing.

| Person | Measure | Early alone | Early with late | Late alone | Late with early | Interaction | Total |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Orla | width | +0.00 | -0.20 | +0.00 | -0.20 | -0.20 | -0.20 |
| Orla | height | +1.86 | +0.52 | +1.90 | +0.56 | -1.34 | +2.42 |
| Orla | area | +33.73 | +5.57 | +36.58 | +8.42 | -28.16 | +42.15 |
| Arun | width | -0.40 | +0.00 | -1.20 | -0.80 | +0.40 | -1.20 |
| Arun | height | +1.77 | +0.24 | +1.81 | +0.28 | -1.53 | +2.05 |
| Arun | area | +36.02 | +0.90 | +30.77 | -4.35 | -35.12 | +31.67 |

All four versions share the same starting shape. The two switches affect the evolving geometry and the weights of subsequent observations. These are paired differences for this particular procedure. They do not decompose the initial improvement relative to study 75 into independent causes.

## Camera consequences

Absolute agreement on the four independent views and the extra close view. The last three columns give percentages on the sheet-front bridge. Every result below fails the full requirements. The linked records above include every view, the two relief bands, coverage, errors on the full dressed GLB and fixed windows.

### Orla · percentages

| Fit | Front | Left | Back | Right | Portrait | Bridge | Local | Fine |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No depth | 59.09 | 32.46 | 42.58 | 34.92 | 44.49 | 65.89 | 42.53 | 63.70 |
| Skip first step | 71.90 | 53.05 | 61.53 | 61.82 | 63.94 | 91.09 | 50.77 | 62.26 |
| Normals first | 72.00 | 53.04 | 61.53 | 61.79 | 63.92 | 91.74 | 52.21 | 62.58 |
| Depth first | 73.27 | 52.75 | 61.54 | 61.56 | 64.79 | 92.50 | 56.47 | 63.45 |
| Depth only early | 68.79 | 31.07 | 42.61 | 35.49 | 53.01 | 90.53 | 51.09 | 63.80 |
| Full ten | 73.30 | 52.74 | 61.53 | 61.54 | 64.85 | 92.64 | 56.76 | 63.54 |

### Arun · percentages

| Fit | Front | Left | Back | Right | Portrait | Bridge | Local | Fine |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No depth | 41.77 | 17.75 | 54.18 | 25.65 | 21.88 | 35.09 | 20.35 | 62.13 |
| Skip first step | 51.08 | 35.35 | 74.41 | 40.87 | 27.18 | 43.21 | 30.68 | 59.10 |
| Normals first | 51.25 | 35.35 | 74.41 | 40.84 | 27.57 | 43.92 | 31.85 | 59.54 |
| Depth first | 52.59 | 35.15 | 74.40 | 40.71 | 28.20 | 44.85 | 34.69 | 61.14 |
| Depth only early | 46.29 | 17.68 | 54.19 | 25.65 | 25.42 | 37.66 | 23.96 | 63.06 |
| Full ten | 52.56 | 35.14 | 74.40 | 40.71 | 28.12 | 44.81 | 34.82 | 61.24 |

Relative to skipping the first step, the full recipe improves frontal depth by 1.40 and 1.48 percentage points, and local relief at the frontal bridge by 5.99 and 4.14 points. Both left views decline by less than a third of a point. Compared with disabling depth throughout, the full recipe improves absolute bridge agreement from 65.89% to 92.64% for Orla and from 35.09% to 44.81% for Arun. The finest band loses 0.16 and 0.89 points there.

On both people the joint fit reproduces much of the first-stage change even if the first step is skipped. Keeping the early frontal update and removing the later ranges leaves particularly large profile errors. The location of the first failure and the contribution of the fix to the final shape are separate measurements.

[Orla fits](checks/stage-orla-saved.txt) · [Arun fits](checks/stage-arun-saved.txt) · [Orla renders](checks/stage-orla-saved-scores.txt) · [Arun renders](checks/stage-arun-saved-scores.txt)
