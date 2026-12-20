# Could the starting shape be setting the wrong depth scale?

[Study](README.md) · [Test design](scale-protocol.md) · [Every camera](scale-summary.csv) · [Every prediction](scale-witnesses.csv) · [Scale estimator](../../pipeline/depth/epipolar.py)

The original range conversion is tied to a depth-independent starting shape. The alternative uses only the source depth codes, fixed cameras and other silhouettes. It works on the known solids. On the captured sheets it usually makes the prediction of an unused outline worse. Neither alternative qualified for a new shape experiment. The original measurements stand.

![Held outline agreement before and after each calibration](scale.jpg)

## One quantity two cameras should agree on

Take two orthographic cameras A and B. In the front and exact profile case, the closest part of each frontal row should coincide with the outer edge of that profile at the same height. In general take strips perpendicular to the two viewing directions. Within each strip, find the furthest point along the projection of A’s direction towards its observer in B’s image. A closer object hiding that point in A would have to project even further. This test therefore works through limb overlap as well as on a convex shape.

The measured quantity is an extreme. A stray foreground pixel can matter. The test assumes a common, completely framed exterior. Use the original pixel centres. Fit on the packed grid, measure on the native grids, and include missing strips as failures. A strip is two coarser-pixel pitches wide. The extra CSV columns mark cropping at either frame. The supplement also reports results after omitting these strips.

For each proposed slope, take the maximum projected coordinate in each strip and solve the intercept by weighted median. Give each witness image equal total weight. Sample the profile in 128 intervals and refine sampled local minima. There is no guarantee of finding every minimum. Projection depends only on the two cameras, the source range and the witness mask. A single affine conversion applies across the source.

## Calibrated controls

The known conversion is 1.31 times the code plus a fixed offset. The initial comparison uses the codes directly. The second and third estimates use two perpendicular witnesses or four tilted cameras. In the last column each perpendicular camera label is rotated by 17° while the mask stays put. Errors are median absolute depth in source pixel pitches.

| Case | Px per unit | Start | Perp. slope | Error | Tilted slope | Error | Wrong pose slope | Error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Solid | 2.00 | 11.95 | 1.30973 | 0.48 | 1.32007 | 0.73 | 1.36993 | 1.37 |
| Head | 2.00 | 14.37 | 1.31036 | 0.47 | 1.30757 | 0.74 | 1.37605 | 3.18 |
| Body | 350.00 | 18.20 | 1.31060 | 0.43 | 1.30801 | 0.61 | 0.60756 | 10.92 |

The solid and head use mm. The full body uses metres. Foreground centres can fall half a pixel inside a true boundary. Even the exact distances have nonzero strip errors on another grid. The [control records](control/scale.json) include this floor, P95 and an unused tilted camera for every case. This is a calibration check, separate from the [clean reconstruction test](controls.md) with known metric depth.

## Cameras left out of the scale estimate

Each row tests one of the four main source images. The first estimate uses four diagonal outlines and tests the two perpendicular outlines. The other estimate reverses their roles. The source images exclude the supplementary close portrait. These cameras were held out of the additional scale estimate only. They are part of the original registration.

Factor divides the estimated slope by the original one. Old and new give the percentage within 2.896 mm of the measured outline. Coverage is the share of all strips where both measurements exist. Median and P95 include missing strips at infinity, shown as a dash. The last two columns give changes in median normal disagreement in degrees at 0.4 and 1.6 mm. Positive means worse.

### Estimate from diagonal outlines and test on perpendicular outlines

Agreement improves in 2 of 16 comparisons. The median change is -21.69 percentage points. Typical normal disagreement changes by +0.34° and +1.37°.

| Person | Sheet | Source | Factor | Old % | New % | Cover % | Median | P95 | Δ 0.4 | Δ 1.6 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Orla | Saved | Front | 1.108 | 47.4 | 31.6 | 98.6 | 4.26 | 16.00 | +0.26 | +0.08 |
| Orla | Saved | Left | 0.503 | 22.5 | 2.5 | 99.0 | 18.72 | 42.81 | +4.43 | +7.27 |
| Orla | Saved | Back | 0.889 | 58.3 | 8.7 | 99.4 | 7.88 | 18.56 | +0.64 | +1.11 |
| Orla | Saved | Right | 0.761 | 32.1 | 4.6 | 98.9 | 10.42 | 26.57 | -0.19 | +2.15 |
| Orla | Replacement | Front | 0.977 | 55.9 | 57.9 | 99.4 | 2.41 | 17.56 | -0.01 | +0.10 |
| Orla | Replacement | Left | 0.302 | 25.1 | 1.7 | 99.4 | 24.53 | 40.94 | +10.11 | +10.78 |
| Orla | Replacement | Back | 0.758 | 48.3 | 4.0 | 99.5 | 13.05 | 27.85 | +2.42 | +3.47 |
| Orla | Replacement | Right | 0.758 | 29.2 | 3.5 | 99.6 | 10.57 | 26.52 | +1.54 | +3.36 |
| Arun | Saved | Front | 0.984 | 32.2 | 17.1 | 97.1 | 5.40 | 13.37 | -0.01 | -0.00 |
| Arun | Saved | Left | 0.000 | 19.0 | 1.5 | 91.1 | 31.05 | — | +14.27 | +12.79 |
| Arun | Saved | Back | 1.030 | 51.5 | 21.8 | 85.2 | 4.41 | — | -0.12 | -0.24 |
| Arun | Saved | Right | 0.729 | 32.2 | 3.2 | 91.3 | 15.59 | — | +2.76 | +3.86 |
| Arun | Replacement | Front | 0.975 | 17.8 | 18.4 | 97.5 | 4.92 | 18.27 | +0.00 | +0.10 |
| Arun | Replacement | Left | 1.037 | 34.8 | 7.0 | 92.3 | 11.59 | — | -0.14 | -0.28 |
| Arun | Replacement | Back | 1.025 | 72.5 | 54.8 | 86.8 | 2.65 | — | -0.05 | -0.07 |
| Arun | Replacement | Right | 0.841 | 32.5 | 15.0 | 92.1 | 9.05 | — | +0.43 | +1.63 |


### Estimate from perpendicular outlines and test on diagonal outlines

Agreement improves in 4 of 16 comparisons. The median change is -2.30 percentage points. Typical normal disagreement changes by +0.20° and +0.50°.

| Person | Sheet | Source | Factor | Old % | New % | Cover % | Median | P95 | Δ 0.4 | Δ 1.6 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Orla | Saved | Front | 0.895 | 62.7 | 53.3 | 97.9 | 2.66 | 32.96 | +0.08 | +0.53 |
| Orla | Saved | Left | 1.123 | 20.5 | 19.0 | 98.2 | 10.54 | 27.07 | -0.16 | -0.70 |
| Orla | Saved | Back | 0.923 | 36.4 | 21.4 | 98.2 | 6.29 | 16.84 | +0.40 | +0.70 |
| Orla | Saved | Right | 1.025 | 18.6 | 16.8 | 97.7 | 8.11 | 22.75 | +0.08 | -0.09 |
| Orla | Replacement | Front | 0.811 | 69.1 | 37.1 | 98.4 | 3.85 | 25.68 | +0.47 | +1.60 |
| Orla | Replacement | Left | 1.021 | 26.4 | 9.0 | 98.6 | 10.97 | 25.92 | -0.11 | -0.21 |
| Orla | Replacement | Back | 0.834 | 29.8 | 11.5 | 98.9 | 7.33 | 19.08 | +1.47 | +2.12 |
| Orla | Replacement | Right | 0.861 | 24.7 | 7.7 | 97.7 | 8.25 | 26.74 | +0.69 | +1.85 |
| Arun | Saved | Front | 0.861 | 44.2 | 43.8 | 93.2 | 3.39 | — | +0.22 | +0.47 |
| Arun | Saved | Left | 0.860 | 6.3 | 6.0 | 93.4 | 16.20 | — | +1.18 | +1.54 |
| Arun | Saved | Back | 0.923 | 38.1 | 15.5 | 88.2 | 5.67 | — | +0.43 | +0.84 |
| Arun | Saved | Right | 1.375 | 20.0 | 23.9 | 93.5 | 11.04 | — | -1.56 | -4.35 |
| Arun | Replacement | Front | 0.844 | 52.1 | 49.3 | 94.5 | 2.99 | — | +0.23 | +0.94 |
| Arun | Replacement | Left | 1.646 | 10.6 | 24.4 | 95.1 | 9.02 | 87.34 | -0.62 | -1.68 |
| Arun | Replacement | Back | 1.025 | 50.5 | 52.7 | 88.5 | 2.61 | — | -0.05 | -0.06 |
| Arun | Replacement | Right | 1.250 | 27.6 | 29.7 | 95.2 | 5.79 | 85.28 | +0.19 | -1.53 |

The zero factor for Arun’s saved left view is the minimum found at the search boundary. A constant-depth sheet discards all relief. This failed estimate is kept in the table. The original calibration also predicts fewer than one in four unused perpendicular strips on this view.

## A failure of the first search

The [first version](revisions/scale/epipolar.py) stopped at twice a slope bound for exactly projecting every source pixel inside the overall extents. A single far code can make that interval tiny even when it never contributes to a maximum. Four estimates on Arun’s replacement front and right reached that upper limit. The [earlier outputs](checks/scale-limits.txt) and [input-specific fits](revisions/scale/arun-direct.json) preserve this result. The revised method reran all cases and all three controls on unchanged inputs.

The [revised bound](../../pipeline/depth/epipolar.py) uses the largest code d in each strip. At slope k the ideal intercept plus k × d lies between two constants. Obtain the lower limit from the best projection at zero slope and the upper from the best projection among pixels at code d. The triangle inequality then bounds the possible absolute loss from below by k times the weighted absolute deviation of d from its median minus a constant derived from those endpoints. Stop when that lower bound reaches the loss already achieved at zero slope. If the codes at the maxima all agree, check through the final change of active line. The one-far-code [regression](../../tests/test_depth_epipolar.py) recovers the exact slope.

## Source records

* Orla saved · [Fits and profiles](orla/saved-scale.json) · [Native strips](orla/saved-scale.csv)
* Orla replacement · [Fits and profiles](orla/direct-scale.json) · [Native strips](orla/direct-scale.csv)
* Arun saved · [Fits and profiles](arun/saved-scale.json) · [Native strips](arun/saved-scale.csv)
* Arun replacement · [Fits and profiles](arun/direct-scale.json) · [Native strips](arun/direct-scale.csv)

[Focused tests](checks/epipolar-tests.txt) · [Known shapes](checks/scale-control.txt) · [Portrait checks](checks/scale.txt) · [Reproduction](reproduction.md)
