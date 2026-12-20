# Measuring an occlusion between pixel centres

[Study](README.md) · [Initial plan](crossings-protocol.md) · [Original update](leverage.md) · [Full views](crossings.csv) · [All regions](crossings-regions.csv)

In a clean scene, adding the original lateral visibility term makes 395 main-camera pixels fail the measured precision. Using the actual projected edge and its fractional motion restores every pixel. The same change has mixed results on the real inputs.

The [new calculation](../../pipeline/depth/scanline.py) starts at the nearer sample. It walks projected triangles in order to the adjacent detector centre. A continuous path ending on the observed face needs only the ordinary depth term. At a fold or open boundary, solve for screen motion of the two vertices of the last forward edge. For a boundary 0.4 pixels between samples, extending it to the next centre takes 0.6 pixels, while retracting to the previous one takes 0.4. The original method applies a whole step to the triangle at the nearer sample. Ambiguous paths and vertex ties get no extra equation in the new method. In all cases the original source depths and all acceptance denominators remain intact.

## A clean failure with two folds in one pixel

Use the [2,756-control MakeHuman head](controls.md) with the original free-cage basis and the same bounded range solver. The calibrated range-only test already passes. Now add the internal visibility equations used by the photographic fit. Start each trial from the same unaltered control mesh. The fifth camera remains withheld. The numbers below count failures after GLB export.

| Lateral equation | Front | Left | Back | Right | Held |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Range only](control/bounded.json) | 0 | 0 | 0 | 0 | 0 |
| [Interior point, whole pixel](control/crossings-old-control.json) | 54 | 0 | 0 | 341 | 0 |
| [Also suppress continuous slopes](control/crossings.json) | 54 | 0 | 0 | 341 | 0 |
| [Interior point, fraction](control/crossings-interior-control.json) | 0 | 0 | 0 | 0 | 0 |
| [Projected edge, whole pixel](control/crossings-integer-control.json) | 0 | 0 | 0 | 0 | 0 |
| [Projected edge, fraction](control/scanline.json) | 0 | 0 | 0 | 0 | 0 |


All six fixed-point checks return exactly zero movement. Every variant that changes the equation for a genuine edge passes 527,697 main and 132,366 withheld samples. Changing either the distance or the vertices is sufficient on this input. The first silhouette alone cannot be credited for the recovery. The [shared calculation](../../pipeline/depth/scanline.py) and the [separate projected-edge calculation](subpixel_steps.py) give identical GLB bytes. Tests use the same [measured precision](control/free-precision.json).

![The first-hit triangle changes between two nearby folds](control/scan-witness.jpg)

The largest error in the slope-filtered, whole-pixel trial occurs at front pixel (132, 280). The two scans see a first fold 0.004064 and 0.016887 pixel away. In the fitted image the next fold is also short of the target. A thin exposed triangle lies between them. The known image sees that triangle at +6.40473 mm. The trial sees the deeper sheet at −6.30389 mm. The corrected export sees the original triangle at +6.40448 mm. The plotted interval is measured independently by intersecting the segment with every projected triangle and resolving all depth-order changes. In the correct surface the first fold still lies just to the right of the centre. It is the exposed interval between folds that covers the pixel.

The [small case](control/scan-witness.json) stores at most 74 faces per mesh, the camera, three-by-three first hits and all visible intervals. The [regression](../../tests/test_depth_crossings.py) rerenders the pixels from those triangles alone and checks the edge derivative, two size scales, real occluders and a steep slope.

[Original failure](checks/crossing-integer.txt) · [Separate factors](checks/subpixel-ablation.txt) · [Prototype](checks/subpixel-control.txt) · [Shared replay](checks/subpixel-transfer.txt) · [Nine pixels](checks/subpixel-witness.txt) · [Tests](checks/crossing-tests.txt)

## How many photo constraints were on continuous slopes?

On Orla’s saved sheet, 3,435 of 10,293 positive-weight internal rows during the original nine updates follow a continuous sheet. 6,857 encounter a fold and one reaches a different visible sheet. The [trace](orla/saved-crossings.json) uses the source grid for each update, including the packed contour grid during fine fitting. Removing the continuous rows from both sides of each original linear system changes the predicted temple height by at most 0.00136 mm in any step. The [independent segment envelopes](orla/segments.json) check the most influential rejected row for each of the three probes on six updates. All 18 walks have connected first hits, including repeated examples. For example, one proposed eight-pixel switch in the sheet front goes from (151, 265) to (150, 265) along three touching triangles. Its 4.43 mm depth change across one detector interval contains no discontinuity.

The complete fit removing continuous rows changes the height from 2.3894 to 2.3883 mm. The fractional-edge trial leaves 2.3877 mm. The [force breakdown](leverage.md) shows that the external silhouette and direct range terms dominate there. The original scan traces and the second calculation now reproduce the same GLB and the same contribution for each view.

[Intercepted blocks](checks/crossings-orla.txt) · [Independent envelopes](checks/segments.txt) · [Probe data](orla/saved-leverage.json)

## Transfer to the four real inputs

The slope filter suppresses only continuous paths. The fractional update uses the projected edge and its minimum detector movement. Each trial starts at the same registration as the checked ten-view baseline. The rest of the original recipe is held constant. Coverage counts cover all 42 input cameras. The close portrait on replacement sheets remains held out. Changes are percentage points relative to the original checked ten-view fit on the same input.

### Slope filter

Depth improves in 5 of 16 main views, local relief in 6 and fine relief in 2. The exports gain 2,171 measured hits and lose 2,529.

| Set | View | Depth | Local | Fine | Lost | Gained |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Orla saved | Front | -0.044 | -0.024 | -0.015 | 34 | 11 |
| Orla saved | Left | +0.012 | +0.008 | -0.002 | 5 | 0 |
| Orla saved | Rear | -0.002 | -0.008 | -0.015 | 1 | 16 |
| Orla saved | Right | +0.010 | -0.001 | +0.000 | 0 | 13 |
| Orla replacement | Front | -0.038 | -0.025 | -0.014 | 19 | 90 |
| Orla replacement | Left | -0.003 | -0.002 | -0.007 | 47 | 3 |
| Orla replacement | Rear | -0.015 | -0.009 | -0.014 | 208 | 31 |
| Orla replacement | Right | -0.002 | +0.029 | -0.002 | 189 | 4 |
| Arun saved | Front | -0.435 | +0.104 | -0.104 | 16 | 219 |
| Arun saved | Left | +0.574 | +0.008 | -0.001 | 0 | 0 |
| Arun saved | Rear | -0.001 | +0.008 | -0.003 | 12 | 235 |
| Arun saved | Right | +0.241 | +0.014 | +0.004 | 0 | 0 |
| Arun replacement | Front | -0.036 | -0.041 | -0.032 | 77 | 163 |
| Arun replacement | Left | -0.025 | -0.044 | -0.005 | 0 | 0 |
| Arun replacement | Rear | +0.017 | -0.003 | -0.040 | 47 | 74 |
| Arun replacement | Right | -0.022 | -0.015 | -0.000 | 0 | 0 |

Largest regional regressions across the three bands and four main cameras, with denominators including missing source samples.

| Input | View | Region | Band | Pixels | Change, pp |
| --- | --- | --- | --- | ---: | ---: |
| Arun saved | Front | cheeks | local | 232,123 | -0.358 |
| Arun replacement | Left | underside | depth | 278,133 | -0.347 |
| Orla saved | Front | earB | local | 64,645 | -0.220 |
| Arun replacement | Left | jaw | depth | 436,409 | -0.213 |


### Fractional edge

Depth improves in 8 of 16 main views, local relief in 10 and fine relief in 5. The exports gain 3,338 measured hits and lose 3,107.

| Set | View | Depth | Local | Fine | Lost | Gained |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Orla saved | Front | -0.058 | +0.031 | +0.008 | 48 | 28 |
| Orla saved | Left | +0.015 | +0.000 | -0.007 | 12 | 4 |
| Orla saved | Rear | -0.003 | -0.009 | -0.024 | 7 | 23 |
| Orla saved | Right | +0.011 | +0.007 | +0.001 | 0 | 16 |
| Orla replacement | Front | +0.008 | +0.031 | -0.023 | 23 | 56 |
| Orla replacement | Left | +0.045 | +0.013 | -0.008 | 51 | 9 |
| Orla replacement | Rear | +0.001 | -0.002 | -0.014 | 157 | 171 |
| Orla replacement | Right | +0.002 | +0.026 | +0.002 | 106 | 24 |
| Arun saved | Front | -0.402 | +0.104 | -0.103 | 16 | 219 |
| Arun saved | Left | +0.561 | +0.007 | -0.001 | 0 | 1 |
| Arun saved | Rear | -0.001 | +0.008 | -0.003 | 12 | 235 |
| Arun saved | Right | +0.228 | +0.008 | +0.004 | 0 | 0 |
| Arun replacement | Front | -0.035 | -0.061 | -0.037 | 110 | 148 |
| Arun replacement | Left | -0.032 | -0.050 | -0.004 | 1 | 1 |
| Arun replacement | Rear | -0.002 | -0.000 | -0.035 | 62 | 80 |
| Arun replacement | Right | -0.027 | -0.008 | +0.002 | 1 | 0 |

Largest regional regressions across the three bands and four main cameras, with denominators including missing source samples.

| Input | View | Region | Band | Pixels | Change, pp |
| --- | --- | --- | --- | ---: | ---: |
| Arun replacement | Left | underside | depth | 278,133 | -0.527 |
| Arun replacement | Left | jaw | depth | 436,409 | -0.337 |
| Arun saved | Front | cheeks | local | 232,123 | -0.332 |
| Orla saved | Front | earB | depth | 64,645 | -0.308 |


### Change on the unused close portrait


| Trial | Input | Depth | Local | Fine |
| --- | --- | ---: | ---: | ---: |
| Slope filter | Orla replacement | -0.0409 | -0.0517 | -0.0083 |
| Slope filter | Arun replacement | -0.0141 | 0.0007 | -0.0167 |
| Fractional edge | Orla replacement | -0.0338 | -0.0431 | -0.0126 |
| Fractional edge | Arun replacement | -0.0027 | -0.0001 | -0.0144 |


### Geometry and measurements

Neither change alters a bridge width at the original 0.2 mm sampling interval or a forward profile offset at the original 19 mm row on any of the four sets. The whole-camera and regional numbers differ. The projected-edge calculation is available in the shared core for calibrated inputs. The ordinary photographic fit retains its original settings.

| Trial | Set | Geometry | Measurement |
| --- | --- | --- | --- |
| Slope filter | Orla saved | [Fit and motion](orla/crossings/saved.json) | [Views and patches](orla/crossings/saved-scores.json) |
| Slope filter | Orla replacement | [Fit and motion](orla/crossings/direct.json) | [Views and patches](orla/crossings/direct-scores.json) |
| Slope filter | Arun saved | [Fit and motion](arun/crossings/saved.json) | [Views and patches](arun/crossings/saved-scores.json) |
| Slope filter | Arun replacement | [Fit and motion](arun/crossings/direct.json) | [Views and patches](arun/crossings/direct-scores.json) |
| Fractional edge | Orla saved | [Fit and motion](orla/fractional/saved.json) | [Views and patches](orla/fractional/saved-scores.json) |
| Fractional edge | Orla replacement | [Fit and motion](orla/fractional/direct.json) | [Views and patches](orla/fractional/direct-scores.json) |
| Fractional edge | Arun saved | [Fit and motion](arun/fractional/saved.json) | [Views and patches](arun/fractional/saved-scores.json) |
| Fractional edge | Arun replacement | [Fit and motion](arun/fractional/direct.json) | [Views and patches](arun/fractional/direct-scores.json) |


[Slope filter on Orla](checks/crossing-fit-orla.txt) · [Transfer](checks/crossing-transfer.txt) · [Fractional fit on Orla](checks/fractional-orla.txt) · [Transfer](checks/fractional-transfer.txt) · [Validation](checks/glb-scanline.txt) · [Native checks](checks/rendered-edges.txt)
