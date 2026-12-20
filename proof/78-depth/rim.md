# What an outline costs the adjoining surface

[Study](README.md) · [Protocol](rim-protocol.md) · [Original pressure](leverage.md) · [All rays](rim.csv) · [Regions](rim-regions.csv) · [Individual strip tests](rim-lines.csv)

At the marked row above Orla’s ear, the original fit projects 2.389 mm above a chord where the source puts it 0.141 mm below. A directional stiffness near the frontal outline reduces the projection to 0.344 mm. The peak recedes only 0.19 mm, from 69.71 to 69.52 mm against a measured 63.16 mm. The surrounding surface comes forward, increasing the error on some neighbouring rays. Absolute agreement on the right drops 5.64 percentage points. The smoothed model stays experimental.

![The same section in four projections before and after the rim constraint](orla/membrane/saved-relief.jpg)

## What changes during the solve

Use the [original registration and recipe](frozen.json). At the start of each of the two shape resolutions, compute a [surface gradient](rim_strain.py) of the displacement field. For each measured primary rim, take its world-space unit image normal g and the viewing ray r. Penalise the square of the change in g-directed displacement along the projection of r onto the triangle. A uniform translation and motion along the contour cost zero. A narrow outward ridge costs more than a gradual movement of the same size.

Integrate using the surface area of each triangle, multiplied by (g · n)² for triangle normal n. Weight the measurement by a Gaussian of projected distance to the source outline with sigma equal to the frozen absolute tolerance. At the 62.5 mm span the length multiplying the gradient is 6 × 2.89625 / 0.79995 = 21.723 mm. The two frontal observations share a vote. The [fit](rim_fit.py) leaves all depth, normal, mask and contour forces intact. It uses no anatomical labels or strip measurements.

## Independent checks on gently curved strips

The [test](flat_lines.py) examines every horizontal and vertical centre on the original sensor grid. Round a 3 mm step to the nearest pixel and take five equidistant samples. Require valid source depth and a calibrated normal with z at least 0.5 at every pixel between the endpoints. Both central height by depth and height by Simpson integration of the normals must be within the original local tolerance of flat. Thus selection uses only the source. It is the same on every GLB. A miss anywhere on the line fails the whole sample.

The four inputs yield 83,746,354 qualifying centres counting both orientations. These overlapping strips are correlated. The CSV preserves the counts after each condition, the mask hash, the covered and full P95, the largest signed patches, and the worst location per direction. The JSON records include its five heights. Some large values measure a jump to another visible surface, especially at the open neck. The original all-pixel tests still include regions outside these strips.

Across 16 main cameras the horizontal test improves in 15, the vertical in 13. Whole-image depth improves in 1, local relief in 9, fine relief in 15. Across 42 cameras the exports gain 263,951 hits and lose 135,753. Changes are percentage points. The last two columns count rays.

| Set | View | Depth | Local | Fine | Horizontal | Vertical | Lost | Gained |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Orla saved | Front | -2.43 | -1.57 | +0.15 | +2.87 | -0.18 | 10381 | 2243 |
| Orla saved | Left | -4.54 | +1.51 | +0.05 | +4.29 | +0.33 | 4442 | 1551 |
| Orla saved | Rear | -3.60 | +1.74 | +0.22 | +6.75 | +0.73 | 5974 | 2108 |
| Orla saved | Right | -5.64 | -0.25 | -0.37 | +4.83 | +1.07 | 6394 | 509 |
| Orla replacement | Front | -2.92 | -1.35 | +0.35 | -5.31 | +2.95 | 4485 | 2240 |
| Orla replacement | Left | -6.50 | +2.22 | +0.40 | +5.01 | +1.70 | 5495 | 3296 |
| Orla replacement | Rear | -4.75 | +3.15 | +0.81 | +10.58 | +1.32 | 7624 | 2060 |
| Orla replacement | Right | -4.20 | +2.52 | +0.04 | +4.06 | +1.77 | 2173 | 3379 |
| Arun saved | Front | -0.52 | -1.34 | +0.34 | +0.30 | +0.04 | 1483 | 4238 |
| Arun saved | Left | -8.47 | +1.67 | +0.43 | +2.44 | +0.97 | 3059 | 2329 |
| Arun saved | Rear | -5.93 | +2.79 | +1.26 | +3.39 | +0.61 | 437 | 5037 |
| Arun saved | Right | -5.02 | +0.17 | +0.17 | +2.65 | +0.61 | 2300 | 2231 |
| Arun replacement | Front | -0.37 | -1.39 | +0.22 | +1.02 | -0.32 | 8237 | 1689 |
| Arun replacement | Left | -6.15 | +1.73 | +0.01 | +2.85 | -0.05 | 6796 | 1251 |
| Arun replacement | Rear | +0.32 | -0.15 | +0.56 | +1.00 | +0.60 | 1350 | 2687 |
| Arun replacement | Right | -6.49 | -0.07 | +0.07 | +3.00 | +0.09 | 3946 | 886 |

The largest individual drops include missing source measurements in the fixed regional denominators.

| Set | View | Region | Band | Pixels | Change, pp |
| --- | --- | --- | --- | ---: | ---: |
| Arun saved | Left | earB | depth | 273,109 | -24.49 |
| Orla saved | Rear | underside | fine | 1,603 | -17.47 |
| Arun replacement | Left | earB | depth | 301,816 | -17.32 |
| Arun replacement | Rear | crown | depth | 314,898 | -16.92 |
| Orla saved | Rear | jaw | fine | 1,660 | -16.87 |


## Shape at the original 19 mm section

Widths are sampled on the original 0.2 mm grid. Positive profile offsets extend beyond the reference, in model mm.

| Set | Width before | After | Left before | After | Right before | After |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Orla saved | 20.2 | 20.6 | 5.08 | 4.87 | 4.84 | 4.63 |
| Orla replacement | 18.8 | 19.2 | 0.92 | 0.92 | 0.51 | 0.51 |
| Arun saved | 23.2 | 23.8 | 2.93 | 2.70 | 3.71 | 3.36 |
| Arun replacement | 22.4 | 22.8 | 3.79 | 3.23 | 5.35 | 4.79 |

The unused close portrait on the replacement inputs is scored separately. Changes are percentage points.

| Set | Depth | Local | Fine |
| --- | ---: | ---: | ---: |
| Orla replacement | 2.236 | 1.016 | 0.387 |
| Arun replacement | -0.373 | -0.028 | 0.215 |


| Set | Geometry | Measurement | Source-fixed strips |
| --- | --- | --- | --- |
| Orla saved | [Fit and motion](orla/membrane/saved.json) | [Rays](orla/membrane/saved-scores.json) | [Strips](orla/membrane/saved-lines.json) |
| Orla replacement | [Fit and motion](orla/membrane/direct.json) | [Rays](orla/membrane/direct-scores.json) | [Strips](orla/membrane/direct-lines.json) |
| Arun saved | [Fit and motion](arun/membrane/saved.json) | [Rays](arun/membrane/saved-scores.json) | [Strips](arun/membrane/saved-lines.json) |
| Arun replacement | [Fit and motion](arun/membrane/direct.json) | [Rays](arun/membrane/direct-scores.json) | [Strips](arun/membrane/direct-lines.json) |


## Can the same coverage be kept?

These four Orla diagnostics use the starting mesh’s eye inserts. They do not claim new certified exports. The membrane trial changes both the crease and the surrounding surface. Split the displacement from the starting mesh into two scales using the [surface heat equation](rim_scale.py). Use 6 mm (chord radius) or 12 mm (chord length) as the smoothing sigma and retain only the high-frequency part. The last row starts from the [coverage experiment](retention.md) and protects all its existing hits. The other three start from the checked ten-view model.

For a lost ray, the original method returns the three supporting vertices to their old positions and extends that correction smoothly across the surface. The [one-sided proposal](rim_obstacle.py) restricts only their displacement along the projected exterior normal. A screened bending energy spreads this correction in world coordinates. The dual solve stops after at most 160 iterations. The [numerical records](orla/membrane/restore.json) report any unresolved displacement. Then re-render at storage precision and apply the exact locks to all remaining lost rays until no prior hit is missing.

Heights and widths are in model mm. The two counts show newly missing rays before and after the one-sided proposal, before exact locks. All four finish at zero. Depth changes are percentage points from the same original checked ten-view GLB, including for the reserve trial.

| Trial | Start | Filtered | Proposed | Lost first | Lost next | Final | Width | Front | Left | Back | Right | Portrait |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 6 mm, locks only | 2.389 | 0.981 | — | 73,099 | 73,099 | 2.125 | 20.4 | -0.99 | -0.70 | -0.92 | -0.39 | -0.67 |
| 6 mm, one-sided | 2.389 | 0.981 | 1.245 | 73,099 | 1,316 | 1.223 | 20.4 | -1.11 | -1.00 | -1.06 | -0.96 | -0.94 |
| 12 mm, one-sided | 2.389 | 0.425 | 0.773 | 126,034 | 3,533 | 0.736 | 20.4 | -2.18 | -1.96 | -3.18 | -2.39 | -1.66 |
| 6 mm, from reserve | 1.735 | 0.805 | 0.938 | 67,818 | 1,484 | 0.889 | 20.6 | -1.24 | -0.85 | -1.15 | -0.34 | -1.44 |


On the 6 mm trial the one-sided proposal recovers 71,783 of 73,099 lost hits before exact locks. After the locks the height falls from 2.125 to 1.223 mm. At 12 mm the height reaches 0.736 mm with no lost coverage, but all four depth scores fall. A single section inside tolerance is insufficient to adopt the change.

[Original fit](checks/rim-orla.txt) · [Transfer fits](checks/rim-transfer.txt) · [Saved Orla lines](checks/rim-lines-orla.txt) · [Saved Arun lines](checks/rim-lines-arun.txt) · [Replacement lines](checks/rim-lines-direct.txt) · [Restoration](checks/rim-restore.txt) · [Tests](checks/rim-tests.txt) · [GLB validation](checks/glb-membrane.txt)
