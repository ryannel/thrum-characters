# A false contour on Lev

The crease behind the ear was present in the exported triangles. Compare the [previous profile](http://127.0.0.1:5204/trial/lev~clean/?view=left&normals=&surface=mesh&focusX=0.785881&focusY=0.523245&previous=) with the [revised profile](http://127.0.0.1:5204/work/lev~clean/?view=left&normals=&surface=mesh&focusX=0.785881&focusY=0.523245). **Before update** brings the crescent back at the same camera and zoom. At [left rear](http://127.0.0.1:5204/work/lev~clean/?view=left135&normals=&surface=mesh&focusX=0.527&focusY=0.519), switch between steps 8, 9, 10 and the refinement. The comparison below identifies the exports by key even if the viewer later changes.

The [detector](../point_evidence.py) selected the strongest change in direction on a relatively uniform reference surface. For export `709b74f788d75d9b` the [point](lev-joint129-left-point.json) at (1973, 1361) in the left view had 75° of error, including about 10 model mm of excess depth. The same point showed 71° of error from left rear. These coordinates locate the failure for testing. They are never used by the solver.

## Reproduction

[Trace the same patch](../track_patch.py) through all exports at the original pixel centres. The square extends 0.3 pupil spans each way from the first detected point, reprojected without updating it. The [table](lev-stages.csv) includes missed pixels and the fixed input hashes. The 30° count indicates the amplitude of the failure. It does not change any acceptance limit.

| Left rear, 93,025 reference pixels | Normal error p95 | Above 30° | Missed | Median signed depth, model mm |
|---|---:|---:|---:|---:|
| Eight inputs including left rear | 7.82° | 0 | 0 | +1.46 |
| Add right rear | 36.11° | 6,627 | 0 | +5.83 |
| Add underside | 29.09° | 4,323 | 0 | +5.35 |
| Original refinement | 46.16° | 15,608 | 0 | +6.97 |
| Associate contours by range, `7cc32b5c68943488` | 9.52° | 0 | 0 | +3.05 |
| Add level-view attachment fit, `a361f63fe74aa78c` | 9.49° | 0 | 0 | +3.04 |
| Restrict association to paired edges, `00ea13ea8d765d8d` | 10.69° | 0 | 0 | +3.57 |

Each prefix is solved from the common support with a fixed set of cameras. The previous prefix is not an immutable surface. The [operation trace](lev-operations.csv) shows how the crease grows inside the ten-input solve, before export. The first silhouette pass already displaces this area.

The left profile is a separate test. The level-view attachment trial reduced the p95 angle from 68.70° to 12.89° and removed all 20,476 errors above 30° in the profile square. Missed normal samples **increased from 1,099 to 1,653**. The signed depth is still +7.31 model mm. The rear view and the inference at the neck also remain unresolved.

## Cause

At the left edge of the right rear capture, the outermost strip is much farther away than the next surface. The depth filter correctly withheld a large step from continuous fitting. The silhouette path still pulled the nearby surface out to the strip. The registration check in [transfer_layers.py](../transfer_layers.py) evaluates the recorded positions against the four independent supports. In [one strip](lev-transfer149.csv) of 10,542 source pixels, none of the measured positions project inside the front and back outlines. Although each camera ray admits some other depth inside all four convex bounds, 10,454 cannot stay behind the inferred midpoint of that depth step. The median minimum shift is 54.3 model mm. This test assumes the recorded cameras. Its convex bounds are deliberately permissive.

The [shared contour matcher](../../../pipeline/depth/shell/contour_layers.py) retains raw range separately from its use for fitting distance. It matches image position, tangent and relative order at a discontinuity. A second surface behind that edge cannot pull the closer surface toward its outline as strongly. When range is completely missing it uses the usual two-dimensional outline. Every source pixel stays in the evaluation. The [synthetic regression](../../../tests/test_surface_contour_layers.py) reverses the edge, changes the scale, replaces the filtered depth, tests a true extension and checks a correct object.

```sh
D=proof/80-surface
THRUM_OFFLINE=1 .venv/bin/python "$D/point_evidence.py" lev --view left --tag joint129-10 --out "$D/holdout/lev-joint129-left-point.json"
THRUM_OFFLINE=1 .venv/bin/python "$D/track_patch.py" "$D/holdout/lev-joint129-left-point.json" joint129-10 support133-0{1..9} support133-10 joint133-10 layer147 combine150 pair151 --views left135 left rear --out "$D/holdout/lev-stages.csv"
THRUM_OFFLINE=1 .venv/bin/python -m unittest tests/test_surface_contour_layers.py tests/test_surface_pair.py tests/test_surface_ray_support.py
```

This replay uses saved private builds. The point, pose and source hashes are required for comparison. These are development results on observations that have already been inspected.

## Results from the finished exports

The [eight to nine replay](lev-switch160.csv) isolates the change. Adding the opposite rear view previously took the left rear patch from 0 to 6,627 pixels above 30°. With depth order in the outline fit both stages have zero such pixels. All 93,025 samples remain covered. This is a geometric measurement using the triangles of the exported GLB, with exactly the original cameras.

The [complete comparison](lev-check160.csv) includes the old and new ten-view supports and refinements. Normal angles describe intersected rays. Missing pixels are counted separately in these fixed windows. Positive depth points toward the camera. The unrounded [ten-camera results](../checks/runs/holdout/joint160-10/lev.csv) also count silhouettes, inferred geometry and local detail.

| Camera | Export | Normal median / p95 | Above 30° | Missed / source | Signed median depth |
|---|---|---:|---:|---:|---:|
| Left rear | Previous | 13.01° / 46.16° | 15,608 | 0 / 93,025 | +6.97 mm |
| Left rear | Revised | 4.67° / 9.50° | 0 | 0 / 93,025 | +3.04 mm |
| Left | Previous | 10.85° / 68.70° | 20,476 | 1,099 / 83,803 | +11.00 mm |
| Left | Revised | 6.84° / 12.92° | 0 | 1,642 / 83,803 | +7.31 mm |
| Back | Previous | 20.89° / 59.55° | 22,082 | 763 / 93,903 | +5.15 mm |
| Back | Revised | 18.20° / 38.85° | 6,886 | 1,099 / 93,903 | −1.42 mm |

Previous export `709b74f788d75d9b` and revised export `dfe4ca0ff2b78a38` used the same sheet. I checked the fixed close-up from both sides in the private viewer, then the ten full frames in clay, depth and mesh normals. The isolated crescent has gone. A broader offset remains in profile and the revised geometry loses 543 more pixels in that window. The rear window includes a displaced outer edge and still fails. On the full frame the right rear 95th percentile outline distance deteriorates. The recovered ten-view support `24f5c8e8afa5276e` scores better locally than its refinement on several measures. This makes the distinction between the last numbered step and **Refined** important.

A [separate camera study](outline-protocol.md) tried to satisfy more of the conflicting reference outlines without changing the model. The recovered outline area came with a loss of agreement among the interiors. Those camera changes were rejected.


## Full replay

The [complete history](lev-stages167.csv) covers the same windows at each numbered step. The left rear p95 normal error went from 7.96° at step eight to 7.47° at step nine and 7.42° at step ten. Refinement raised it to 9.50°. The 30° count stayed at zero throughout those four exports. In profile, the median signed depth was +1.05 mm at step six, +3.78 mm at step seven and +7.06 mm at step nine. The broader depth offset starts before the narrow ridge did.

The revised sequence also recovers a fourth-step failure when the closure plane encountered two loops. The [crop](../../../pipeline/depth/shell/clip.py) follows the component attached to the original opening, leaving a separate overhang in place. The ten-view mesh and refinement from the second run have [identical GLB bytes](../checks/runs/holdout/lev-full-replay.txt) to the independently built first pair. The [ten-camera comparison](../checks/runs/holdout/revision167/lev.csv) uses the same fixed input for each pair.

```sh
export THRUM_OFFLINE=1
D=proof/80-surface
.venv/bin/python "$D/heads.py" lev --seed 137 --parent support167 --tag joint167 --history --out "$D/checks/runs/contour167/lev"
.venv/bin/python "$D/track_patch.py" "$D/holdout/lev-joint129-left-point.json" joint129-10 support167-0{1..9} support167-10 joint167-10 --views left135 left rear --out "$D/holdout/lev-stages167.csv"
```

