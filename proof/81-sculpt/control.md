# Independent control protocol

Defined before rendering the control. Use an original procedural thread reel with a small axial bore. Only the ten first-hit images may enter the reconstruction. Supply exact cameras, scale and fields. Reserve an intermediate azimuth at a different elevation and an axial view for evaluation. Two possible targets, one with an open bore and one with an interior stop, should give identical ten fields. Compare every fit pixel and all six field channels including the mask before making that claim. Render the axial view to show whether the stop breaks the tie. The input generator may know both surfaces. The fitter must see only the ten observations.

Expected outcomes to challenge

- The shared solver should recover a recognisable exterior with at least 90% silhouette overlap on the unseen oblique. Report depth and triangle-normal agreement including misses, and compare the four-step depth-only and combined fits at 3% of design height and 25°. These are rough study diagnostics.
- The bore is narrow enough that the axial opening may close in a silhouette intersection. Test the identical exports against both hidden alternatives. Supplying an explicit bore is an assumption. If the fit rays differ between alternatives the ambiguity experiment fails.
- Run at two grid spacings. If refinement alone resolves a hole with identical ten-view inputs, the second alternative still tests whether it is justified.

No generated provider observations or private assets required. The control checks geometry and engineering limits. Transfer to a new generated subject remains an open empirical question.

## Results · 20 December 2026

[New oblique](http://127.0.0.1:5204/sculpt/?a=311d2501eab45f1bcf9d24c802e79e2371d7c7edc9050c315ce25f83412f18c5&b=fc86040290287691f70b7e179a2759e149274d1e8a7dbc5e59a62bd5332d7cad&v=10) · [Two possible interiors](http://127.0.0.1:5204/sculpt/?a=82f5af91352ca271002fe267cfee043f63aeb7b2d457d76bf92ec2b982c1bfbf&b=d6242f93d25fc1343b851da206bb77ef1984359457904cf200a10dd5d824bad5&mode=depth&source=depth&v=11&z=2) · [Marked error](http://127.0.0.1:5204/sculpt/?a=fc86040290287691f70b7e179a2759e149274d1e8a7dbc5e59a62bd5332d7cad&b=82f5af91352ca271002fe267cfee043f63aeb7b2d457d76bf92ec2b982c1bfbf&cause=No+axial+fit+view&mode=depth&mx=0.5&my=0.5&note=The+fit+seals+the+bore&source=depth&v=11&z=2.2) · [Per-view data](control.json)

The reel is a one-metre test object with a 190 mm diameter bore. The generator makes two versions of the same mesh. One has an opening right through. A stop centred halfway up the second version spans 70 mm. The first implementation used different inner wall triangulations. That introduced tiny differences in computed depth. Both targets now have the same rings, including splits at the stop heights, so any disagreement comes from rays seeing the stop. In the ten fitting images **every mask, RGB, depth and normal sample is identical**. So is the extra oblique. Looking down the axis changes 540 mask pixels. See `twinDifferences` and the [regression test](../../tests/test_sculpt_control.py).

The [script](controls.py) scores both possible targets against each reloaded GLB. The first three columns are on the unseen 22° yaw, 17° elevation view. The last column counts the 540 rays through the opening from above. Only the stated depth and angle tolerances apply. The through test counts actual misses, with no tolerance.

| Fit | Outline IoU | Depth within 30 mm | Normals within 25° | Clear bore rays |
| --- | ---: | ---: | ---: | ---: |
| 17 mm grid, strict | 95.79% | 95.63% | 91.24% | 0 |
| 17 mm, depth | 99.66% | 99.34% | 94.87% | 0 |
| 17 mm, depth and normals | 97.13% | 98.62% | 95.24% | 0 |
| 8.5 mm grid, strict | 95.31% | 94.79% | 93.32% | 0 |
| 8.5 mm, depth | 99.57% | 99.24% | 95.54% | 0 |
| 8.5 mm, depth and normals | 96.86% | 98.08% | 94.93% | 0 |

All six exceed the 90% oblique goal. The smaller spacing also halves the permitted update distance per iteration, so this is a check of the complete recipe at two resolutions. Even the best exterior match invents a lid near the rim. It matches **zero** of the 540 stop depths within 30 mm. For an open target, the missing hole lies outside the foreground depth domain. The ten-view combined fit can score 100% axial depth agreement there while blocking every through ray. This is why the study also counts outside pixels and probes openings directly.

## Give the solver the missing observation

[Ten versus eleven views](http://127.0.0.1:5204/sculpt/?a=fc86040290287691f70b7e179a2759e149274d1e8a7dbc5e59a62bd5332d7cad&b=d70523c6d18a41f71c864acec7c5248b1e6f6311d6e97e637a80fa47d889905e&mode=depth&source=depth&v=11&z=2) · [Before and after map updates](http://127.0.0.1:5204/sculpt/?a=9f6c5fd67bb4f29edaa6509c7d6c00cb8dc39b87d1ecf745b35dc1c4429449ee&b=d70523c6d18a41f71c864acec7c5248b1e6f6311d6e97e637a80fa47d889905e&mode=mask&source=mask&v=11&z=3)

This follow-up was added after the two-resolution test. Supply the actual axial observation of the open version. Keep the 17 mm grid, original settings and unseen oblique. No one specifies a bore to the solver. The strict hull now preserves 524/540 clear rays. Depth fitting leaves 435 and the combined fit 447. That last surface still reaches 97.34% on the unseen oblique. The missing observation resolved the topology. Discretisation and subsequent surface updates lost some confirmed empty space. The fitter currently moves vertices on visible surfaces without enforcing all silhouette exclusions again.

A better solver could preserve those exclusions where calibration warrants it. No algorithm using only the ten identical first-hit fields can determine which interior is correct for both cases. This construction establishes a real information limit even with exact cameras. It neither isolates every cause of the dragon failure nor estimates performance on a population of objects.
