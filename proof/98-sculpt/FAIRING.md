# Clean broad form before skin detail

24 December 2026. A grazing light in Cycles showed a circle near a coverage boundary on [the planted body](FEET.md). The sharpest spot on the cage was already present in an early template. A mark in a photograph is evidence of missing information. No attempt to infer private detail inside the marks. Keep a plain, non-textured clay surface there.

## Fixed support and free curvature

The original treatment of colour in [study 83](../83-body/h3_colour.py) removes steep mark boundaries from observations. A residual in the actual 3D curvature motivates a second treatment on the welded skin. [Surface Hessians](https://doi.org/10.1145/3680528.3687666) illustrate the use of sparse ridges in other interpolation problems. Here the aim is to suppress a false ridge. Use a quadratic energy with physical area, the two triangle splits of every quad, a Laplace operator, a smooth direction of motion and a fixed geodesic falloff.

- Project only the mask, weighted by visibility. In a profile, a hand in front of the hip incorrectly inherited support on a finger. The signed area gate rejected that first pass. Require the rig region as well. Protect other nearby sheets of tissue using the [opposing-surface guard](INFILL.md).
- A displacement of less than 2 mm on the raw normals collapsed a tightly sampled convex patch. Smooth the directions at 80% of the fairing radius. Transporting a group along the local support normal preserves its width. Solve twice with the second gain reduced by 40%. The radius and the distance at which edits reach zero are independent.
- For each local edit, fit the coarser cage through the subdivision operator. Use a small ridge and a neighbour penalty. Store the exact remaining difference at each finer level. Carry the change through the existing levels on the same quad addresses. Check the boundaries, both possible diagonals, intersections on the control and limit skins, and parent file digests. The original source and independent patch remain available. No vertex was displaced outside the level-two support mask. The lower-level approximation may extend just beyond it.
- Carry existing control deltas and internals along. Recompute the strain correctives. Open the saved file and re-render with the same lens and lighting. Keep the one disc-like seam visible in the before file for comparison. No changes to the archive.

## Choice

At level two, measure the absolute difference in the sum of principal curvatures along each edge. The band below includes both endpoints 1–11 mm outside projected coverage with clearance over .8. The 90th percentile is in inverse metres. This tests abrupt changes on this mesh and should not be compared across tessellations. Also report the mean across six fitted silhouettes and per-view median normal differences. The photos and their estimated normals offer correlated evidence.

| Radius, with a 46 mm transition | P90 edge jump | Peak limit change | Overlap | Angle |
| --- | ---:| ---:| ---:| ---:|
| Incoming | 15.78 | 0 mm | .96226 | 5.303° |
| 8.5 mm | 6.30 | 2.90 mm | .96224 | 5.304° |
| **10.5 mm** | **5.77** | **3.49 mm** | **.96223** | **5.306°** |
| 13.5 mm | 5.74 | 4.28 mm | .96222 | 5.318° |

The last step adds displacement for little improvement. With a narrower transition the 17 mm trial lost too much of the lower boundary. Inspect `clean5/relight.jpg`, `clean6/relight.jpg` and the matching `fixed4/test-shoulders.png` and `shell4/test-shoulders.png` under `.cache/sculpt98/E`. The recast surface is continuous in the side light. There is still a soft edge near the underarm and a conspicuous lack of local definition in the limbs. See `shell4/clayroom.jpg`, `shell4/poses.jpg` and `shell4/portrait.jpg`.

All five hierarchy levels passed the insertion checks. Minimum signed area ratio .539 across these checks. Full skin on the coarser levels and local patch checks above the insertion level in `patch_stack.py`. After reopening `shell4/Orla-E.blend`, no contact pairs in either 145-frame sweep at levels one and two. Principal stretch is still extreme on the outer eyelid at frames 17 and 71. At level two, frame 71 includes isolated values .030 and 4.956. At 43, the .328 minimum and 2.384 maximum are on a hand and the underarm. These were already present before this treatment. The absence of intersections alone is insufficient.

## Replay

After [the plated assembly](FEET.md), use the offline shell environment in [the main study](README.md). Local times were 6.81 and 7.12 s for the two sets of four, 4.50 s to propagate the chosen patch, 19.81 + 1.36 + 3.75 s to build, 14.41 s to check the file, 37.32 and 109.13 s for the frame sweeps. Individual local Cycles comparisons ran in 6–9 s. The first low camera positions saw the underside of the floor. All three inspection angles in the replay now look down onto it. No external inference, rentals or charges. Eleven synthetic tests passed across the two latest steps.

```sh
$p $s/fair.py --label clean5
$p $s/fair.py --label clean6 --skirt 46 --radius 8.5 10.5 13.5 --retain 1 --cap 7
$p $s/patch_stack.py --label fairshape --patch clean6 --key r10.5
$p $s/master.py --source fairshape --label shell4Raw --levels 4 --sigma 30 --correctives 95 --strain 38
$p $s/order.py --source shell4Raw --label shell4RawCage
$p $s/fold_layer.py --source fairshape --label shell4 --master shell4RawCage --observed peaks --resolution .9 --gain .82 --response 1.24
$p $s/inspect_master.py --label shell4
for label in fixed4 shell4
do
  $p $s/atelier.py --label "$label" --tag test-shoulders --part shoulders --yaw -19 --pitch -12 --light 71 --level 4 --size 640 --samples 18
  $p $s/atelier.py --label "$label" --tag test-midriff --part midriff --yaw 17 --pitch 0 --light -72 --level 4 --size 640 --samples 18
done
$p $s/sweep.py --label shell4 --level 1
$p $s/sweep.py --label shell4 --level 2
$p $s/salon.py --label shell4 --height 988
$p -m unittest tests/test_sculpt_fair.py tests/test_sculpt_infill.py
```
