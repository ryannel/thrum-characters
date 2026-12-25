# Recovering depth of individual crowns

25 December 2026. **Both identity and direction help on the control.** With real normal estimates on a known head, high errors survive either cue on its own. Combining them gives less than 1 mm error at the 90th percentile on four of five views under one light. Reversing the light raises all five above 1 mm. Accurate cameras and labels were supplied in that test. Neither is known on the original fictional photographs.

Use the [measurement setup, licences and capture notes](INSTRUMENT.md) and [camera variants](../101-alignment/PROFILE_ORIGIN.md). See `.cache/review102/trace1/` for all five plates. The numbers below concern different tests from the direct point map. This experiment reconstructs **optical depth from multiple views**.

## What is actually observable?

At every fourth pixel of a conservative upper-tooth patch, [trace](../../pipeline/inspection/ray_support.py) a ray through the exposure with its actual local-to-sensor transform. Test a ±40 mm interval at .2 mm spacing around the projected dental centre. Stay within a 42 mm radius. Exclude positions projecting into identified exposed oral space. Require a consistent signed crown ID and agreement of the two normals in both direct and flipped passes within 12° in at least two other bearings. Require directions to face both cameras. Compare in world coordinates. Pick the strongest angular consensus within the supported intervals. Save interval span and gaps, which votes counted, rejected pixels and their tentative IDs. The mean of two disjoint intervals can itself be unsupported.

This checks compatibility, not visibility. On the [known mesh](depth_inputs.py) project perspective-correct depth and compare to an independent subpixel ray-triangle test. Use first-surface labels and exact cameras. A source truth check requires the same upper material and agreement within .01 mm. After prediction, test the actual visibility of each supporting view at that source point. Do not select samples based on small prediction error.

* Exact normals, front. 809 of 938 candidate pixels supported, 791 confirmed on the source, 773 with at least two truly visible supporting cameras. Median absolute error .060 mm and p90 .139 mm among the 791.
* Estimated normals, front. 674 supported, 661 confirmed, 624 with two actually visible supporting cameras. Median .372 mm and p90 .877 mm. The existence of a similar surface orientation does not establish a correspondence.
* Add 25 px to the right turn camera's vertical image centre. Its accepted rays drop from 607 to 143 even with perfect normals. That perturbation also **raises** accepted left rays from 354 to 406. A rise in support can accompany a worse calibration.
* Increase positive labels on the left by one while preserving geometry and directions. 134 remain supported, 130 confirmed on their original surface. Median error rises to 3.10 mm, p90 to 6.11 mm. 126 still have two visible supporting views. Visibility alone is insufficient to identify a tooth.

## Remove one input at a time

[Repeat](depth_ablate.py) on the same origin pixels in each row. Count support with any upper enamel, then the same numbered tooth. For these first two take the middle sample of the longest interval at maximum camera support. Count again with normals, once pooling IDs and once separating teeth. All approaches share the same free-space rejection. Report the intersection of valid estimates and independently confirmed source points. Keep coverage and the unpooled errors in `information1/audit.json`. These numbers compare particular estimators. They are not lower bounds on what silhouettes could achieve.

| Original smile lighting | Common samples | Enamel | Tooth ID | Enamel + normals | ID + normals |
| --- | ---: | ---: | ---: | ---: | ---: |
| Front | 661 | 9.47 | 1.42 | 4.64 | .88 |
| Below | 680 | 6.92 | 1.70 | 3.41 | .92 |
| Right turn | 490 | 17.27 | 1.69 | 1.46 | .90 |
| Right profile | 265 | 22.81 | 2.80 | 8.39 | 1.35 |
| Left profile | 228 | 34.14 | 2.16 | 3.43 | .98 |

Errors are 90th percentiles in mm. With perfect normals the final-column values range from .139 to .165. With estimated normals, tighter crops improve the low angle to .70 and worsen right turn to 2.07. Sets of supported pixels can differ across lighting and crop. See the [common-vertex comparison](INSTRUMENT.md) before attributing these changes.

## Camera and numbering sensitivity

In the five original smile views there is no ground truth. The same frontal 648 candidate pixels give 352 supported with the shared solution, 109 after per-view adjustment and 221 with historical cameras. Only 66 are supported by all three. Their median range of recovered depths **relative to each fit's dental centre** is 4.2 mm. Below, 99 of 818 survive all three, median range 4.4 mm. Right turn, right profile and left profile give 11, 38 and 34 such rays with 3.0, 3.4 and 1.5 mm median ranges. Do not treat different global camera gauges as a measured shift of one tooth.

[Challenge the numbers](order_probe.py) by moving the first four visible near-side ranks together by −2, −1, 0, +1 and +2, skipping zero across the midline. Same query pixels, 5 px stride and .25 mm intervals. Ask which offset has the most support at 8°, 12° and 20°. Flag a nonzero winner or tie at any threshold. This screen can flag a trial with too little evidence. Stable rankings with little support still need investigation. At 12° the five counts on the known left view with normal predictions are 33, 85, **131**, 33 and 2. Substitute the historical camera set and obtain 0, 4, 11, **16** and 13. The wrong offset wins all three tests. The rig did not move.

For the photographs inspect the [five fitted cameras](../101-alignment/SHARED.md) and their omission trials. Fitting the five smiles together favours the original sequence on the left with 100 matches versus 59 if shifted one slot toward centre. Withhold the left smile teeth from calibration and those counts become 33 versus 46. Include the same-angle bite instead of the withheld smile and they become 92 versus 52. This **does not resolve** the left labels. The right-only omitted case favours zero. Weak right-turn support with several cameras and an unresolved view-dependence on the left preclude automatic renumbering. Keep the separately [confirmed cross-expression discrepancies](ENAMEL.md) distinct from consistency of the five smiles.

## Offline replay

Use the [study environment](README.md#offline-replay), [sensor archive](INSTRUMENT.md), original fit split and [commonfix1](../101-alignment/SHARED.md). Choose unused output names. The gate returns 2 with 23 flagged trials including the deliberate bad calibrations. Code does not change the mesh, shift a lens in a fit or authorize new captures.

```sh
$p -m unittest tests/test_ray_support.py
$p $s/depth_check.py depth2 --sensor
$p $s/depth_ablate.py information1 --source depth2
$p $s/depth_panel.py trace1 --source depth2 --channels information1
$p $s/order_probe.py numbers1 --gate
```

Seconds here. 43.57 for reconstruction, 49.11 for channel removal, 15.11 for the plates and 35.02 for order tests. No new spend or holdout exposure.
