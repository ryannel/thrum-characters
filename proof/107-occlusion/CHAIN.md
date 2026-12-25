# Fit a pair of articulated dental arches

25 December 2026. **Moving the upper row to the visible enamel alone put teeth through each other.** Carrying the opposing row, maintaining the spacing of neighbours and then seating it across the jaw trajectory removes these intersections on the sampled motions. Neither the camera nor any reference label changed for this comparison. The tissue result is a separate test.

## Shape and identification

[Start here](README.md) for what the provisional labels measure. Each fit starts from an upper row of fourteen disconnected crowns and a gum mesh. All controls change the bind pose once. [The chain](../../pipeline/harness/crown_chain.py) finds local pivots between neighbours, propagates changes in curvature outwards from the midline, and blends the gum by distance to each crown. A common rotation and translation move the entire assembly. Test three alternatives.

* Turn the individual groups, maintaining rigid crowns.
* Add bounded scale with separate front, back and incisor contributions.
* Add posterior lift, anterior inclination and a separate vertical scale. The 14% limit applies to principal scales of each crown. No such bound is implied for the gum between crowns.

The naive third variant gave 24 upper/upper triangle contacts at rest. For each adjacent pair find the unit direction of greatest separation in the prior. Transfer its normal by both inverse transposes, project the extreme vertices on that shared direction, restore the original gap and propagate displacement to later crowns. Split the middle correction equally. Reject an inseparable starting pair. This constraint acts during each fit. Still test all triangles for more distant collisions.

From `contour3` on C7 the fraction of labelled enamel rays meeting the intended upper tooth rose from 79.2% to 80.8% with this change. Upper/upper hits went from 24 to zero. Canine centre depth relative to the central incisor centres was 8.80 mm. Raising the scale cap to 22% increased agreement to 84.1%. A larger inferred tooth is not automatically more truthful, particularly with errors in camera scale. Use 14% as a development compromise. This test cannot establish true dimensions.

In the table each fit omitted one view, then projected into that view. Numbers are means of the five per-view percentages. The same subject is present in all fits. Earlier priors may have seen the views. The control reuses render geometry and a known camera. This tests algorithm behaviour and sensitivity, not blind identity transfer.

| Input and calibration | Turn | Lift at 14% | Lift by omitted front / low / turn / right / left |
| --- | ---: | ---: | --- |
| Known, contour3 displaced | 97.5 | 97.5 | 97.9 / 97.1 / 98.4 / 96.6 / 97.6 |
| Known, rimclean1 | 84.4 | 90.3 | 92.1 / 83.3 / 93.0 / 90.1 / 93.1 |
| Photo C7, contour3 | 46.5 | 68.3 | 88.0 / 59.0 / 70.8 / 37.1 / 86.5 |
| Photo C7, rimclean1 | 48.7 | 67.8 | 85.2 / 60.5 / 67.2 / 41.6 / 84.5 |
| Photo C1, contour3 | 49.0 | 70.2 | 82.7 / 70.1 / 70.4 / 45.6 / 82.5 |
| Photo C1, rimclean1 | 51.8 | 69.5 | 78.3 / 71.8 / 67.6 / 50.0 / 79.7 |

The earlier unconstrained arch had higher omitted agreement from the rig prior but failed physically. The right view remains substantially worse in prediction than the left. Occlusion, tooth numbering, camera, base shape and image consistency are all still live explanations. The [separate cross-expression contradictions](../102-bearings/ENAMEL.md) do not prove inconsistency within one smile.

## Why the bite failed

Using the fitted `contour3` upper with `slip3` lower produced 796 opposing triangle pairs at rest and 145 in smile. Directly carrying each lower tooth by the corresponding upper tooth's transform removed opposing intersections but produced 223 within-row hits. Reapplying spacing in lower material coordinates cleared these and left 14 opposing hits between the two right canines.

[Settle the bite](../../pipeline/harness/paired_bite.py) in a single shared lower frame. An early attempt to translate against intersecting triangle normals demanded more than 1.6 mm. Adjacent triangles can demand incompatible directions after a deep crossing. Instead compute the supporting facet of the difference of the two convex hulls for each crossing pair of crowns. Transform its lower bound back through the jaw rotation. Minimise the norm of one lower translation satisfying the accumulated planes, then recheck the full actual assemblies. A 0.045 mm pad applies to the selected planes. No claim of that clearance everywhere. Upper row and jaw drivers stay fixed.

On rest and smile this needed [+0.251, −0.437, +0.064] mm. Both rows passed the 349-pose plus 129-interval dental screen, while the 8% lift, rotation-only and 14% uniform-scale variants each failed once. With the previous unmodified tissue 292 of those 478 tests still failed. There were 274 tests involving the upper gum against skin. Tissue categories overlap. Even the prior had one chord failure, [documented here](../106-articulation/README.md).

The next independent intermediate grid caught two rigid collisions. Add 39 interior fractions on each of five paths. The protruding left central incisors met at 42.5%, 45% and 47.5% jaw forward. The right canines met at 2.5% right slide. The additional translation was [−0.0235, −0.1994, −0.0758] mm across the whole lower row. The full dental test now cleared 544 poses and 129 playback chords. This remains a finite test. The additional fractions now belong to development. Neither tight interdigitation nor bite function is established by an absence of intersections.

## Offline replay

Use the environment in [the parent study](README.md#offline-replay). No paid calls, rentals or new captures. Never reuse an output label on disk. `travel2` was the pre-stencil travel dump. All its coordinates, rotations and displacements compared identically with `travel3`, used below. Replay with a temporary new name if preserving the current results. Commands with a comment indicating rejection exit 2 by design.

```sh
$p -m unittest tests/test_crown_chain.py tests/test_visible_arch.py tests/test_crown_support.py tests/test_silhouette_rays.py tests/test_arch_bundle.py tests/test_field_support.py tests/test_rank_guard.py
$p $s/chain107.py chain2 --unprotected
$p $s/chain107.py chain3
$p $s/chain107.py chain4 --study omit
$p $s/bite107.py bite3
$p $s/travel107.py travel3
$p $s/trace107.py jaws1 --travel travel3 --teeth-only --sweep --gate --groups lift14_settled scale14_settled lift8_settled lift22_settled turn14_settled  # rejected
$p $s/trace107.py jaws2 --travel travel3 --sweep --gate  # rejected
$p $s/travel107.py travel6 --steps 40
$p $s/seat107.py seat1
$p $s/trace107.py jaws3 --travel travel6 --teeth-only --sweep --gate --study seat1 --groups lift14_travel
```

41 focused tests passed. The chain series took 18.45, 20.64 and 38.16 s. Bite took 1.25 s. A repeat after factoring the paired solver out of the study took 1.63 s and produced identical geometry archive bytes. Travel 40.37 s, initial checks 24.83 and 13.34 s, extended travel 42.65 s, trajectory fit 11.47 s, final dental check 15.63 s. Times vary with concurrent local Blender checks.
