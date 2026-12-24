# Lips sliding over teeth during expression

24 December 2026. Development on Nessa. These are geometry trials on a copy of the complete [material expression master](DETAIL.md). Start with [the left smile](http://127.0.0.1:5301/?study=seecheck4&case=smile%2Fleft) and [the frontal vowel](http://127.0.0.1:5301/?study=seeguidearc2&case=aa%2Ffront). Use [source checks](SOURCES.md) for absolute position, motion and disputed labels. Both of these fits fail the combined quality bar. Keep them as controls. Neither uses the reserved expression bearings or a blind actor.

## Mechanics

This experiment asks whether moving the corners around the arch can recover the profile without cutting through the rigid teeth. [Disney's corrective lip study](https://la.disneyresearch.com/publication/user-guided-lip-correction/) treats the lip boundary as a special structure. [Local anatomical retargeting](https://studios.disneyresearch.com/2022/07/24/local-anatomically-constrained-facial-performance-retargeting/) motivates distinguishing local soft motion from a single jaw transform. [Physical face fitting](https://studios.disneyresearch.com/2024/07/28/learning-a-generalized-physical-face-model-from-data/) provides context for future tissue constraints. No code, data, assets or trained models from this literature enter the solve. Use the existing [calibrated cameras](../100-cast/ANGLES.md), [rigid hinge](MANDIBLE.md) and [tongue](VOWEL.md). This is a geometric contact model. It has no measured tissue thickness, fibre activation or force balance.

* In the arc control an analytic radial field guides a wide smile. A rounded, narrower opening tests speech. These hand-specified development priors are an ablation. The measured branch instead triangulates the commissures against reliable views. Fit the largest connected opening in each view, use both profiles where available and downweight uncertain side depth. Guide the wet upper and lower margins by projected observations and carry motion outward along the lip rings. The dry lip needs its own support. An inner crease alone leaves a sharp ridge.
* Build one displacement field per action on the same material vertices. Fit both together. Use the cage and a sparse approximation of its smooth limit. Test skin vertices and triangle centres against teeth, gingiva and tongue. Also test hard vertices against the soft wall. Preserve the separation of lining and skin in both directions. Each local constraint is a plane through a closest-point pair in the known starting configuration.
* Split the solve between a sparse global quadratic step and local projections on separation and displacement derivatives in the tangent frame of each original triangle. Bound the total norm of the two tangent derivatives. Record the actual maximum and remaining margin shortfall. This is a finite iteration solver. A requested bound and an achieved bound can differ. The solver cannot certify nonintersection.
* At intermediate positions, evaluate the actual nonlinear rig at blended controls. Keep the same two displacement fields as unknowns. Multiply each field by its driver weight at that point. Bring the limiting constraints into the joint solve. For persistent crossings `separate` can add nine inequalities for each colliding triangle pair, choosing a separating axis on the verified original pose. Always verify independent sampled poses after saving. Each result adds two editable driven shape keys, and leaves the parent intact.

## What went wrong

Pulling the corners straight back caused over 1,300 intersecting pairs in an early experiment. Sliding around a cylinder helped. Enamel clearance alone could push the inner lining through the cheek. The reverse wall constraints passed the endpoint checks but `liptrace1` failed six transitions. In `liptrace3`, half-smile and the midpoint between sad and smile each had ten skin–tooth pairs. The independent initialization for `liptrace4` had 585 skin–tooth pairs at the smile to AA midpoint. The joint fit included 37,739 constraints across the two fields. Maximum motion was 15.43 mm and the margin shortfall was 0.098 mm. The reloaded `liptrace2` and `liptrace4` each had zero reported collisions on 209 tested combinations at base and level 2. Finite samples cannot certify all animation. The [surface measurements](SOURCES.md) still catch large errors.

| Measurement | Reference | Parent | Arc | Measured |
|---|---:|---:|---:|---:|
| Smile, left opening Dice | 1 | .37 | .66 | .66 |
| Smile, right opening Dice | 1 | .57 | .80 | .75 |
| Smile, right oblique opening Dice | 1 | .92 | .87 | .81 |
| Smile, left upper teeth mm² | 249 | 82 | 150 | 125 |
| Smile, front lower teeth mm² | 22 | 138 | 128 | 156 |
| AA, front opening Dice | 1 | .90 | .96 | .96 |
| AA, front lower teeth mm² | 92 | 197 | 80 | 94 |
| AA, front lower teeth Dice | 1 | .47 | .59 | .46 |
| AA, left opening mm² | 141 | 0 | 0 | 3 |

The front AA lower teeth are now the right *area* in the measured fit. Their overlap is worse than the starting point. In profile the lip and exterior cheek still occupy space where the photograph shows the inside of the mouth. The far side of the opening is unresolved. The measured method does not consistently beat the arc control. A valid next experiment should use visibility to modify the whole intervening surface and check broader facial motion in parallel. No release or transfer claim.

## Offline replay

Use the [study environment](README.md) with the archived private `headoral2` scores. Choose fresh labels. `liptrace2` and `liptrace4` were the original arc and measured copies. Scripted replays `retrace2` and `retrace4` took 18.26 and 20.01 s. Reopening all four and comparing both complete expression surfaces at level 1 gave a maximum difference of 0.0 mm between each original and replay. The full 209-state sweeps for the measured fit took 17.84 and 120.42 seconds. Additional provider and GPU charges were zero. Reports use the [previously recorded licence and data limits](ORAL.md). All model files, comparison images and inputs stay local.

```sh
$p -m unittest tests/test_sliding_contact.py tests/test_labial_motion.py
$p $s/travel.py material1 arcnext --method arc
$p $s/travel.py material1 measurednext
for actor in arcnext measurednext
do
  for level in 0 2
  do
    $p proof/100-cast/articulation100.py --label "$actor" --level "$level" --extra
  done
  $p $s/mouth.py "$actor" "score$actor" --actions smile aa
done
$p $s/mouth.py material1 scoreparent --actions smile aa
$p $s/history.py publish lipcomparison scoremeasurednext --before scoreparent --gate
```

The gate records all regressions and exits 2. Inspect the plate and the source check with each stage selected. The metrics include correlated observations. A count of improved rows cannot establish quality.

## Open the line of sight

`opening.py` keeps the same material rows and rigid lower dentition. It changes the jaw amount for the smile and follows camera evidence after deformation. The test amount of 0.206 was selected in development, so this is not evidence that the jaw can be estimated for another face. Hold that setting fixed when testing transfer. Opening the jaw moves the soft lining too. Part of the earlier pose is retained as a guide while tissue slides. The solver places row two near a signed border and pushes occluding surface points out of observed open space. At a profile the direction to the exterior is different on the two sides. A one-sided distance to the posterior end of the opening guides the depth of the corner. No per-image shift is fitted in the comparison. The first linearization and the second on the deformed copy have different weight schedules. Transition cuts refine the latter after reopening.

[Smile left](http://127.0.0.1:5301/?study=seeguide12&case=smile%2Fleft) opening Dice went from .37 to .76 and right from .57 to .82. Estimated visible upper enamel went from 82 to 164 against 249 model mm² at left and from 102 to 188 against 253 at right. [AA front](http://127.0.0.1:5301/?study=seeguide12&case=aa%2Ffront) went from .90 to .98. Visible lower enamel changed from 197 to 93 against 92. [AA left](http://127.0.0.1:5301/?study=seeguide12&case=aa%2Fleft) recovered about 92 of 141 mm² of aperture and a visible tongue. Its automatic lower enamel reading is disputed by the independent colour test. The sharp upper rim, gaps beside the tongue and smile fold are still wrong. Re-evaluating the whole face caught 99 regressions, 33 improvements and 15 lost measurements. Keep this as an experiment.

The base and second subdivision passed the earlier 209-sample contact bank. The first subdivision crossed in 33 frames of a 130-frame motion. Higher subdivision introduced separate brow defects. Do not select a winner from a frontal overlap, a global average or one level of detail. Continue with [contact and compression](RESOLUTION.md). The baseline before local repair was `liptrace12`. The command-line replay matched this and its parent `liptrace10` with maximum absolute error of zero mm in the reopened level-one smile and AA arrays. The two steps took 47 s and 64 s during concurrent local evaluation. Additional provider spend $0.

```sh
$p $s/opening.py material1 viewfit10
$p $s/opening.py viewfit10 viewfit12 --stage refine
$p $s/mouth.py material1 originalopen --actions smile aa
$p $s/mouth.py viewfit12 newopen --actions smile aa
$p $s/history.py publish checkopen newopen --before originalopen
$p $s/passage.py viewfit12 checkmotion --level 1
```

Use unused labels. All observations, intermediate masters and review images stay private.
