# Which folds actually move?

24 December 2026. A second channel in the [inspection desk](README.md) measures the changing surface at a chosen spatial scale. Watch [Nessa’s right outer eye](http://127.0.0.1:5301/?study=material2smile&case=smile%2Fright45&plate=detail&region=outer_eye.R&metric=detail840). Use the Fine relief plate at native size. The top row comes from the two photographs, including the estimated direction change and the slope recovered from range. The lower row is from reopened, fully evaluated Blender geometry. The difference panel is signed. A reflected crease can have ample contrast but the wrong direction.

## Measurement

The [broad response](RESPONSE.md) tracks skin travel, depth changes and surface turns. A smooth brow can hit those targets and still miss every forehead fold. Keep that test and measure the fine response separately. [Performance capture with adaptive detail](https://studios.disneyresearch.com/2015/07/27/real-time-high-fidelity-facial-performance-capture/) motivated separating the shape solve from the remaining higher frequencies. [Work on dynamic facial wrinkles](https://studios.disneyresearch.com/2024/04/26/fast-dynamic-facial-wrinkles/) motivated checking the result on a deforming surface. The solver and tests here are independent experiments.

* For each fixed ray, difference Gaussian filters at σ 0.84 and 2.604 mm, before differencing the pose and rest. This measures a band of relief, not a 0.84 mm wrinkle depth or proof of recovered pores. Report RMS error of the two lateral normal components in small-angle degrees, vector cosine and projected gain. The renderer recomputes geometric normals. No normal texture, shading or height target is read as the sculpt.
* To estimate reliability, retain disagreement of direct and unmirrored readings, visible area, anchor registration uncertainty, image log contrast and the response from differentiated predicted depth. Opposite directions and excess motion matter. Insufficient area, weak observations or uncertain phase cannot pass. These cues share the same source. They are not independent measurements. A shift across the rays will change the result even when a fold is merely advected.
* As a separate diagnostic, project both cameras onto the same rest chart, reject occlusion, express normals in actor axes and test a translation within 6 chart mm. Fit on alternating 3 mm blocks, evaluate on the intervening blocks and keep the unshifted score. Nearby pixels are correlated. This tests sensitivity to offset, not independent generalisation. There is no patch realignment in grading or feedback.
* The geometry stage solves a screened integration of the remaining slope field, checks camera visibility, combines estimates in a cylindrical skin chart with nominal spacing 0.28 mm and reprojects the displaced mesh three times. Corrections are capped at ±0.58 mm. Each signed map is packed into the master. An editable node group blends the controls and the remaining neutral contribution, with no view dependence or colour projection. Nessa adds change only to the existing sculpt. The independent stock fixtures need a neutral field too.

## Two development probes

Begin each new actor from `templates/master.blend`, the same full human with 52 facial controls. Fit common rest geometry and cameras from neutral views using landmark uncertainty, eye scale, an assumed distance and a correlated deformation prior with 18 and 40 mm scales. Transform skin motion with the local deformation gradient. Fit eyelids, reposition the oral objects rigidly at rest and use stock oral motion. No hero shape, action map or per-actor control edits. The frontal action alone supplies controls and all fitted motion. The oblique action is always excluded from fitting. Both neutral views contribute, so only expression transfer is being challenged.

The original fixed crop lost the outer part of an oblique vowel. It now takes the largest centred shared field within the margin, refusing an inadequate field. The initial development pair retained 11 of 12 comparisons, with a pose rejection for B’s oblique smile. These are **measurement fixtures**. Stock eye and oral geometry have severe unresolved contact failures. They cannot serve as shippable rigs or replace the separate jaw, tongue and blink tests. Do not equate a better response with a passing face.

On A, the smile landmark residual fell from 6.31 to 1.50 model mm with stock controls and on B from 6.69 to 1.69. Forehead lines were largely absent. The first signed recovery improved 45 and 42 checks versus the broad fit with three worse each. Refining on the actual material chart improved 55 and 58 relative to that first recovery, with 10 and four worse. These are correlated checks. On A’s right brow raise, frontal fine forehead error fell from 3.68° to 2.41° to 1.44°. Oblique error rose from 2.51° to 3.18° to 3.90°. On the second set of spatial blocks, the oblique normal-change cosine was −0.37 in place and 0.81 at a displacement of (−1.40, −3.36) chart mm. Image folds also moved vertically, but horizontal agreement was weaker. The resting normals already aligned much better. Pose drift, source edits and projection error remain possible. Preserve the oblique failure.

Nessa’s two-camera smile fit improved the right oblique outer eye from 5.82° to 3.02° with cosine 0.15 to 0.73. The frontal view improved slightly, 3.19° to 2.94°. The low camera worsened from 4.04° to 4.27°. The central forehead during this smile has a weak signal. Do not manufacture a flex there from an anatomical expectation. The stronger brow-raise evidence on A tests detection much more directly. Fine periorbital structure and the inner corner still need work.

## Replay

Use the [environment](README.md#reproduce-the-first-comparison), the [private observation set](ACQUISITION.md) and fresh output names. All listed replays are offline. The initial two-actor build and three-stage evaluation took about 87 s. The two-view smile refinement took 13.6 s. Additional provider spend $0.

```sh
$p -m unittest tests/test_motion_detail.py
$p $s/fixtures.py trial4
$p $s/material_poses.py fixtureatrial4 raised1 --fixture --gain 1.38
$p $s/material_poses.py fixturebtrial4 raised1 --fixture --gain 1.38
$p $s/windows.py flex04 stock folds raised1 --actors fixtureatrial4 fixturebtrial4 --region forehead --action brow --views front turn --names Controls Initial Refined
$p $s/crossview.py offseta brow --fixture fixtureatrial4
$p $s/crossview.py offsetn smile --regions forehead.R outer_eye.R malar.R nasolabial.R
$p $s/material_poses.py shield7 materialnext --actions smile --views front right45
$p $s/detail_probe.py shield7 oldsmile --actions smile
$p $s/detail_probe.py materialnext newsmile --actions smile
$p $s/history.py publish reliefnext newsmile --before oldsmile
```

Keep the actions identical. An intentionally mismatched desk entry `material1` compares a smile to four gestures and loses all missing rows. Use `material2smile` for the matched comparison. Trial results are under `.cache/review101`. Light, off-camera inspection, contacts and temporal continuity remain separate gates.
