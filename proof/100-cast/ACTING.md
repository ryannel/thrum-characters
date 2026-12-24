# Nessa · observations to editable facial poses

24 December 2026. Working study. [Eyes and eyelids](EYES.md) precede this step. [The earlier E test](../99-performance/README.md) established differential registration. This stage uses Nessa's own six H3 front edits, five accepted as observations and a failed consonant. All private photos, graphs, sensor files and features remain in the cache. Local processing only. No new spend.

## Scope of the test

Use the approved face and same neutral edit, already fitted in 3D. Move the rig to an action by matching *change from rest*. Avoid solving a new identity, rescaling the jaw independently or sculpting teeth into a lip texture. A photograph of a performance is evidence about the visible motion. It gives little information about hidden surfaces or the path between poses. The second-angle edits are generated constraints for testing visual transfer. They do not measure an actual performance.

The [Disney markerless jaw work](https://studios.disneyresearch.com/2019/07/12/accurate-markerless-jaw-tracking-for-facial-performance-capture/), [parametric dental reconstruction](https://studios.disneyresearch.com/2016/11/11/model-based-teeth-reconstruction/), [empirical jaw model](https://studios.disneyresearch.com/2018/07/30/an-empirical-rig-for-jaw-animation/), [DECA](https://deca.is.tue.mpg.de/) and [Epic's expression pose editing](https://dev.epicgames.com/documentation/en-us/metahuman/expression-poses-editing) inform the separation between bones, fitted expression controls, artist adjustments and animated skin. [ScaffoldAvatar](https://studios.disneyresearch.com/app/uploads/2025/07/ScaffoldAvatar-High-Fidelity-Gaussian-Avatars-with-Patch-Expressions-Paper.pdf) suggests a way to evaluate local expressive appearance if richer capture becomes available. We retain mesh motion on the editable rig and use signed displacement in original material coordinates. These are engineering choices. No corresponding trained weights, characters, or code were imported.

## Procedure

1. `targets100.py` checks the neutral master and pose photos. For each action, estimate only a rigid image similarity from matched skull and ear features, observed twice with Lucas–Kanade flow. Compute displacements of 478 landmarks in the fixed frontal frame. Use 62.418 mm as fitted interocular distance throughout. Reproduce the original lens to subpixel precision at all cage sites. Extract the actual 52 control deltas from the Blender file. The neutral edit and its hairier predecessor are separate sources. Use the former as the sole anchor for motion.
2. `harness.performance` interpolates the anatomical lip borders and lid rims at fixed material fractions. Fit a robust bounded mixture through the camera differential on the Catmull–Clark limit. Couple corresponding left/right controls weakly. Use the detector's change in score as a prior. Omit eye direction, tongue and lateral jaw guesses. Simply copying the detector would send both eyes down about 0.74 on a blink. The requested M came back pursed (`mouthPucker` about .99). Keep its record for diagnosis only. A blink has a hard closure target and no lower-face motion.
3. `acting1` looked better numerically than a detector estimate but failed visually. The smile moved the mouth corners about 10 mm out and 9 mm up in the front edit, with nearly touching teeth. The fit drove the jaw to .289 and separated the teeth. It also produced 61 skin intersections on the cage and 60 at level 2. A closed vowel trial leaked an opening. Reject.
4. `harness.incisors` uses the leading brightness transitions on both central incisors. The smile gives the clearest upper margin, 3.60 mm below the neutral lip seam. The upper tooth in the AA edit appears at 1.30 mm, an inconsistency of 2.30 mm. Keep a single upper arch. The lower AA edge sits at 20.90 mm. The lower smile edge is uncertain, so use the small-gap prior. `bite100.py` evaluates arch placements on captured Blender poses. Simply dropping both arches 3 mm clipped the lower wall on the sealed pose. At 5 mm the tongue and teeth also intersected. Moving the arches as a unit with a small pitch, a setback and accompanying tongue adjustment cleared the tests. These ratios are explicit assumptions about unseen anatomy.
5. `calibrate100.py` fits a rigid placement with 4.87 mm descent at the pivot, 10.71° pitch, 1.90 mm setback and 1.95 mm tongue descent. Keep the existing pose-driven jaw bone and independent upper and lower teeth. This put the smile jaw at .166 and decreased visible tongue area from 208 to 23 mm² at level 2. Full AA saturates the present hinge and misses the observed lower edge by about 2.01 mm. The edited master `occlusion` passed all 330 original motion tests after reload (8.4 / 17 / 30 / 78 / 251 seconds approximately at levels 0 through 4). This does not establish a good tongue pose in speech.
6. `acting2` bounds combined lip actions and corrects closure. `action3` adds a compact smooth field from residual image motion on the posed mesh. Preserving an entire neighbourhood of each risky triangle also suppressed movement of the corner. `action4` instead projects active signed-area constraints onto their vertex stencils on the cage and subdivision limit. Check both potential diagonals. The mouth corner RMS improved from 4.02 mm on the control fit to .58 mm.
7. `action5` applies measured normal and depth changes. Compute independent camera scales and offsets on relatively fixed skull sites in the original and flipped Sapiens readings. Solve along the projection rays. The front error barely changes but the fitting signal improves. Independent motion of thin layers caused 20 skin pairs in the coarse smile. `action6` extends the depth motion through a 4.7 mm neighbourhood in 3D before the final test. No detected contact in seven fractions per action on the cage or level 2. Each of the four broad corrections is a separate shape key. It is activated together with the corresponding mixture. The ordinary controls remain editable.

| Target | Still | Detector change | Bounded controls with bite | Plus corrective | Depth residual before / after |
|---|---:|---:|---:|---:|---:|
| Smile | 5.80 | 3.41 | 1.45 | 0.63 | 3.66 / 2.28 |
| Sad | 1.70 | 1.25 | 1.00 | 0.50 | 1.61 / 1.02 |
| AA | 10.91 | 3.15 | 1.96 | 0.51 | 3.90 / 2.84 |
| OO | 4.42 | 1.99 | 1.28 | 0.35 | 2.31 / 1.42 |

First four columns are image-plane RMS landmark residuals in working mm on the fitting image. Last column uses the paired **fitting** depth estimates, in mm at the inferred scale. Neither is an independent quality score. Remaining concerns include tongue height, upper lip thickness, the mouth opening in OO, tooth exposure outside the fitted lens, weak orbital volumes, asymmetric crow's feet and excessive pinching near the ends of the smile.

## Moving skin

The artwork includes real mesh motion as well as a shader bump layer. `wrinkle100.py` adds four packed 16-bit maps and an editable geometry modifier. Each driver reads the corresponding corrective shape value. An artist can independently set the height gain. Locations are inferred from the images, amplitudes are priors and line depth has no physical ground truth. Read the actual post-modifier vertices with the layer disabled and enabled, then return to neutral.

* `lines1 / fold7` used a multiscale groove detector adapted from the neutral portrait. It over-selected spots, barely moved the frown and produced similar peak amplitudes across all poses. Maximum change at level 3 was about .14 mm. Reject.
* `lines2 / fold8` compares dark troughs with nearby neutral contrasts at five widths. Prefer sustained lines with coherent neighbours and an actual rise either side. The frown and chin appeared under opposite lights. Inner orbit shadows appeared on unrelated poses too.
* `lines3 / fold9` discounts responses present in at least three of the four actions on the same material patch. Matching uses a smoothed thin-plate field, excluding the separating inner lip rims. When the warp reverses, the affected samples are suppressed. AA had 150 reversed pixels inside the initial domain. The final layer reached changes of 0.603, 0.667, 0.282 and 0.353 mm in the smile, sad, AA and OO tests. Exactly zero change at both neutral samples. Iris and oral surfaces are separate from this modifier. The result remains somewhat asymmetric and the line beside the inner eye is too strong.

## Run locally

Preserve the [private selection](CAMERAS.md), sensors and earlier [portrait](PORTRAIT.md) and [detail](DETAIL.md) prerequisites. The acting recipe expects the Nessa set with the six named performances. No provider calls occur. Run in a separate study cache to preserve a previous attempt.

```sh
export THRUM_OFFLINE=1 THRUM_SCULPT_SET=nessa HF_HUB_OFFLINE=1
export PYTHONPATH="$PWD/pipeline:$PWD/proof/98-sculpt"
p=.venv/bin/python
s=proof/100-cast
$p $s/build100.py performance performancecheck
$p $s/build100.py performance --run
$p $s/build100.py performancecheck --run
$p $s/bite100.py --cache --level 0
$p $s/response100.py fit --label acting1
$p $s/response100.py review --label acting1 --level 2 --steps 4
$p -m unittest tests/test_cast_actions.py
```

The offline production steps took about 3.9 s to extract and register the controls, 2.3 s to rebuild the arches, .10 s for the sparse mixtures, 6.1 s to project poses, 3.4 s to derive four skin maps and 3.5 s to install the layer. These stage clocks exclude interpreter startup, some file reloads and reviews. A separate Cycles frame at 678–810 pixels took 18–24 s on this Mac. The slowest step in testing is many samples at the final level. The portable copy of the preceding body does not include these additional poses.

Inspect `.cache/sculpt98/nessa/fold9/Nessa.blend`, `recipes.json`, `line_audit3.jpg`, `compare2.jpg` and the relit PNGs there. All photos, derived signals, animations and Blender files stay private. The jaw is driven by shape keys. Apply the whole `controls` entry from the corresponding recipe, including `Detail Smile`, `Detail Sad`, `Detail Aa` or `Detail Oo`. A detailed pose key is only the final correction. It is not designed to replace the entire mixture.

## Additional angles after freezing

The frozen `531243b` actions had **no detected intersections in 155 samples** on reload. These cover neutral and five fractions of each of six separate actions at each of levels 0–4. This excludes blends between expressions. The five sweeps took about 272 s combined, including image generation locally.

To check how much of the motion is genuinely 3D, reserve four additional generated expressions. Load the fitted neutral lenses without refitting. Estimate global similarity from the skull and ears. For the smile and sad edit compare projected displacements of the same cage-limit material samples, in mm at the inferred nasal scale. The full side view with an open mouth failed automatic landmark detection. Compare the *change* in rightmost contour, at 311 rows from 10 to 55 mm below the nose tip, against the reloaded level-2 visible surface including the teeth. The backdrop must be plain, with margin. The profiles are compared relative to their own neutral outlines. This discounts any constant nose or jaw offset. The two groups use different metrics.

| Reference | Still RMS mm | Control mixture | With correction |
|---|---:|---:|---:|
| Left turn, smile | 9.638 | 6.309 | 5.938 |
| Left turn, sad | 1.818 | 1.660 | 1.639 |
| Profile, AA | 4.160 | 4.022 | 3.394 |
| Profile, OO | 6.541 | 4.842 | 3.465 |

The biggest improvement is pursing. In both vowels, the corrected profile tends to retract by about 2.3 mm too much. There is a sharp inward notch in the aperture and the lower lip is weak. The smile reads in silhouette but the upper teeth, cheek lift and compression near the eyes fall short. The angry-looking brow in the reference sad edit varies between views. Inspect the error against the change in generated pose before using these observations as a training target. The rank for the sad pose is weak evidence at best. The generated head also appears to turn slightly in the smile. The reference skull is almost stationary, which does not guarantee consistent facial landmarks or articulation. Treat this as a same-identity angle test, separate from transfer to unseen people.

```sh
THRUM_OFFLINE=1 .venv/bin/python proof/100-cast/build100.py bearings --run
THRUM_OFFLINE=1 .venv/bin/python -m unittest tests/test_cast_bearings.py
```

Review `.cache/sculpt98/nessa/unseen/{left45,right}.jpg` and `validation.json`. The enlarged `*_outline.png` files plot the view in cream, projected change with corrections in cyan and controls alone in coral. Processing took 10.1 seconds locally. No additional paid calls. These four poses stay out of subsequent optimisation. Re-evaluating the same images after seeing them is regression testing.

## Closing lids during another action

An individual blink cleared the separate checks. In `line1`, closing both eyes on a fading smile caused 319 and 269 pairs of crossing skin triangles at frames 132 and 133 on the cage. The same two frames reached 1,052 and 674 at level 3. No globe visible under the closed lids, so an eye-area test on its own would call this a success. In the 32-pose sweep, 23 combinations crossed at the cage.

`harness.blink_mixture` fits a shared rotation in ellipsoid coordinates to the underlying expression around the lid. Use a single transform to carry both sides of the closed seam, ease it into the lining and outer orbital loops and leave motion elsewhere unchanged. Eight editable Blender corrections read from the expression detail keys and left and right blink. Remove the fraction of a blink that comes with the expression itself. Trigger the correction by multiplying the remainder with the current expression weight. One eye can still close by itself. This assumes the rest of the pose recipe is active and leaves uncalibrated free-form controls unproven.

`together1` is the first result. Each level from 0 to 4 cleared 32 sampled poses. These include four stages of closure in four expressions, blends between different expressions, gaze, and winks. No detected crossings in the eye region or exposed globe on the closed side. The five sweeps took about 265 s total. The upper lid remains stiff and a dark recess is visible by the eyeball under oblique light. A numerical clearance is insufficient.

`line2` stores editable head, eye and expression tracks, with both previous body actions retained by name. This is a silent 145-frame diagnostic, 24 fps. The motion starts and ends at rest. The jaw and facial details follow the actual Blender drivers. An authored lips-pressed gesture substitutes for the rejected M edit. There is no speech timing claim. Reopened frames all cleared the facial contact test at all five levels, including all 145 level-4 frames in 541.67 s. The first 39-frame subset was replaced with the full run. A 630 × 720 software clay preview of level 2 took 113 s including the measurements. It omits shader detail.

```sh
THRUM_OFFLINE=1 .venv/bin/python proof/100-cast/build100.py rehearsal rehearsalcheck --run
THRUM_OFFLINE=1 .venv/bin/python -m unittest tests/test_cast_closure.py
```

Inspect `together1/closure4.jpg`, `line2/take2.mp4`, `line2/take2.jpg` and `line2/Nessa.blend`. The first `recital` GLB attempt exposed a material bug. The exporter selected a single greyscale height map as its tangent-space normal map, and omitted tangents. The validator returned one warning. Keep the two kinds of maps separate and verify again before using that copy. The portable solver now selects only named joint corrections when fitting joint arcs so the new blink shapes do not produce eight unexcited columns.
