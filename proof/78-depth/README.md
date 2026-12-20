# 78 · What does one portrait tell us about shape?

[Orla](orla/README.md) · [Arun](arun/README.md) · [Clean controls](controls.md) · [Profiles](profiles.md) · [Ray conflicts](cells.md) · [Depth edits](response.md) · [Capture experiments](experiments.md) · [New portrait](reproduction.md#a-new-portrait)

**Orla’s bridge widens during the first landmark fit.** The source section measures 19.4 mm in the portrait depth and 18.2 mm in the turnaround. The old fitted cage measures 23.0 mm. On the saved evidence the new solver reduces the exported width from 23.2 to 20.2 mm. The same recipe brings Arun’s from 23.6 to 23.2 mm. These are model-scale estimates. Neither person passes the four independent depth and relief tests.

The [private viewer](http://127.0.0.1:5202/) starts on the last validated builds. Open [Orla](http://127.0.0.1:5202/?person=orla&build=ten-checked&view=front) or [Arun](http://127.0.0.1:5202/?person=arun&build=ten-checked&view=front) to see the experimental clay in the original portrait camera. Choose a measured view to compare the reference, rendered depth and signed errors. Free rotation and motion are for inspection. The measurements always use the fixed cameras.

For a new person start with the [standard command](reproduction.md#a-new-portrait). After map review, use `--check-rays` to see which parts of the input disagree before fitting. Inspect the checked ten-view result alongside the four-view control before trying any optional refinement. The [pixel comparisons](transitions.md) show how often a better average conceals lost detail. Keep the existing validated assets for publication.

![Orla in the same portrait and oblique cameras, before eye clearance](orla/comparison.jpg)

## Where the old fit loses the evidence

I replayed [the saved inputs for Orla](../75-photo-fit/orla/source.json) and [for Arun](../75-photo-fit/arun/source.json). Each replay reproduces its original GLB byte for byte. The ruler samples a 2 mm band centred 19 mm below the pupil line at a 62.5 mm pupil span. It averages ten rows, smooths at σ = 0.6 mm and counts the width at half height above the ±21 mm chord on a 0.2 mm grid. A positive affine conversion of depth leaves this width unchanged.

| Stage, model mm | Orla | Arun |
| --- | ---: | ---: |
| Native close depth → packed | 19.4 → 19.4 | 21.2 → 21.2 |
| Native sheet front → packed | 18.2 → 18.2 | 22.2 → 22.2 |
| Template | 21.2 | 23.6 |
| Horizontal landmark displacement alone | 23.2 | 24.8 |
| Vertical displacement alone | 21.0 | 22.6 |
| Both together, unchanged Z | 23.2 | 24.4 |
| Original cage → original GLB | 23.0 → 23.2 | 23.4 → 23.6 |
| Original GLB with depth disabled | 22.0 | 24.4 |
| New registration scaffold → first range correction | 22.6 → 20.6 | 24.8 → 23.8 |
| New cage → checked GLB | 20.4 → 20.2 | 23.6 → 23.2 |
| One portrait with replacement sheet, checked GLB | 18.8 | 22.4 |

[Orla’s raw section](orla/section.json) and [Arun’s](arun/section.json) include the pixel-derived profiles and the coordinate ablations. The [stage traces](orla/legacy-trace.json) show why Orla’s result survives. Camera fitting retains the frontal widths. The three volume steps leave 23.0, 23.2 and 23.4 mm. Tangent integration brings this to 23.0. Subdivision preserves it. Final normal projection adds 0.2 mm. Float storage adds nothing measurable. The old cage with depth disabled is [22.4 mm](orla/disabled-trace.json). Disabling ranges actually helps that measurement.

The original [volume fit](../../pipeline/clay/volume.py) ends with a control spacing of 21.875 mm. It repeatedly estimates range scale and offset against the moving shape. The [tangent fit](../../pipeline/clay/relief.py) gives range a small, outlier-limited coefficient. Later detail steps rely on normals. The [old loss](../../pipeline/clay/metrics.py) samples a changing set of visible points, refits depth, combines means and medians across cameras, then compares aggregate loss ratios. Its face term averages angles over five broad regions. A narrow, systematic error can cost very little.

For example, the original Orla profile step worsens the relative-depth loss from 2.842 to 2.891 mm and facial normals from 17.22° to 18.14°. Profile error falls from 1.017 to 0.562 mm. The resulting ratio score is 0.939 against 1 for doing nothing. Final projection widens the bridge and worsens relative depth again, yet scores 0.981 because facial normals improve. Neither step has to pass an individual camera or a relief test.

![Widths and relief at seven levels](orla/section.jpg)

### How much of that change comes from depth?

The [first-stage ablations](stages.md) isolate the effect of the new frontal update. On Orla it takes the 22.6 mm scaffold to 22.2 with normals alone, 20.8 with depth alone and 20.6 with both. The joint fit recovers much of this change on its own. Skipping the first step yields a 20.4 mm export. Even turning off depth everywhere yields 20.4 mm. The height above the chord, however, rises from 21.00 to 23.42 mm when the full fit uses depth. Absolute agreement across the sheet-front bridge rises from 65.89% to 92.64%. The finest relief score there falls by 0.16 percentage point.

The [signed test at the original section](section-response.md) moves the flanks in the two frontal depth fields. On Orla the old solver recovers 1.45% of the requested displacement with no measurable change in width. The new four-view fit recovers 51.03% and the ten-view fit recovers 42.88%. Arun’s recovery rises from 1.52% to 38.63% and 31.87%. All other depths, normals, colour and landmarks stay fixed. Wherever another direction sees the feature it retains the original measurement.

![Commanded and recovered displacement of both flanks](section-change.jpg)

The [first update analysis](sensitivity.md) explains part of the uneven response on Arun. When the original residual weights stay fixed through each iteration, recovery on the less responsive side rises from 10.9% to 19.7%. The mesh can express 99.3% of the requested change in an isolated linear projection. The full fit must also respect surface constraints and competing observations.

## What changes in the solver

1. [Register once](../../pipeline/clay/registration.py). Use landmarks, normals and silhouettes to recover a scaffold from the main directions without depth. Fit each remaining rigid orthographic camera against that same scaffold. Estimate a single positive affine range conversion per image on well-facing surface. Record the pose, calibration, support and alternative pole solutions. A weakly constrained view stays uncertain. The fitted scaffold sets a gauge for relative depth, so errors in that shape can bias all candidates.
2. [Correct the initial fit](../../pipeline/clay/depth_fit.py). Let dense frontal measurements move the surface along camera rays while keeping projected landmarks in place. Continue on the cage and the subdivided skin. The ruler, named regions and identities never enter the update. A silhouette constrains a grazing surface. Normals constrain tangents. Motion, strain, bending and contact limits protect the rig.
3. [Fuse visible rays](../../pipeline/depth/fusion.py). Re-render first hits, differentiate their depths through triangle barycentrics and subdivision weights, and solve a sparse system. Give conflicting ranges less influence during fitting. Keep their full cost in evaluation. Obliques and poles contribute most where the main views are foreshortened. The [camera](../../pipeline/depth/camera.py), [occlusion](../../pipeline/depth/occlusion.py), [consistency](../../pipeline/depth/consistency.py) and [measurement](../../pipeline/depth/evaluate.py) code accepts other meshes and world units. Head landmarks, occlusion by facial hair, skin constraints and eye clearance live outside that core.
4. [Read back the export](../../pipeline/clay/score.py). Use the actual skin triangles and eye inserts. A fixed anatomical cut separates a head observation from the rig’s unobserved torso. Every card also reports the entire dressed GLB. The [missing-pixel audit](missing.md) identifies what the uncut rays hit. A jacket behind a missing jaw cannot rescue that measurement.

### Fixed tests

The [protocol](protocol.md), [measured limits](tolerances.json) and [recipe and code hashes](frozen.json) precede the final evaluation. Development used the saved Orla inputs. Arun’s response to the new recipe was held back. Subsequent [eye clearance](inserts.json) and [follow-up experiments](experiments.md) are separate, with the original scores retained.

| Test at 62.5 mm span | Same-image repeat, mm | Cross-view, mm | Limit, mm |
| --- | ---: | ---: | ---: |
| Absolute range | 1.410 | 5.271 | 2.896 |
| Relief relative to σ = 6 mm | 0.515 | 0.389 | 0.800 |
| Relief relative to σ = 1.5 mm | 0.389 | 0.234 | 0.482 |

The limit uses the smaller typical discrepancy multiplied by 1.96 / (0.67449 × √2). This estimates a single-measurement noise scale. Correlation and pose drift prevent a confidence guarantee. Each test keeps the original unwarped rays. Background, one-pixel rim, unavailable source estimates and missed hits are counted separately. Missing hits fail and enter the error distribution at infinity. The reports give both full and covered P95, signed connected patches, full-resolution counts and the same fixed local regions for every candidate.

### Results on the saved inputs

Each number is the percentage of that camera’s valid interior rays within the absolute limit. **All four must pass independently**, along with local and fine relief. The extra close portrait, when supplied, must pass separately. See the [Orla scorecard](orla/README.md) and [Arun scorecard](arun/README.md) for all ten cameras, portrait checks, fine detail, coverage and regressions.

| Person | Fit | Front | Left | Back | Right |
| --- | --- | ---: | ---: | ---: | ---: |
| Orla | Study 75 | 42.8 | 36.7 | 22.6 | 37.5 |
| | Study 75 without depth | 53.0 | 32.8 | 34.4 | 32.6 |
| | New without depth | 59.1 | 32.5 | 42.6 | 34.9 |
| | Four | 71.4 | 54.5 | 61.8 | 63.6 |
| | Ten, checked | 73.3 | 52.7 | 61.5 | 61.5 |
| Arun | Study 75 | 36.8 | 26.2 | 22.5 | 35.5 |
| | Study 75 without depth | 35.4 | 20.4 | 57.0 | 29.9 |
| | New without depth | 41.8 | 17.8 | 54.2 | 25.7 |
| | Four | 52.3 | 35.5 | 75.4 | 41.5 |
| | Ten, checked | 52.6 | 35.1 | 74.4 | 40.7 |

The ten-view fit improves absolute agreement over study 75 in all eight comparisons. The additional six views improve only two main directions over four alone. Orla’s crown and underside gain 2.06 and 2.57 percentage points on their own cameras while the right profile loses 2.10. Arun’s local relief on the left falls from 67.3% in study 75 to 54.4%. Visible problems include excess forward projection in Orla’s profile, ridges near the temples and neck, and uncertainty about Arun’s jaw under his beard. A better bridge section does not establish likeness.

The [paired profiles](profiles.md) expose a different failure. Despite the narrower frontal section, Orla’s checked left and right profiles extend 5.08 and 4.84 mm past the reference at the comparison row. An additional outline and relief pass brings these offsets to 3.73 and 3.60 mm while keeping the 20.2 mm frontal section. The four follow-up fits gain 199,705 hits in total without losing a single previously covered input ray. On independent close portrait depth, Orla’s replacement loses 2.03 percentage points and Arun’s gains 0.85. This pass remains optional.

The [native visibility experiment](peers.md) asks which pixels agree with an independent camera. It improves absolute depth on those pixels in all 16 main-camera comparisons across two people and two sets of inputs. Counting every valid ray, 13 of 16 depth scores and 8 of 16 fine relief scores improve. Only 8,996 of Orla’s 41,733 sheet tip pixels have independent support without conflict. On those pixels the new pass reaches 96.8% within the depth tolerance. That figure says little about the remaining 32,737 pixels. A [pair of failing rays](orla/edge-rows.jpg) shows why even a submillimetre difference at a visibility boundary can matter. Compare [Orla](http://127.0.0.1:5202/?person=orla&build=ten-visibility&view=atlasFront) and [Arun](http://127.0.0.1:5202/?person=arun&build=ten-visibility&view=atlasFront) in the private viewer.

The [directional relief experiment](directional.md) improves local and fine relief across all 16 main-camera comparisons. Absolute agreement improves in 13. Across 42 full-resolution inputs it gains 112,860 hits with zero lost coverage. A [five-pixel example](orla/ridge.jpg) shows why this gain is insufficient. A temple ridge still projects 2.00 mm above its chord where measured depth and integrated normals put it within 0.16 mm of flat. Inspect [Orla](http://127.0.0.1:5202/?person=orla&build=ten-chords&view=atlasFront) or [Arun](http://127.0.0.1:5202/?person=arun&build=ten-chords&view=atlasFront).

The [five-pixel trace](leverage.md) separates how each camera moves the ridge. In the original ten-view fit, the right depth field pulls its centre inward by 2.59 mm but pulls its ends inward farther. Its contribution to height is **+2.92 mm**. The frontal outline also adds height. Removing [mistaken visibility boundaries](crossings.md) changes the final height by only 0.001 mm. The independent replays reproduce the same original GLB.

The [rim experiment](rim.md) spreads that movement along the surface. The [same row above the ear](orla/membrane/saved-relief.jpg) falls from 2.39 to 0.34 mm. Across the 16 main views, fine relief improves in 15 but absolute depth improves in only one. The new constraint stays out of the default solver.

The [coverage experiment](retention.md) traces how much of that ridge returns when lost rays are restored. Solving for a smooth correction around the supporting triangles leaves 1.74 mm. Across the four fits it gains 120,868 hits and loses none. Absolute agreement improves in 14 of 16 main-camera comparisons. A fixed prior on accurate depths hinders recovery on clean inputs and weakens both controlled edits on all four sets. This version remains a study candidate. See [Orla](http://127.0.0.1:5202/?person=orla&build=ten-reserve&view=right) and [Arun](http://127.0.0.1:5202/?person=arun&target=direct&build=direct-reserve&view=front).

Requiring [both opposing outlines](hull.md) to agree before moving the surface reduces the [Orla profile offsets](orla/saved-opposed.jpg) to 2.70 and 2.57 mm with no change in width. Relative to the preceding coverage correction, agreement at the tip falls from 94.98% to 59.56% on the saved sheet. The rear crown on the replacement falls from 63.26% to 29.68%. The [local change maps](orla/changes.jpg) show the lost and gained pixels separately. These trials also remain private. Compare [Orla](http://127.0.0.1:5202/?person=orla&build=ten-hull&view=left) and [Arun](http://127.0.0.1:5202/?person=arun&build=ten-hull&view=left).

![Arun’s original portrait and restricted geometry-only oblique](arun/comparison.jpg)

The [controlled depth edit](response.md) changes a raised and a recessed patch using differences rendered from a known deformation. All other inputs stay fixed. In the portrait camera the two recovered coefficients rise from 0.176 and 0.038 to 0.894 and 0.582 for Orla, and from 0.137 and 0.215 to 0.873 and 0.589 for Arun. All depth-disabled pairs export identical bytes. On both saved and replacement inputs the visibility pass recovers more of the recess. The directional pass weakens both changes despite its gains in overall relief.

### Method key

| Label | Observations |
| --- | --- |
| legacy, disabled | Original fit, with or without ranges |
| off, four, ring, poles, ten | Saved sheet plus original close fields. Off removes depth. Ring adds four obliques to the main four. Poles adds only the high and low pair. Ten includes both groups. The two frontal observations share a vote. |
| solo, direct | Saved or replacement ten-view sheet alone. Both retain portrait landmarks. The independent close depth is held out. |
| directOff, directFour | Replacement without depth or with the four main cameras only |
| alternative | Replacement sheet plus the same original close fields |
| same, repeat | Orla’s changed depth prompt on the old sheet, or a duplicate request on the replacement |
| wide | Expanded range encoding, tested separately |
| -checked, -bands | Eye clearance after fitting, or a separate experiment correcting local and fine errors |
| -balanced | Additional coupled outline, range and relief fit starting from the checked export |
| -visibility | Independent trial from the checked export adding internal edge motion and cross-camera range weights |
| -chords | Directional relief from depth and normals with a soft constraint on already accurate hits. The command calls this option `--relief`. |
| -reserve | A separate trial of a smooth coverage correction with room for movement near the depth limit |
| -hull | One further broad update on the coverage correction using opposing silhouettes |

## What the camera prompts delivered

Compare the [early prompt](../75-photo-fit/prompt.txt), [unlit template](../../templates/head-unlit.txt) and [still-subject orbit](../../templates/head-orbit.txt). Only the chosen portrait or its documented exposure adjustment conditioned a new turnaround. The [depth](../../templates/head-ray-depth.txt) and [normal](../../templates/head-ray-normal.txt) requests use the visually reviewed sheet alone. No clay guides, Studio or groom jobs entered the study.

* [Orla’s review](orla/capture.md) shows a smaller front landmark discrepancy and clearer nasal lighting with the orbit instructions. Adjacent-view pigment variation increased. The nominal 45° poses still drift, particularly the front obliques.
* [Arun’s review](arun/capture.md) records three blocked trials. None received maps. The replacement uses the previously approved exposure-balanced unlit capture from study 76. The original restricted sheet contributes only its permitted geometric evidence. The viewer substitutes measured depth for its colour.
* The pole pair reveals another 7,042 and 8,339 mm² of crown on the two replacement sets. Just 344 and 414 mm² of that new area also has uncontradicted peer support. Under the jaw the corresponding counts are 39 of 2,755 and 18 of 1,597 mm². See the [Orla](orla/reach.jpg) and [Arun](arun/reach.jpg) surface maps. Visible beard gives evidence for the exterior. Skin beneath it remains inferred.
* The new normal wording improves the number of internally matched tiles within two pixels on both people. Its effect on held-out portrait depth is below 0.1 percentage point. Expanding the range palette improves slope resolution and worsens repeatability. [Paired experiments](experiments.md) include all results.
* The [approved colour sheets](detail.jpg) retain visible fine contrast. At the same estimated surface sites, median adjacent-view correlation in the finest band is only 0.010 and 0.022 on the replacements. A 0.4 mm offset in the same Orla images reduces self-correlation from one to about a third. The [detail study](detail.md) cannot confirm preservation of individual skin marks through the turn.

With the solver fixed, replacing the sheet **does not improve independent portrait agreement**. Orla drops from 54.8% to 41.7% and Arun from 22.9% to 22.7%. These checks compare the same close observations before and after the change. The new sheet’s own scores measure consistency with that sheet. They cannot establish better identity.

## What limits the result

The strongest local failure is visible [before fitting any surface](bounds.md). On the saved sheets, every valid pixel in both profile-tip windows conflicts with the front depth, 31,293 for Orla and 13,945 for Arun. The test allows the full tolerance on **both** maps. It assumes the recovered poses and calibration, with no unresolved spikes between pixels. On Orla’s left the smallest gap is 9.68 mm. A separate [ordering test](bounds.md#could-another-depth-scale-fix-the-profile) allows a different mapping from every profile code to depth. At a single code the front depth requires at least 43.36 mm and the rear oblique outline permits at most 24.10 mm. Errors in pose, front calibration or input identity can all contribute.

![One profile ray and its allowed locations in the frontal image](orla/saved-bounds.jpg)

The [silhouette test](cells.md) asks how much of that conflict survives without using depth from any other camera. At every measured profile-tip pixel there is some position along the ray that would fit the other outlines. Constraining the position to its own depth interval rules out 25,781 of 31,293 pixels on Orla and all 13,945 on Arun. Most of the evidence comes from the obliques. The test also checks the actual exported points. On Orla’s replacement front, 411,225 points meet their own depth tolerance but fall outside at least one other relaxed outline. Joint agreement drops from 69.34% to 55.70%. Compare the [Orla](orla/ray-check.jpg) and [Arun](arun/ray-check.jpg) command previews.

![Orla’s profile-tip measurements as the obliques and poles enter](orla/cells.jpg)

Two cautions matter here. First, an apparent shape conflict can come from framing. In a separate [convex outline check](outline-test.md), extending the bottom of the neck removes 1,719,136 apparent impossibilities on Arun’s saved set. Second, [estimating depth scale from oblique silhouettes](scale.md) succeeds on a known head but improves held-out perpendicular agreement in only two of 16 real comparisons. The original, fixed calibrations remain in force.

I also [repeated all four fits](confidence.md) after removing direct range pressure on the 15,233,304 measured rays whose intervals conflict with another outline despite a possible free position. The original evaluation still counts every one. Joint agreement improves in 13 of 16 main views, but only two improve on depth alone. Across all cameras the exports lose 48,647 covered rays and gain 22,760. Local agreement on Arun’s rear crown falls from 69.62% to 43.06%. This trial stays out of the ordinary solver.

At one [left-profile pixel](orla/intervals.jpg) two depth requests on the same Orla sheet give 41.68 and 32.04 mm. Their ±2.896 mm intervals are disjoint. This happens at 3,245,815 of 31,230,017 common pixels. The [repeat and silhouette tests](experiments.md) separate contradiction under fixed calibration from uncertainty in calibration itself. Even allowing any single distance per code in the repeat leaves at least 976,976 incompatible with the fixed first map. These bounds concern the joint evidence. They do not identify which map is more accurate.

On [known geometry](controls.md), the bounded range solver recovers every valid pixel on each main camera and a withheld view, including the 2,756-site MakeHuman test. The photographic shape prior leaves measurable residuals on the same clean input. The [full-body test](control/body.jpg) uses metres, overlapping limbs, an oblique-only patch and a high-resolution head camera in one coordinate system. The rig checks cover rest and head motion. No facial performance or finished full body is claimed.

One [nine-pixel example](control/scan-witness.jpg) isolates a separate solver error on the known head. Adding a whole-pixel correction for a changing first hit causes 395 failures. At one pixel two projected folds lie a fraction of a detector cell apart and the wrong sheet is 12.71 mm behind. Moving the [projected edge](../../pipeline/depth/scanline.py) by the fractional distance recovers all 527,697 main and 132,366 withheld samples. On the photographs the change improves only eight of 16 depth scores. The [full comparison](crossings.md) also tests the two changes separately.

The [submission ledger](attempts.json) records nine prior and fifteen new requests, including failures. At [the provider’s published token rates](https://ai.google.dev/gemini-api/docs/pricing#gemini-nano-banana-3) the new requests cost an estimated US$6.23 and the combined estimate is US$9.65. These are usage estimates. The API did not report the account’s remaining credit balance. Billing settings and publication checks are unchanged. All new builds remain private experiments.

## Verification

The [glTF validator](checks/revalidation.txt) checked 232 files with zero errors and warnings. These include the [first 60 depth edit pairs](checks/edited-report.txt), [four coverage pairs](checks/reserve-edits.txt), [four opposing-outline pairs](hull.md#controlled-feature-recovery), [first-stage ablations](stages.md), [signed section tests](section-response.md) and [range-weight trials](confidence.md). The [browser checks](checks/browser.txt) opened 72 builds and compared 42 camera projections. Across 46 checked viewer experiments, eight signed edits and four range-weight trials the [delivery checks](checks/assets.txt) covered 638 poses and 290 swept motion arcs.

The [native replay](checks/rendered.txt) covers 958 original, 263 additional, 88 first-stage and 44 range-weight camera scores from exported geometry. It checks 832,598,701 valid samples in 294 archived arrays. The [joint outline checks](checks/cells-export.txt) independently reproject actual GLB points into the remaining cameras. None of the real fits passed every depth and relief test. The regression logs cover the [Python suite](checks/python.txt) and [JavaScript suite](checks/javascript.txt).

The [reproduction guide](reproduction.md) includes the command for a new portrait, the exact offline replays and their logs. A [third portrait](checks/third.txt) with no character record reached the standard landmark, recipe and template checks without a capture. It has no new maps or sculpt.
