# A camera map for a ten-view head capture

**Status** · Both portrait swaps are previews. Arun is blocked on lighting and edge contacts. Orla is blocked on panels 1, 5, 9 and 10. The sphere trial is blocked on 2 and 8. Both written swaps remain at **inspect**. Each used one 8K colour generation. No retries, depth or normal requests were sent. The viewer still uses the study 70 mesh.

## Arun with the same generic camera guide

[Ten views](portrait-swap/arun/preview.jpg) · [Front comparison](portrait-swap/arun/comparison.jpg) · [Reusable prompt](portrait-transfer-prompt.txt) · [Checks](portrait-swap/arun/review.json) · [Angles](portrait-swap/arun/angles.json) · [Measurements](portrait-swap/arun/comparison.json)

The inputs were the verified bare-scalp portrait and the same stock HM08 sheet as Orla. The new prompt takes skin, eye colour and any facial hair from the portrait. The previous prompt remains available for exact replay of the original request. A new subject can run without any prior written swaps.

Arun retained the brow line, relaxed smile and grey hairs in the beard. Across 15 frontal landmarks the mean offset was 0.80% of eye-to-chin height. Beard volume obscures the chin, so neither the frontal measurements nor the outline comparison establishes jaw anatomy.

Template estimates are +39.27°, −44.94°, +23.86° and −21.43° for panels 2, 8, 9 and 10. Mean absolute error is 5.13° across those four turns. The second estimator gives 14.16°. Panels 3–7 lack reliable numeric estimates. Panel 1 failed the nasal and side lighting checks and panels 4–9 failed scalp lighting. The shoulders touch the sides of panels 1, 5, 6, 9 and 10 in the bottom 10% of each crop. All crowns are intact.

Offline replay of the cached sheet returns a nonzero status on those flags. Run the independent comparison commands separately. The camera and capture lighting suites passed 29 tests.

~~~sh
export THRUM_OFFLINE=1 OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR="$PWD/.cache/mpl"
.venv/bin/python proof/71-cameras/trial.py arun --portrait-swap
.venv/bin/python proof/71-cameras/portrait_review.py arun
.venv/bin/python proof/71-cameras/clay_outlines.py arun --portrait-swap
~~~

## Two-image swap and shorter written swap

[Two-image prompt](portrait-swap-prompt.txt) · [Preview](portrait-swap/orla/preview.jpg) · [Angles](portrait-swap/orla/angles.json) · [Checks](portrait-swap/orla/review.json) · [Measurements](portrait-swap/orla/comparison.json)

![Source portrait, short written swap and two-image swap](portrait-swap/orla/comparison.jpg)

Both used the same generic clay JPEG. The two-image run gave the verified front PNG first, then the clay grid. Compared with the [short written prompt](short-swap-prompt.txt), the two-image result brings back the dark eyebrows, freckles and lip contour, though the freckles look heavier. After eye centring and uniform eye-to-chin scaling, mean distance to the source across 15 front landmarks dropped from 1.80% to 0.89% of eye-to-chin height. This describes frontal proportions only. The profile edges still differ from the generic guide by about 9 pixels in both runs after aligning the upper cranium. Visible shoulders distort whole-bust overlap.

| Trial | Nose left | Nose right | Above | Below | Mean template error |
| --- | ---: | ---: | ---: | ---: | ---: |
| Long written swap | +43.6° | −44.1° | +25.8° | −28.0° | 2.13° |
| [Short written swap](short-swap/orla/preview.jpg) | +45.6° | −45.6° | +29.0° | −25.8° | 1.59° |
| Two-image swap | +39.5° | −39.1° | +25.5° | −27.6° | 4.58° |

These are estimated turns. The second estimator gives 13.37° mean error for the two-image sheet. No reliable angle is available for panels 3–7. The side contacts in the blocked panels are shoulders in the bottom 9% of each crop. No crown touches the top edge. The checks remain unchanged. The two focused suites passed 28 tests.

Offline replay requires both originals and receipts plus earlier controls. The portrait trial exits 1 on its edge flags. Run the comparisons separately.

~~~sh
export THRUM_OFFLINE=1 OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR="$PWD/.cache/mpl"
.venv/bin/python proof/71-cameras/trial.py orla --description proof/71-cameras/short-swap-prompt.txt --short-swap
.venv/bin/python proof/71-cameras/generic_review.py orla --short-swap
.venv/bin/python proof/71-cameras/trial.py orla --portrait-swap
.venv/bin/python proof/71-cameras/portrait_review.py orla
.venv/bin/python proof/71-cameras/clay_outlines.py orla --portrait-swap
~~~

## Orientation spheres and a written character swap

[Sphere guide](spheres.png) · [Sphere prompt](sphere-prompt.txt) · [Preview](sphere-control/orla/preview.jpg) · [Comparison](sphere-control/orla/comparison.jpg) · [Angles](sphere-control/orla/angles.json) · [Checks](sphere-control/orla/review.json) · [Projection cues](sphere-control/orla/projection.json)

The sphere run changed only the camera paragraph of the earlier written prompt. Projected marker centres agreed to 0.1 pixel, but estimated rotations were +33.0°, −35.5°, +18.7° and −22.9°. Normalised pupil spans of 0.840 and 0.802 also suggest shallow turns. The ear edge was unreliable under changes in smoothing, so there is no secondary elevation check. The output has visible cropped hair and shoulders. Both obliques failed the scalp lighting screen and panel 2 also failed azimuth.

[Swap prompt](swap-prompt.txt) · [Generic input](generic/target.jpg) · [Preview](swap-control/orla/preview.jpg) · [Comparison](swap-control/orla/comparison.jpg) · [Angles](swap-control/orla/angles.json) · [Outlines](swap-control/orla/outlines.jpg) · [Measurements](swap-control/orla/comparison.json)

The swap used the same generic JPEG with a rewritten prompt and no identity photograph. This adapted [Google’s targeted edit guidance](https://aistudio.google.com/docs/image-generation#2-inpainting-semantic-masking). The [full-person swap example](https://blog.laozhang.ai/en/posts/nano-banana-pro-person-swap-prompt) uses a second image for identity. This run cannot test that method or isolate any single wording change.

All ten passed the lighting and clipping screens. Template estimates were +43.6°, −44.1°, +25.8° and −28.0° with mean absolute error 2.13° versus 1.66° previously. The second estimator gives 8.99°. Both profiles averaged 94.3% overlap with stock clay versus 98.1% previously. A separate check aligns each profile at the crown using upper skull widths and centres from 7–40% of bust height. The mean horizontal distance from the facing edge over 45–83% of bust height increased from 2.8 to 7.7 pixels on a 374-pixel-tall stock reference. The latter check omits the neck and responds to pose and alignment as well as anatomy. A single pair cannot establish independent identity.

Offline replay requires the cached sheets and receipts. The sphere trial exits 1 on the recorded flags. Run the independent comparison commands separately. The focused camera and capture lighting suites passed 28 tests.

~~~sh
export THRUM_OFFLINE=1 OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR="$PWD/.cache/mpl"
.venv/bin/python proof/71-cameras/trial.py orla --description proof/71-cameras/description-prompt.txt --spheres
.venv/bin/python proof/71-cameras/sphere_review.py orla
.venv/bin/python proof/71-cameras/trial.py orla --description proof/71-cameras/swap-prompt.txt --swap
.venv/bin/python proof/71-cameras/clay_outlines.py orla --swap
.venv/bin/python proof/71-cameras/generic_review.py orla --swap
~~~

## Generic MakeHuman control

[Unchanged prompt](description-prompt.txt) · [Stock HM08 guide](generic/target.jpg) · [New sheet](generic-control/orla/preview.jpg) · [Camera checks](generic-control/orla/angles.json) · [Capture checks](generic-control/orla/review.json) · [Outlines](generic-control/orla/outlines.jpg) · [Measurements](generic-control/orla/comparison.json)

![Fitted and generic guides with their respective generated results](generic-control/orla/comparison.jpg)

The two receipts match on the exact prompt, model, configuration and output dimensions (12,244 × 5,248). Each sent a single JPEG with the same ten requested orientations. The stock guide uses the unmodified HM08 base with blank eyes. Each guide frames its own widest extent, a difference of under 1% in magnification.

The generated profiles follow whichever guide was supplied. Each comparison uses one translation and scale from the front and applies it to all ten views. The table gives mean silhouette intersection over union across both profiles including the neck.

| Output | Against fitted clay | Against stock clay |
| --- | ---: | ---: |
| Previous, fitted guide | 98.9% | 85.8% |
| New, stock guide | 85.1% | 98.1% |

The new face has a narrower jaw and smaller mouth relative to head height. All six measured front proportions moved toward the generic head. For example, outer eye span as a fraction of crown-to-chin height went from 42.1% to 38.5%, close to the guides' 42.2% and 38.5%. These are 2D landmark estimates. The low view again omits the clay neck cap (85.8% overlap). The other nine overlap the generic guide by 97.0–98.1%.

The template estimates +46.11°, −46.26°, +28.18° and −27.55° for panels 2, 8, 9 and 10. Mean absolute error fell from 2.98° to 1.66°, but the low view worsened from 1.92° to 2.45° error. The second estimator gives 8.22° mean error. Front elevation, panel 2 and panel 9 remain uncertain. Panels 3–7 have no reliable numeric angle. All ten passed the lighting, head count and clipping screens.

This single pair supports using a clay sheet to retain an established head shape. A shared generic guide risks carrying the same anatomy into different characters. It cannot independently validate the geometry. The effect across other people and random generations is untested.

Offline replay requires both cached written-identity sheets and receipts.

~~~sh
export THRUM_OFFLINE=1 OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR="$PWD/.cache/mpl"
.venv/bin/python proof/71-cameras/trial.py orla --description proof/71-cameras/description-prompt.txt --generic-clay
.venv/bin/python proof/71-cameras/clay_outlines.py orla --generic-clay
.venv/bin/python proof/71-cameras/generic_review.py orla
~~~

## Written identity with the clay camera sheet

[Prompt](description-prompt.txt) · [Sole image input](orla/target.jpg) · [Ten-view preview](description/orla/preview.jpg) · [Capture checks](description/orla/review.json) · [Angles](description/orla/angles.json) · [Front measurements](description/orla/comparison.json) · [Projection cues](description/orla/projection.json)

![Clay input, previous portrait trial and written identity trial](description/orla/comparison.jpg)

The new request omitted the photograph and asked for an original face using only the camera directions from the clay. The receipt confirms the only image was the same target JPEG. The 12,244 × 5,248 result shows lighter freckles, softer brows, darker scalp stubble and more shading below the jaw. All ten cells passed the automated lighting, count and clipping checks.

| Rotation | Target | Photo + clay | Description + clay |
| --- | ---: | ---: | ---: |
| Nose left | +45° | +42.13° | +43.61° |
| Nose right | −45° | −42.03° | −43.14° |
| From above | +30° | +23.31° | +23.27° |
| From below | −30° | −27.47° | −28.08° |

Mean absolute template error over the four rotations fell from 3.77° to 2.98°. The overhead estimate moved 0.04° farther from target. The detector gave 11.07° mean error. Front elevation, both diagonal turns and the high view are uncertain, and panels 3–7 need visual judgement.

![Fixed-scale comparison of the ten generated silhouettes with the clay](description/orla/outlines.jpg)

The [silhouette overlap](description/orla/outlines.json) is 98.8–99.1% for panels 1–9 after one front alignment. The underside of the neck cap again accounts for most of the difference in panel 10 (84.5%). Across six frontal landmark distances the largest difference from the clay is about 1.8% of crown-to-chin height, at the jaw. These are 2D estimates subject to detector error, especially on blank clay eyes.

**Interpretation** · The prompt preserved the turns but gave little evidence of independent shape. The clay was already fitted to Orla and the prompt describes her, so this cannot isolate the cause. A useful control would keep the description and cameras fixed while changing only the guide anatomy. Avoid treating the resulting silhouette as independent validation of its source mesh.

Offline replay requires the cached sheet and receipt for both clay trials.

~~~sh
export THRUM_OFFLINE=1 OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR="$PWD/.cache/mpl"
.venv/bin/python proof/71-cameras/trial.py orla --description proof/71-cameras/description-prompt.txt
.venv/bin/python proof/71-cameras/clay_outlines.py orla --description
.venv/bin/python proof/71-cameras/description_review.py orla
~~~

## Clay pose trial

[Input poses](orla/target.jpg) · [Prompt](clay-prompt.txt) · [New sheet preview](clay-camera/orla/preview.jpg) · [Capture checks](clay-camera/orla/review.json) · [Angles](clay-camera/orla/angles.json) · [Errors](clay-camera/orla/comparison.json) · [Projection cues](clay-camera/orla/projection.json)

![Three colour trials and the target views](clay-camera/orla/comparison.jpg)

The original front PNG and the ten-view JPEG from the study 70 clay head were the only image inputs. The 12,244 × 5,248 output has one head per cell, correct order, white margins, both profiles facing the expected way and no lighting flags. Some shading remains around the eyes and beneath the nose. Green eyes and a closed mouth carry through, but the freckles look stronger and the jaw squarer than in the source front. The smaller framing reduces the front pupil span from 589 to 493 pixels.

| Rotation | Target | Flat | Diagram | Clay poses |
| --- | ---: | ---: | ---: | ---: |
| Nose left | +45° | +35.19° | +35.78° | +42.13° |
| Nose right | −45° | −32.68° | −35.83° | −42.03° |
| From above | +30° | +7.95° | +14.68° | +23.31° |
| From below | −30° | −19.36° | −24.57° | −27.47° |
| Mean absolute error | | 13.71° | 9.79° | 3.77° |

These are template estimates relative to each sheet's front. The second estimator improved on average from 16.21° to 12.04° but worsened slightly for the low camera (8.81° to 8.86° error). Both estimators share landmarks. Their disagreement leaves the four rotations uncertain. The overhead view is particularly interesting. The upper ear shift relative to the eyes is 0.792 pupil spans against a target of 0.810, up from 0.441. It looks closer than the pose estimate suggests. Panels 3–7 remain visual checks only.

![Input clay contours on the generated views](clay-camera/orla/outlines.jpg)

[Outline measurements](clay-camera/orla/outlines.json) use a single scale and translation determined by the front in a regular 5 × 2 grid. Panels 1–9 overlap the input by 97.9–98.7% (intersection over union). Panel 10 scores 84.2% because the photograph omits the underside of the clay neck cap. Exclude that cut surface from texture projection.

**Use** · This is promising for matching colour to an existing mesh. The silhouettes closely reproduce the geometry supplied to the model. Using those same outlines to validate or correct that mesh would be circular. Keep independent photographs for shape and likeness checks. The prompt changed too, and this trial covers just one person.

## Guided Orla trial

[Ten-view preview](guided/orla/preview.jpg) · [Capture checks](guided/orla/review.json) · [Angle estimates](guided/orla/angles.json) · [Errors](guided/orla/comparison.json) · [Image measurements](guided/orla/projection.json)

![Previous and guided colour captures above clay renders at the requested angles](guided/orla/comparison.jpg)

| Panel | Target | Previous estimate | Guided estimate | Decision |
| --- | ---: | ---: | ---: | --- |
| 2 · nose left | +45° | +35.19° | +35.78° | Inspect |
| 8 · nose right | −45° | −32.68° | −35.83° | Inspect |
| 9 · above | +30° | +7.95° | +14.68° | Flag |
| 10 · below | −30° | −19.36° | −24.57° | Inspect |

Across these four primary rotations relative to each sheet's front, mean absolute error fell from 13.7° to 9.8° using the template and from 19.8° to 16.2° using the detector. Panel 2 changed by less than the measurement uncertainty. Ear height relative to the eyes also moved toward the clay targets in both vertical views. Both trials used the same front capture. Wording changed along with the guide, so this comparison cannot isolate the guide's contribution.

All ten heads are present in order with intact crowns and no visible annotations. All passed the lighting screen, though some shading remains under the nose. The second row reaches the bottom edge at the neck or shoulders. Both profiles point the expected way. Eyelashes remain visible in both rear three-quarter views. Exact angles for panels 3–7 remain unverified.

[Camera map](guide.png) · [Guided prompt](prompt.txt) · [Text camera control](text-camera.txt) · [Camera matrices](cameras.json) · [Live clay viewer](http://127.0.0.1:5199/) · [Clay fit](../70-clay/README.md)

![Overhead and side diagrams for the same ten cameras](guide.png)

## What changed after checking the drawing

The [first version](first/guide.png) used two separately drawn heads. The camera angles were consistent with the labels, but the circles had radii of about 350 and 466 pixels, and the eye in the side sketch was above the forward line. The [first comparison](first/comparison.jpg) also varied the framing and dropped the signs on rotations.

The revised guide projects one neutral MakeHuman head and both pupil markers into two orthographic planes. Both use the same scale, the same pivot at mean pupil height and the same radius. The red ray shows the direction the person faces. The teal arrowheads point toward the head. As in the renderer, the relevant quantities are orientation and orthographic magnification. The diagram does not specify a physical lens or distance.

The [pixel check](../../pipeline/turnaround/verify.py) identifies the numbered discs, white aim rings, visible tick marks and gold eye markers from the exported PNG. Across the 11 markers the measured radii span 0.034 pixels around a radius of 465 pixels. The two projections agree on pupil depth to 0.22 pixels. The largest measured angular discrepancy among the markers and visible ticks is about 0.01°. The [measurements](diagram-audit.json) include both diagrams. These are raster checks on a locally drawn graphic, with no implication of similar precision on a generated photograph.

The [viewer](http://127.0.0.1:5199/) uses the marker centres read from the final image. Select **Camera map**, then a numbered circle. It returns the head to rest and switches to that camera. Both markers numbered 1 open the same front view. All 11 controls were exercised on each rig.

## How to use the anchor

1. Draw the protractor locally from [one camera specification](../../pipeline/turnaround/rig.py). The red ray points through the nose. Its origin lies at pupil height halfway between the ears. A head crop has no floor, so the overhead diagram shows azimuth and the side diagram shows elevation. Each tick spans 15°.
2. Supply the verified bare-head front capture as image 1 and the diagram as image 2 in a single request. Keep the person still, with a neutral expression and gaze fixed relative to the skull. The second image controls camera layout only. Ask for one 8K, 21∶9, unlit diffuse-colour sheet with ten clean views and no annotations. This avoids generating an intermediate marked portrait and reusing its artifacts.
3. Review the sheet against the targets before spending on maps. Inspect all rear views, profile direction, apparent scale, clipping, roll, lighting, guide leakage and changes in anatomy or expression. Save the original output and receipt. The source of a depth or normal sheet should be the accepted clean colour sheet only.

Google describes [visual annotations](https://cloud.google.com/blog/products/ai-machine-learning/ultimate-prompting-guide-for-nano-banana) and [multiple image inputs](https://aistudio.google.com/docs/image-generation#use-14-images). These features support giving the model instructions visually. They provide no assurance of a calibrated camera.

Viewed from the front, +X points to picture right, +Y up, +Z through the nose. For azimuth `a` and elevation `e`, the target-to-camera unit vector is `(sin(a) cos(e), sin(e), cos(a) cos(e))`. The cameras aim back at the fixed origin with zero roll. The eight horizontal cameras advance from 0° through 315° in 45° steps. At 90° the nose points left on screen. Cameras 9 and 10 are at azimuth 0° and elevations +30° and −30°, half the radius above and below eye level. Use **Camera map**, **Above** and **Below** in the viewer to inspect these orientations on the resting rig.

## Previous flat sheet

![Orla's four saved views beside the same clay head at estimated and requested angles](orla/comparison.jpg)

The first column is the saved sheet. The middle and right columns show the same clay mesh with fixed light, scale and aim point. Only the indicated axis changes. The middle uses the template estimate relative to the front, with other rotations set to zero. The right uses the requested rotation. The photo panels use the recorded registration for translation and uniform scale only. The guided request used the verified front capture and the diagram.

| Panel | Intended rotation | Template estimate | Detector estimate | Camera decision |
| --- | ---: | ---: | ---: | --- |
| 2 · nose left | +45° | +35.19° | +26.26° | Inspect |
| 8 · nose right | −45° | −32.68° | −22.67° | Flag |
| 9 · above | +30° | +7.95° | +4.94° | Flag |
| 10 · below | −30° | −19.36° | −16.75° | Inspect |

Both estimates suggest the [saved flat sheet](orla/flat.json) undershot all four angles. The [first lighting trial](orla/original.json) shows the same tendency and also has lighting flags. The large gap in the top-down view matters for crown reconstruction. The [clay study](../70-clay/README.md) solves cameras against actual observations and uses pose priors. Its fitting cameras can differ from these separate screening estimates.

### A second check using image distances

[Orla measurements](orla/projection.json) · [Arun controls](arun/projection.json) · [Projection check](projection_check.py)

The diagnostic renders six small markers on opposite world axes and recovers the camera basis from their pixel centres. The largest angular difference across ten local projections was 0.0082°. Then it compares visible image distances with those expected from the requested clay poses. It uses two detected pupil positions in each colour image, without reading either rotation estimate. It shares the landmark detector with the earlier method.

| Image distance | Orla flat sheet | Orla clay at target | Arun clay at target |
| --- | ---: | ---: | ---: |
| Nose left · relative pupil span | 0.842 | 0.714 | 0.722 |
| Nose right · relative pupil span | 0.861 | 0.700 | 0.692 |
| Above · change in eye height against ears | +0.167 | +0.810 | +0.774 |
| Below · change in eye height against ears | −0.417 | −0.799 | −0.774 |

For level obliques, divide horizontal pupil separation by the vertical crown-to-eye distance, then divide by the frontal value. An ideal 45° orthographic turn of two coplanar pupils gives about 0.707. Both saved views show less foreshortening. For elevation, measure from the upper ear steps on the outline to the eye line in units of the pupil span. Subtract the frontal gap. Positive means the eyes moved down in the picture. The saved views show much less displacement, especially from above.

The same pattern appears in the first lighting trial. Changing the white-background threshold and the smoothing width left the flat-sheet overhead shift between 0.167 and 0.169. Eye movement, perspective, generated changes to anatomy and misplaced ears can bias these ratios. This check is for clear, bare-headed captures with visible ears. It supports the direction of the discrepancy and cannot recover a unique true camera angle.

## What the check can establish

The [checker](../../pipeline/turnaround/check.py) reads the verified sheet pixels. One estimate uses the face detector's transformation. A second fits an unrestricted weak-perspective rotation, translation and uniform scale to 17 facial anchors on a frontal HM08 fit. Both depend on the same landmark detector. Their errors can be correlated. There is no request-angle prior in the second estimator.

The provisional 7.5° tolerance is one quarter of the smallest planned view separation. Compare each axis separately using circular differences. For the front, check absolute orientation. For the four near-frontal views, check rotations relative to that front. A local sensitivity estimate propagates the per-coordinate reprojection residual through the rotation and scale fit in both frames. This describes the effect of landmark jitter. Bias from the template, perspective or expression can exceed it.

- Flag an axis when both estimates miss on the same side and the template estimate still misses after allowing for sensitivity. Inspect uncertain boundaries, missing measurements and disagreement. A flag stops the trial for review. There is no automatic paid reroll.
- Views 3–7 always need visual review. The checker can catch an obviously reversed profile by silhouette. It cannot certify 90°, 135° or a straight back. No view inherits its numeric target as a measurement.
- Keep the existing head count, clipping and lighting checks. A cropped neck base goes to inspection separately from a cut crown. A clear angle alone never authorises maps or publication.

### Known cameras and deliberate errors

[Orla targets](orla/target.jpg) · [Arun targets](arun/target.jpg) · [Orla estimates](orla/reference.json) · [Arun estimates](arun/reference.json)

On exact 45° renders, the detector alone reported 28.22–30.99° in magnitude. The template's largest primary-axis error across the eight non-frontal measurable controls was 5.34°. These are two related template heads with blank clay eyes. Performance on generated photographs is unknown.

We varied the primary angle in both directions. The original decision used the two point estimates. On 72 development renders it rejected four acceptable views and cleared one excessive tilt. The sensitivity check was developed using these cases. We then retained that rule for a separate 56-render check with a 3° secondary rotation, light from the opposite side, 400 instead of 480 pixels, and offsets in 6° instead of 5° steps. These hold out poses and lighting on the same two heads.

| Local check | Actual primary angle | Flag | Inspect | Clear |
| --- | --- | ---: | ---: | ---: |
| Development | Too shallow | 21 | 3 | 0 |
| Development | Within tolerance | 0 | 22 | 2 |
| Development | Too steep | 2 | 22 | 0 |
| Mixed holdout | Too shallow | 15 | 1 | 0 |
| Mixed holdout | Within tolerance | 2 | 21 | 1 |
| Mixed holdout | Too steep | 1 | 15 | 0 |

**Limit** · Most cases still need inspection. The mixed check wrongly flagged Orla at +3° azimuth and +24° elevation and Arun at +39° azimuth and +3° elevation. The checker is more sensitive to shallow turns than excessive ones. These results support triage only. See [Orla development](orla/sweep.json), [Arun development](arun/sweep.json), [Orla holdout](orla/mixed.json) and [Arun holdout](arun/mixed.json).

## Reproduce locally

From the repository root with saved study 68 inputs, the local landmark model and both study 70 GLBs available, run the following. All commands below are offline.

~~~sh
export THRUM_OFFLINE=1 OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR="$PWD/.cache/mpl"
.venv/bin/python proof/71-cameras/trial.py --prepare
.venv/bin/python proof/71-cameras/trial.py orla --text-camera
.venv/bin/python proof/71-cameras/trial.py orla --check-saved
.venv/bin/python proof/71-cameras/reference.py orla arun
.venv/bin/python proof/71-cameras/projection_check.py orla arun
.venv/bin/python proof/71-cameras/sweep.py orla arun
.venv/bin/python proof/71-cameras/sweep.py orla arun --holdout
.venv/bin/python proof/71-cameras/compare.py orla
.venv/bin/python -m unittest tests/test_turnaround_camera.py
~~~

The default trial prints a plan or reviews an exact cached match. `--text-camera` keeps the same front input and geometric instructions while omitting the diagram. Only an explicitly authorised online invocation with `--one-paid-sheet` can submit one missing colour request. The transport records both input hashes for a guided trial, refuses mismatched cached requests, and has no retry loop. Guided and text trials have separate folders. Neither touches studies 68 or 69. The older map script remains pinned to its original source.

For the guided comparison, also retain the local original and receipt under `guided/orla/`. With the offline environment above, run these separately. The first command writes the review and exits 1 because panel 9 is flagged. The second generates the comparison from saved inputs.

~~~sh
.venv/bin/python proof/71-cameras/trial.py orla
.venv/bin/python proof/71-cameras/guided_comparison.py orla
~~~

For the clay trial retain the original and receipt under `clay-camera/orla/`, plus the exact input `orla/target.jpg`. With the same offline environment, replay the measurements as follows.

~~~sh
.venv/bin/python proof/71-cameras/trial.py orla --clay-camera
.venv/bin/python proof/71-cameras/guided_comparison.py orla --clay-camera
.venv/bin/python proof/71-cameras/clay_outlines.py orla
.venv/bin/python -m unittest tests/test_turnaround_camera.py tests/test_capture_light.py
~~~

The two focused suites passed all 26 tests. The upload test checks that the PNG front and JPEG pose sheet keep their correct media types and exact bytes. Keep map generation separate until the colour transfer has been checked against the front.
