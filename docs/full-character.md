# Designing a whole character

This is the humanoid capture design for the [shared sculpting pipeline](sculpt-pipeline.md). Human proportions, landmark definitions, camera recipes and rig constraints belong here. The reconstruction scripts should accept other scales, views and surface boundaries. Use approved inputs for offline replay and justify each new generated observation against a cheaper comparison.

**Proposed workflow · first turnaround and head fitting studies complete.** Start by choosing the person we want to see in a wide shot and in close dialogue. Build one moving character from evidence at several scales. The current [portrait workflow](photographic.md) remains available for comparison. No capture service, sculpting tool or mesh is a requirement of this design.

The [five-head experiment without Studio](../proof/66-template-fit/README.md) supports testing a direct fit to MakeHuman using the [body turnaround studies](../proof/65-body-study/README.md). A side silhouette provided the strongest constraint on facial projection. Test the same idea on the torso with an independent oblique view before committing to a capture recipe. The body studies have no dense body fields yet.

**Design for open distribution.** Follow the [open character release plan](provenance.md#open-character-releases) from casting through export. Track the rights to redistribute the actual editable character separately from permission to run the tools. Paid generation and custom-licensed tools are acceptable when the intended use is permitted and the finished character can be released openly.

In the [first review shot](playable-character.md#the-shot-that-decides-whether-this-works), the character rises from a chair, walks and speaks as the camera moves into a facial close-up. A jacket comes on and the action repeats. This exposes proportion, skin continuity, shoulder motion, collar contact, hair and facial performance in one sequence. Keep fixed cameras alongside it for diagnosis.

## 1. Cast the whole person

Choose two things together before spending on coverage.

- **Identity.** A native-resolution portrait with a relaxed expression and a readable hairline, plus a short description of the features to retain. Keep the approved original even when the performance calls for a different expression.
- **Physical design.** Height or an explicit scale assumption, frame, limb and torso proportions, muscle and fat distribution, stance, hands and silhouette. Start with an approved body reference, measurements or a designed preset. For a portrait alone, show several plausible silhouette choices under the same head. Save the choice as art direction. A batch can specify the preset or a seeded range in advance.

Render the proposed proportions as a simple posed figure. Review the portrait beside front and side full-length concepts and a shoulder-up view at matching scale. Check how big the head feels, how the neck carries it and how the person stands. Save the accepted pair, body settings and characteristic asymmetries. Clothing, grooming and desired performance are separate choices. Record whether each detail was supplied, chosen, generated or inferred.

**Resolve contradictions here.** If the customer specified height, keep it fixed. If a body image depicts another face, use only its pose and silhouette. If the portrait is expressive, preserve it as the likeness reference and record the relaxed pose as an interpretation. When the evidence does not settle a hidden dimension, retain the recipe default with its uncertainty.

## 2. Design overlapping turnarounds

![Three camera scales on the same saved character](images/capture-scales.jpg)

*Framing calculation using Mara's existing dressed mesh. Green boxes mark the next camera. At 2,048 pixels vertically, a 216.4 mm crown-to-chin extent occupies about 231, 672 or 1,641 pixels for vertical spans of 1.92, 0.66 and 0.27 m. The panels display simplified geometry. The suit and collar obscure anatomy that the actual fitting views should show.*

A close camera supplies about seven times the linear sampling on this head. Cropping a wide image cannot recover the missing information. Use a separate source frame for each view. Assemble contact sheets afterwards for review. Adjust the frame to the individual, including hair and hand clearance.

| Capture | Proposed views | Evidence to use | Keep out of the fit |
| --- | --- | --- | --- |
| Full length | Front, back, both true profiles. Reserve a front three-quarter view. | Stature ratios, shoulder and hip widths, torso depth, elbow, knee, wrist and ankle heights, foot placement. | Tiny facial features, finger detail, padding and folds. |
| Head and shoulders | Front, both profiles, back. Include crown, both shoulder ends where visible, collarbones, upper sternum and nape. | Relative head size, jaw to throat, neck angle, ear height, trapezius, skin continuity. | Hair volume as skull shape and outfit edges as anatomy. |
| Neutral head | Front, both profiles, both front obliques, back. Reserve a different oblique. | Eyes, jaw, lips, ears, skull, local skin detail and asymmetry. | Absolute stature and shoulder width. |
| Face in motion | Blink, soft smile, tooth-bearing smile, open jaw, rounded and spread vowels. Add side and detail views for unresolved contacts. | Lid travel, lip return, teeth exposure, jaw path, expression character. | Expression displacement as neutral shape. Hidden teeth and tongue remain inferred. |
| Groom | Styled front, sides, back and crown. Compare with clear scalp and ears in structural views. | Hairline, root direction, part, silhouette, thickness, beard limits and nape. | Hair shadows as skin pigment. |
| Extremities and garments | Palm, back of hand, side, feet and shoe contact where needed. Garment front, side, back and construction detail separately. | Local shape, nails, grip, footwear, ease and fabric. | Clothing volume as the underlying body. |

This table lists questions and candidate views. Stop requesting images when existing evidence answers them. The initial experiment below needs only a subset.

### One shared camera setup

1. Put the provisional figure in metres, feet on the floor, relaxed symmetric A-pose, arms clear of ribs, fingers separated, knees unlocked, head level. Keep the chosen natural stance for performance. Use a smooth opaque matte modelling shell from upper chest to mid-thigh, visible neck, bare feet and hair clear of shoulder landmarks.
2. Generate deterministic front, side, rear and oblique guide renders with silhouettes, joints, depth and region masks. Use one world frame and record camera distance, orientation, sensor or orthographic span, crop, pose version and anatomical side. Start with near-orthographic guides. For perspective, crop the same projection or preserve the optical centre and change focal length. Never assume a generated view obeyed the camera.
3. At matching angles project common landmarks from this single figure. The wide and shoulder images share crown, chin and shoulder endpoints. The shoulder and face images share eyes, ears, jaw and throat. The rear closes the loop at the nape. Estimate actual camera and pose per returned image. Use only visible points and reserve some for checking the alignment.
4. Use the guide renders locally for calibration. Describe the approved character, pose and viewpoint in text when requesting a missing image. Check whether each new view belongs to the same person before using it. Never silently average different identities.

### First prompt experiments

Generate the character sheet from text alone. Freeze the selected sheet. For map extraction, supply the relevant panel as the pixel grid for analysis. Never feed an extracted map back into casting. Keep the casting image, structural views, diffuse colour and material detail as distinct deliverables. Keep a sculpt or generated field only if it improves a held view over the guide alone.

**Shared instruction for one structural frame**

> Show the adult described in the character brief. Match the specified pose, framing and direction. Keep their characteristic proportions and asymmetries. Return one view on a plain neutral background. Use broad even fill, restrained shading and no directional cast shadows. Preserve real skin texture. No beauty retouching, text, collage or dramatic lens effects.

**Append the requested view**

- **Full body.** “True left profile, left ear toward camera. Fit the entire crown, fingertips and soles inside the frame. Keep the hips, knees, elbows and wrists in the stated A-pose. Retain the smooth opaque modelling shell and foot spacing.”
- **Shoulders.** “Same left profile and head angle. Include the crown through the upper chest. Show the ear, back of skull, jaw, throat, base of neck and shoulder contour. Keep hair clear of the ear and nape.”
- **Face.** “Same left profile and expression. Fill this image with crown through chin, with the whole nose, ear, jaw and upper neck visible. Preserve lid shape, lip volume and chin projection from the character brief.”

For diffuse texture request intrinsic colour without highlights, directional light or ambient occlusion. Preserve freckles, beard pigment and natural colour changes. Use structural frames to register colour, then verify registration. A shadowless instruction alone provides no guarantee. Keep a separate styled photograph for the intended appearance under light.

## 3. Admit evidence before building

Each observation needs a role, source hashes, prompt and provider version, intended camera, estimated camera, subject side, pose, valid region, resolution on the feature, confidence and cost. Store rejected attempts separately. Distinguish an original observation from a generated hypothesis, guide render or derived map. Multiple derivatives of one frame share its errors.

| Symptom | First action |
| --- | --- |
| Cropped feet, reversed profile, inconsistent pose, missing fingers | Reject the affected role. Check framing and the guide before retrying. |
| Head size changes between scales | Reproject shared landmarks, inspect perspective and pose, then compare both profiles. Do not resize a finished head to hide the discrepancy. |
| Neutral face loses likeness | Compare the chosen portrait, neutral view and reprojection at matched expression. Exclude a drifting generated view from identity fitting. |
| Apparent shadow beside nose, in ear or on limb | Check unlit colour, material channels and a moving light. Extend the existing checks with limb gradients and overlap comparisons. Keep asymmetric pigmentation where supported. |
| Depth or normal boundary differs from colour | Register, mask or downweight the field. Treat generated depth as relative. Never derive centimetres from it alone. |
| Several views repeat the same failure | Check shared guides, prompts, registration and renderer before buying replacements. |

Make a plan of missing outputs, cost ceilings and allowed retries before generation. Keep accepted evidence immutably cached. Re-request only the failed view against the originals within budget. If unresolved, mark the region inferred or stop the affected build when the missing evidence is essential. Holdout images never supply textures, prompt corrections or solver parameters. Once used for tuning, retire them from evaluation.

### Body geometry without hand sculpting

The target for a character in a support garment is the visible, supported shape. A second target is needed if the character must also work in a different support state. A smooth blue surface can still describe a compressed shape. No depth or normal estimate can establish what is hidden underneath. Record the support state and which regions are inferred.

**First torso trial, after the design is chosen.** Compare eligible depth and normal providers on the same accepted front panel. Include [DA3-Base](https://huggingface.co/depth-anything/DA3-BASE) as a depth-only baseline. Reconstruct visible points using the fitted camera and estimate normals from local surface patches, excluding foreground boundaries and depth discontinuities. These normals share the depth estimate's errors. Treat them as a slope constraint without counting them as independent observations. Compare independent normal predictions separately if their terms suit the intended use. Keep both profiles out of the first surface refinement. Mark the shoulders, rib cage, waist and pelvis for registration. Score the withheld chest contour separately from the arm. If the visible contour is obscured, report missing evidence.

1. Establish a coarse template fit from the front and back outlines, joint locations and stated proportions. Fit the camera and lock the initial pose. Use the same template, scale, registration and regularisation in every comparison.
2. Compare that baseline with depth alone, normals alone and both together. Calibrate relative depth on reliable torso regions outside the test area. Check normal axis conventions and projected boundaries. Exclude arms crossing the torso, hems, hair, shadow edges and unreliable predictions. Both maps come from the same pixels and can share mistakes.
3. Use depth to move visible surface points along camera rays and normals to constrain the slopes between neighbouring points. Solve for a smooth displacement of the riggable mesh. Protect the rib cage, joints, neck and head. Check for inverted faces, collisions and implausible stretching. Reuse the [head solver's calibration and visibility approach](../pipeline/multifit.py), with body-specific tolerances evaluated on known geometry.
4. Compare the projected mesh with both held profiles at the same scale, including the amount and height of forward projection. First validate recovery on known digital shapes, then repeat on a second design. If a pair adds value, consider an oblique pair to resolve ambiguous regions. Reserve an independent check before using either profile for the final fit.

The fitted surface describes a standing pose under gravity. Initialise physics so the character settles back to that pose with the intended support. Applying gravity a second time to an already settled shape can introduce sag. Test a step and stop before tuning jiggle. A still image cannot supply tissue stiffness or damping.

### Complete skin across outfit changes

Author a complete body and skin once. Treat clothing coverage as a reversible property of an outfit. Keep the master even when the runtime omits fully covered triangles. A change of outfit should never expose blank skin, a baked strap shadow or a hole left by a previous coverage mask.

**The selected reference owns the skin design.** Reuse the rig, mesh, UV layout and fitting tools. Build a fresh texture atlas for every character, including hands, feet and neck. No stock skin, preset complexion or hairstyle-dependent tint.

| Evidence | What it supplies | What to keep separate |
| --- | --- | --- |
| Chosen colour reference | Approved colours, patterns, gradients, distinctive marks and surface character | Light direction, shadows and reflections |
| Registered colour views and detail studies | Additional coverage of exposed skin and local texture scale | Fabric, pressure marks and uncertain boundaries |
| Calibrated depth and normals, optional clay study | Visible shape and orientation | Clay colour and garment colour |
| Same-character material samples | Detail for filling unseen regions at matching scale | Unique freckles, scars and symbols that should occur only once |

1. **Map what is visible.** Label skin, clothing, hair, eyes and other materials by region and geometry. Do not select skin by expected hue. Register accepted views to the mesh and project exposed surfaces into UV space. Store source, visibility and confidence per texel. Keep the high-resolution face and an overlapping neck region.
2. **Preserve the design.** Estimate illumination separately from pigment. Keep local accents such as lighter palms, gradients and one-sided markings where shown. Calibrate secondary views to the approved colours in overlaps.
3. **Complete unseen surfaces.** Fill small gaps from adjacent surface samples. Extend broad colours and continuous patterns in surface space, then synthesise fine detail from the character's own clean patches. For large gaps, request a matching flat material sample or a separate design for the missing region. Label all inferred areas. Keep feature placement fixed across pose, detail level and wardrobe changes. A portrait alone cannot establish a unique back pattern.
4. **Separate materials from shape.** Store diffuse colour, fine normals, roughness and any special surface response separately. Record inferred material choices. Use coloured reference images for visual identity even if a different study supplies geometry. Never bake garment edges into skin.

**Current scope.** Use the chosen character's complexion and freckles to test skin continuity across the neck, shoulders and hands. Keep hairstyle and wardrobe choices independent of pigment. The [existing wardrobe path](../pipeline/wardrobe.py) still selects hand materials and neck tint by hairstyle.

**Future consideration.** Unconventional skin colours such as blue illustrate why the source design should remain authoritative.

**First wardrobe test.** On one fixed body, switch between opaque two-piece swimwear, a sleeveless top with shorts and a jacket over trousers. Test the reverse order too. Disable body masking first to isolate fit problems. Then enable conservative per-outfit masks and check the whole motion at each detail level, including transitions. Inspect straps, neck, armholes, waist, back, thighs and hems in Flat, then under moving light. Raise both arms, twist, crouch and walk. Confirm the same skin maps and landmarks persist. A source view hidden by an arm or garment remains inferred even when the finished texture looks convincing.

## 4. Solve one moving person

1. **Global fit.** Estimate cameras, pose, stature, skeleton proportions and coarse volume together. Front and side constrain different dimensions. Keep the scale anchor explicit. Alternate camera and shape fitting so a lens error cannot silently become a short limb or long face.
2. **Shared head, neck and shoulders.** Fit a continuous surface from skull through upper torso. Use the middle views to constrain head size, posture and neck insertion. Refine jaw, ears and facial landmarks at high resolution. Prevent wide-shot facial pixels from moving close-up features. Recheck the global silhouette after each refinement. Independently movable eyes, jaw and mouth interiors share the same rest frame.
3. **Choose topology against tests.** Compare a dense continuous mesh with a higher-resolution facial region joined through a shared neck boundary. Test matching positions, tangents, morphs, skin weights and detail transitions during head turn, shoulder raise and speech. MakeHuman, a fitted sculpt and the old heads are candidates or controls. None dictates the capture process.
4. **Allocate detail by screen coverage.** Keep dedicated face, eye, mouth, hand and body texture budgets. Match low-frequency colour across shared visible skin before transferring freckles, pores and local normals. Keep outfit, beard and scalp layers separate. Compare the close-up with the same face inside the assembled asset at equal pixel size. Check the actual runtime texture mip and detail level.
5. **Shape before motion.** Resolve muscle, fat, stature and limb proportions, then fit joint centres, bind transforms, weights, tissue regions and collision geometry. Preserve identity with a smooth transition through neck and shoulders. Explicitly model any intended facial change with body composition. Compare fitted presets with [bounded live controls](playable-character.md#how-much-can-change-live) and test neutral plus the four extremes of the muscle/fat grid.
6. **Motion before simulation.** Combine root motion, foot and hand targets, spinal motion, gaze, blink, jaw and speech with clear ownership of each joint. Correct skin deformations first. Fit garments to the resolved body, test reach and squat, then add secondary tissue motion, layered cloth and moving hair. Compare physics off and on, including abrupt stops and detail changes.
7. **Deliver one versioned character.** Export a common skeleton, meshes, material sets, pose controls, garments, groom, collision data and supported detail levels. Document what survives each export from Blender and what needs engine setup. Follow the [portability plan](character-portability.md) for native Thrum delivery, Three.js demos, Godot imports and the deferred Unity and Unreal checks. Keep the previous validated cast available.

A change to shoes should refit feet contacts, affected garments and movement tests. A change to body shape should refit the body, neck, skeleton, clothes and collisions and rerun facial comparisons. Neither should regenerate the portrait. Cache by input dependencies and solver versions.

## 5. First experiment — does the middle view earn its cost?

**Question.** Can we preserve the chosen body shape and the quality of a dedicated head while making the neck and shoulders convincing in motion?

**Offline first.** Use two contrasting known geometries. Render the same cameras at three scales with known dimensions. Hide the target geometry from the fitter, perturb the starting body and camera, and test recovery. Include one inconsistent profile and one displaced eyelid as negative controls. Mara's illustration above establishes pixel coverage only. It does not validate the solver.

**Then test one new design, subject to a separate capture budget.** Lock one portrait, physical brief and front/side silhouette choice. Use the same input bundle across variants. The minimum proposed study has 13 single-view images beyond casting, before retries, material maps, expressions, hair or sculpting.

| Set | Views | Count |
| --- | --- | ---: |
| Body fit | Front, back, both profiles | 4 |
| Shared region | Front, back, both profiles | 4 |
| Head fit | Front, both profiles | 3 |
| Held checks | Full body at 45°, close head at the opposite oblique | 2 |

| Variant | Inputs | What it tests |
| --- | --- | --- |
| A | Body views with face crops | How much the wide images alone lose |
| B | Body and native head views | Value of dedicated head pixels |
| C | B plus shared-region views | Value of the extra four images |
| Reference | Same native head views fitted alone | How much assembly changes the close-up |

The portrait is the evaluation reference for all variants. Keep it out of the geometric fit in A so it cannot substitute for the missing close-ups. Freeze solver settings, budgets per texture region, pose and evaluation cameras. Compare neutral geometry first. Then apply the same diagnostic motions to each candidate and label inferred expressions. The held generated images test consistency only. Use known geometry for dimensional accuracy and human comparison for likeness.

**Decide before scaling.** Record the following separately for each subject and each side.

- Wide shot — silhouette overlap, segment ratios and foot placement. Report physical errors only when scale is known.
- Shoulder shot — head-to-shoulder ratio, neck contour, landmark reprojection and colour or normal discontinuities in the overlap.
- Close shot — blinded portrait comparison, pupil-normalised facial landmarks, eyelid and lip boundaries, tooth exposure, texture detail and hairline at fixed screen size.
- Motion — foot slip, skin collapse, jaw and neck seams, lash and mouth contacts, hair and cloth crossings, plus time and memory per stage.

Estimate measurement noise by repeating the baseline with camera and landmark perturbations. Set tolerances from that spread and the intended screen size before opening the held results. Require no meaningful close-up regression relative to the head-only reference and no body regression relative to B. Keep C only if its overlap gains exceed repeat variation on a second, untuned design. Otherwise try fewer middle views or use B. Record ambiguous results and per-person regressions. A failure at all scales sends us back to casting or calibration.

Save the frozen inputs, cameras, costs, matched renders, short motion review and rejected trials under a new proof number. This experiment selects a capture strategy. Publication still requires the normal checks plus full-body and wardrobe validation.
