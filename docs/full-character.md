# Designing a whole character

This is the humanoid capture design for the [shared sculpting pipeline](sculpt-pipeline.md). Human proportions, landmark definitions, camera recipes and rig constraints belong here. The reconstruction scripts should accept other scales, views and surface boundaries. Use the [fixed Phase 2 sheets](#standard-panel-layout) and replay approved inputs offline.

**Proposed workflow · first turnaround and head fitting studies complete.** Start by choosing the person we want to see in a wide shot and in close dialogue. Build one moving character from evidence at several scales. The current [portrait workflow](photographic.md) remains available for comparison. Start the capture trials with Nano Banana. Keep downstream processing independent of the provider.

The [roadmap](roadmap.md) defines the five development characters and two full-body holdouts. All fits here produce complete bodies. Head panels and saved sculpts provide close-up evidence only.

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

In the [shared viewer](roadmap.md#one-place-to-review-the-work), compare the approved character at three scales. At 2,048 pixels vertically, a 216.4 mm crown-to-chin extent occupies about 231, 672 or 1,641 pixels for vertical spans of 1.92, 0.66 and 0.27 m. Inspect the same landmarks in the full body, shoulders and head panels before fitting.

A close camera supplies about seven times the linear sampling on this head. Capture close views in dedicated sheets. Enlarging a crop from a full-length panel cannot recover the missing detail.

### Standard panel layout

**Phase 2 proposal, version 1.** Start with Nano Banana. Use one fixed set per character. The scripts know every expected sheet, panel, crop and map before generation. Quality checks can reject an input. They never add a camera, invent another sheet or decide how much more evidence to buy.

Read each grid left to right, then top to bottom. Grid sizes are columns × rows. For rotations, follow the [existing head convention](../templates/head-turntable-bare.txt). At 0° the person faces the camera, at 90° they face picture left, at 180° they face away and at 270° they face picture right. For limbs, left and right always belong to the character.

| Sheet | Grid | Panel order | Purpose |
| --- | --- | --- | --- |
| B · Body | 4 × 2 | 0°, 45°, 90°, 135° / 180°, 225°, 270°, 315° | Crown to soles in one relaxed A-pose. Preserve height, limb ratios, hands and feet. |
| S · Shoulders | 2 × 2 | 0°, 90° / 180°, 270° | Crown to upper chest, including both shoulder ends where visible. Link face scale, jaw, throat, collarbones and nape. |
| H · Head | 5 × 2 | 0°, 45°, 90°, 135°, 180° / 225°, 270°, 315°, overhead, underneath | Reuse the existing ten-view neutral head and its registered maps when they match. |
| A · Arms and hands | 4 × 2 | Left arm front, rear, palm, back of hand / same four for the right | Include shoulder to fingertips in the first two cells and wrist through fingertips in the last two. |
| F · Legs and feet | 4 × 2 | Left leg front, rear, top of foot, sole / same four for the right | Include hip to toes in the first two cells and ankle through toes in the detail pair. |
| K · Skin samples | 2 × 2 | Outer shoulder, forearm / back of hand, shin, all on the character’s left | Matched-scale colour details for regional synthesis. Treat these as appearance references, with no geometry pass. |

**Planned budget.** Six colour sheets contain 42 panels. B, S, H, A and F each have one corresponding depth sheet and one normal sheet. That gives 16 sheet outputs from scratch before conditioning or retries. With the three H outputs already approved, 13 remain. These counts describe files. Quote actual generation calls, costs and cached inputs separately before submission. A replacement must retain the same slot and layout.

**Script interface to build.** Version the panel order, sheet dimensions, margins, camera labels, expected pose, subject side and crop rectangles together. Freeze the pixel dimensions after the pilot. Use the same cell boundaries for colour and derived passes. Allow for margins inside each cell and verify actual silhouettes and landmarks. A fixed grid alone does not guarantee alignment. Key each map to its source colour sheet, conditioning and recipe. Changing one sheet invalidates its dependent maps and fits. Never silently mix revisions.

**Pilot and fallback.** Test B first before spending on the other sheets. Record actual resolution per panel, clipped limbs, repeated or mirrored angles, inconsistent proportions and clothing artefacts. A provider refusal stops the affected request. Keep the reason and continue independent offline checks. If cost, reproducibility or quality warrants it, evaluate a ComfyUI workflow with a suitably licensed open-weight model against the same grids and acceptance tests in a separate study. Keep the provider choice outside the solver. There is no automatic provider switch.

### One shared camera setup

1. Lock a fictional adult design, scale, relaxed low A-pose, separated fingers, feet parallel, hair clear of the shoulders and simple opaque athletic swimwear. Keep the same garment and lighting across body views. Use realistic skin and individual markings as the design reference. Clay is a diagnostic display mode.
2. Render camera guides locally from the approved proportions. Record world axes, scale, lens, crop and pose. Use near-orthographic framing, matched magnification within each view type and a small clear border. Check actual camera and pose against landmarks before fitting.
3. Match B, S and H through shared landmarks. Keep the palm and sole studies in their own local frames and register at wrists and ankles. A turned hand or raised foot must not change the standing pose. Exclude cloth, pressure marks and cast shadows from skin estimates.

### First prompt experiment

Use the approved portrait and design brief for identity. The following is the proposed B sheet prompt. Test it before adopting a template. The other sheets keep the same identity and use the exact grids above.

> Create a realistic full-colour character turnaround for a 3D animation team. Show the same fictional adult in plain opaque athletic swimwear, barefoot, with a neutral expression and hair clear of the shoulders. Use a relaxed low A-pose with level head, arms clear of the torso and feet parallel. Preserve natural proportions, skin texture, complexion and individual markings. Use a plain neutral background, soft even lighting and a level long-lens camera.
>
> Return one sheet of eight equal panels in four columns and two rows. Rotate the whole person in 45-degree steps without changing pose or scale. Top row, left to right, show the front, front diagonal facing picture left, profile facing picture left and rear diagonal on that side. Bottom row, show the back, opposite rear diagonal, profile facing picture right and opposite front diagonal. Include the crown, every fingertip and both feet within each panel. Leave clear margins and omit labels.

Keep approved colour originals. Derive depth and normals against the frozen colour layout. Preserve true pigment during illumination removal and check the result under moving light. Treat generated material details as estimates. Expression studies and groom turnarounds belong to their own phases.

## 3. Admit evidence before building

Each observation needs a role, source hashes, prompt and provider version, intended camera, estimated camera, subject side, pose, valid region, resolution on the feature, confidence and cost. Store rejected attempts separately. Distinguish an original observation from a generated hypothesis, guide render or derived map. Multiple derivatives of one frame share its errors.

| Symptom | First action |
| --- | --- |
| Cropped feet, reversed profile, inconsistent pose, missing fingers | Flag the exact slot and hold its sheet for review. Keep the assigned view fixed. |
| Head size changes between scales | Reproject shared landmarks, inspect perspective and pose, then compare both profiles. Do not resize a finished head to hide the discrepancy. |
| Neutral face loses likeness | Compare the chosen portrait, neutral view and reprojection at matched expression. Exclude a drifting generated view from identity fitting. |
| Apparent shadow beside nose, in ear or on limb | Check unlit colour, material channels and a moving light. Extend the existing checks with limb gradients and overlap comparisons. Keep asymmetric pigmentation where supported. |
| Depth or normal boundary differs from colour | Register, mask or downweight the field. Treat generated depth as relative. Never derive centimetres from it alone. |
| Several views repeat the same failure | Check shared guides, prompts, registration and renderer before buying replacements. |

Make a plan of missing outputs, cost ceilings and allowed retries before generation. Keep accepted evidence immutably cached. Missing required slots block the dependent stage. Show the failed sheet, cell and reason. A separately authorised retry replaces the same sheet. Keep other valid sheets. A region hidden in an otherwise valid panel is inferred from the fixed inputs. Never request another angle automatically. Holdout images never supply textures, prompt corrections or solver parameters. Once used for tuning, retire them from evaluation.

### Body geometry without hand sculpting

Fit a complete neutral body using approved proportions and the visible anatomy in the colour references. A swimwear contour can reflect pressure or support. Exclude these areas from direct anatomical fitting and report uncertainty beneath the garment. Keep local compression reversible. Loose clothing belongs to the wardrobe phase.

**First torso trial.** Use the accepted B sheet and its registered maps. Reserve an oblique on the known figures before fitting or calibration. For the diagnostic front and back comparison, also withhold both profiles. Score the torso contour separately from crossing arms.

1. Establish a coarse template fit from the front and back outlines, joint locations and stated proportions. Fit the camera and lock the initial pose. Use the same template, scale, registration and regularisation in every comparison.
2. Compare that baseline with depth alone, normals alone and both together. Calibrate relative depth on reliable torso regions outside the test area. Check normal axis conventions and projected boundaries. Exclude arms crossing the torso, hems, hair, shadow edges and unreliable predictions. Both maps come from the same pixels and can share mistakes.
3. Use depth to move visible surface points along camera rays and normals to constrain the slopes between neighbouring points. Solve for a smooth displacement of the riggable mesh. Protect the rib cage, joints, neck and head. Check for inverted faces, collisions and implausible stretching. Reuse the [head solver's calibration and visibility approach](../pipeline/multifit.py), with body-specific tolerances evaluated on known geometry.
4. Compare the projected mesh with both held profiles at the same scale, including the amount and height of forward projection. First validate recovery on known digital shapes, then repeat on a second design. Use independent local test renders to evaluate the final fit with the complete grid.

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
3. **Complete unseen surfaces.** Fill small gaps from adjacent surface samples. Extend broad colours and continuous patterns in surface space, then synthesise fine detail from the character's own clean patches. Use the fixed K samples for fine detail in larger gaps. Keep regional differences and mark any uncertain results for review. Label all inferred areas. Keep feature placement fixed across pose, detail level and wardrobe changes. A portrait alone cannot establish a unique back pattern.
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

**Offline first.** Use two contrasting known geometries. Render the same cameras at three scales with known dimensions. Hide the target geometry from the fitter, perturb the starting body and camera, and test recovery. Include one inconsistent profile and one displaced eyelid as negative controls. The framing calculation above establishes pixel coverage only.

**Compare by replaying the same sheets.** Use the same frozen B, S and H inputs across variants. Withhold an independently rendered body oblique and a close head oblique on the known figures. For the generated character, compare consistency in the existing grids. No additional generation is part of this comparison.

| Variant | Inputs | What it tests |
| --- | --- | --- |
| A | Body views with face crops | How much the wide images alone lose |
| B | Body and native head views | Value of dedicated head pixels |
| C | B plus shared-region views | Value of the extra four images |
| Reference | Saved close-up references | How well the full-body fit preserves identity |

The portrait is the evaluation reference for all variants. Keep it out of the geometric fit in A so it cannot substitute for the missing close-ups. Freeze solver settings, budgets per texture region, pose and evaluation cameras. Compare neutral geometry first. Then apply the same diagnostic motions to each candidate and label inferred expressions. Generated panels share a source and can agree on the same error. Use known geometry for dimensional accuracy and human comparison for likeness.

**Decide before scaling.** Record the following separately for each subject and each side.

- Wide shot — silhouette overlap, segment ratios and foot placement. Report physical errors only when scale is known.
- Shoulder shot — head-to-shoulder ratio, neck contour, landmark reprojection and colour or normal discontinuities in the overlap.
- Close shot — blinded portrait comparison, pupil-normalised facial landmarks, eyelid and lip boundaries, tooth exposure, texture detail and hairline at fixed screen size.
- Motion — foot slip, skin collapse, jaw and neck seams, lash and mouth contacts, hair and cloth crossings, plus time and memory per stage.

Estimate measurement noise by repeating the baseline with camera and landmark perturbations. Set tolerances from that spread and the intended screen size before opening the held results. Require no meaningful close-up regression relative to the saved reference and no body regression relative to B. Report whether C improves the overlap beyond repeat variation on a second, untuned design. Use that result to propose a future recipe revision. Keep the current layout identical across characters. Record ambiguous results and per-person regressions. A failure at all scales sends us back to casting or calibration.

Save the frozen inputs, cameras, costs, matched renders, short motion review and rejected trials under a new proof number. This experiment evaluates the fixed capture strategy. Publication still requires the normal checks plus full-body and wardrobe validation.
