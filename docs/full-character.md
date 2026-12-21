# Designing a whole character

This is the humanoid capture design for the [shared sculpting pipeline](sculpt-pipeline.md). Human proportions, landmark definitions, camera recipes and rig constraints belong here. The reconstruction scripts should accept other scales, views and surface boundaries. Compare [Phase 2 reference sets](#choosing-the-reference-set) and replay approved inputs offline.

**Proposed workflow · first turnaround and head fitting studies complete.** Start by choosing the person we want to see in a wide shot and in close dialogue. Build one moving character from evidence at several scales. The current [portrait workflow](photographic.md) remains available for comparison. Start the capture trials with Nano Banana. Keep downstream processing independent of the provider.

Follow the [development and holdout process](roadmap.md#five-development-characters-and-two-holdouts) for each phase. All fits here produce complete bodies. Head panels and saved sculpts provide close-up evidence only.

The [five-head experiment without Studio](../proof/66-template-fit/README.md) supports testing a direct fit to MakeHuman using the [body turnaround studies](../proof/65-body-study/README.md). A side silhouette provided the strongest constraint on facial projection. Test the same idea on the torso with an independent oblique view before committing to a capture recipe. The [Phase 2 probes](../proof/82-references/README.md#cameras) add dense, relative body fields, known-camera controls and a separate generated camera check.

**Design for open distribution.** Follow the [open character release plan](provenance.md#open-character-releases) from casting through export. Track the rights to redistribute the actual editable character separately from permission to run the tools. Paid generation and custom-licensed tools are acceptable when the intended use is permitted and the finished character can be released openly.

In the [first review shot](playable-character.md#the-shot-that-decides-whether-this-works), the character rises from a chair, walks and speaks as the camera moves into a facial close-up. A jacket comes on and the action repeats. This exposes proportion, skin continuity, shoulder motion, collar contact, hair and facial performance in one sequence. Keep fixed cameras alongside it for diagnosis.

## 1. Cast the whole person

Follow [asset creation](../.agents/skills/thrum-casting/SKILL.md). Work with the user on the complete design and their edits. A description or portrait may help propose it. The user signs off on the full-length image. Pin that exact file, record any agreed dimensions separately and start technical work from it alone. Earlier portraits are design history. They cannot supply missing face shape, skin pixels or a second likeness target.

### Orla from one signed image

[Inspect Orla at native scale](http://127.0.0.1:5204/references/?person=orla&a=c8736989d0eecb8a5e3b0ec98a97cf2b2e541c2c45578872f00cb1fab4026055&b=c8736989d0eecb8a5e3b0ec98a97cf2b2e541c2c45578872f00cb1fab4026055&region=Face&free=1&native=1). The 1530 × 2720 front image gives us the overall silhouette, eye spacing of about 101 pixels, mouth width of 88 pixels, and some visible pigment. The curls conceal the scalp and ears. The tank and shorts hide skin and change the visible contour. Depth, the back, soles and individual pores remain unresolved. Keep the approved person distinct from interpretations of those areas.

1. **Check the conversion first.** Test one front-facing, hairless modelling view in the same stance and framing with opaque, non-compressive coverage. Use only the signed frame. Compare the face crop, neck, shoulder line, waist, hip width and limb lengths at matched scale. Check whether changing hair and clothing also changed identity or shape. A mismatch here makes further angles expensive to discard.
2. **Measure the value of more views.** Start with front, back and both profiles. Compare a rough fit with and without rear obliques. Keep front obliques out of fitting and camera tuning for the comparison. Inspect silhouette error, asymmetry and arm crossings. Agreement across generated views tests consistency. Known geometry is needed to test accuracy.
3. **Target unresolved features.** Compare a face crop to a dedicated head, neck and shoulder sheet derived from the signed design. Check overlap and match at the original scale. Add hands, feet and hidden surfaces where the fit shows a gap. Test one overlapping skin patch before buying a full texture set. Label new marks and fine relief as inferred.
4. **Test compatible fields.** Generate depth and normals against each retained colour grid. Compare colour-only, depth and slope contributions on a rough fit before standardising. Reject displaced contours and isolate garment edges. Keep map predictions separate from independent evidence.

These are proposed comparisons. Plan each expense separately, keep the work on Orla and stop before production sculpting.

## 2. Discover the full-body references

### Choosing the reference set

**Which images give the sculptor and texture artist enough reliable information to recreate the same person?** The [head sheet](../templates/head-turntable-bare.txt) kept ten angles consistent. For a full body, ten images, thirty or a different number could be appropriate. The images that best describe a silhouette may miss fine skin detail. The sets for geometry and colour can overlap or differ.

Image count alone tells us little about useful detail. At 2,048 pixels vertically, a 216.4 mm crown-to-chin extent occupies about 231 pixels in a 1.92 m frame and 1,641 in a 0.27 m frame. Enlarging a crop cannot recover the missing detail.

The [reference study](../proof/82-references/README.md) compares eight level views, pitched additions, overlapping close-ups and map resolutions. The [approved-set reader](../proof/82-references/HANDOFF.md#selected-sets) keeps the 8K turn for colour and aligns its own 4K grid to the range and slope fields. That historical method used the original head for detail. The signed-design trial excludes it. Mark colour hidden by opaque coverage as unknown. The filtered slope fallback shares every depth error.

The [five frozen development sets](http://127.0.0.1:5204/references/?batch=development) remain a method comparison only. Read each decision before taking measurements from the exported arrays. Check camera centres and yaw against a fixed rough fit before interpreting arm loss as missing anatomy. Reserve the front obliques from the fit being tested and record any target-based framing. The hand and foot views have independent scale, and only the right side is requested. [Skin overlaps](../proof/82-references/README.md#body-samples) show little positional agreement at fine scales. Treat guessed relief and concealed colour separately from visible features. Keep the two [Phase 2 holdouts](../proof/82-references/README.md#holdout-transfer) out of development again in Phase 3.

These are possibilities to explore as the evidence warrants.

| Reference choice | What could change the decision? |
| --- | --- |
| Different viewpoints and framing | Which surfaces become visible, and do depth and normals recover their shape? |
| Shared sheets or independent high-resolution renders | Is the extra detail usable once differences in identity, pose, scale and lighting are accounted for? |
| Overlapping regional views | Can a close view of the hands or face improve detail without creating seams? |
| Dedicated colour references | Can we recover skin detail and markings across views without baking in shadows or garment edges? |

Compare what the candidate sets produce in the [shared viewer](roadmap.md#one-place-to-review-the-work). A rough fit can show whether extra views resolve an ambiguous contour. Skin samples projected across an overlap can reveal inconsistent colour even when the shape looks right. [Known geometry](../proof/78-depth/controls.md#full-length-occlusion-and-sampling) can help distinguish missing evidence from a solver limitation.

Standardise the expected images and how to generate them once the results justify the choice. Count rejected outputs and retries in the cost. The five development characters should use the same repeatable recipe. Flag a failed input for review without inventing extra requests.

### Appearance and coverage

The reference is a realistic, full-colour fictional adult designed for 3D modelling. Keep structural references hairless until the grooming phase. The [Orla study](../proof/65-body-study/README.md) showed that a request for smooth clothing can still produce pressure lines. Seek the greatest useful visible skin area compatible with opaque coverage and a natural resting shape. Judge actual contours and shadows. Covered anatomy and pigment are estimates.

**Example brief for the coverage trial**

> Create a neutral technical modelling reference of the same fictional adult in plain opaque athletic swimwear with a gentle fit, full coverage of the chest and pelvis, and no shaping or tight bands. Keep the whole figure in frame in a relaxed A-pose, barefoot, with natural proportions and visible skin texture. Use even light, a plain background and a consistent camera scale. Preserve the same identity and posture throughout the turnaround.

Retain approved colour originals for skin work. Keep maps tied to their exact source images and camera estimates. A refusal stops that request. Use the existing Nano Banana quota first. Discuss a licensed open-weight workflow and compute costs before any switch.

## 3. Admit evidence before building

Each observation needs a role, source hashes, prompt and provider version, intended camera, estimated camera, subject side, pose, valid region, resolution on the feature, confidence and cost. Store rejected attempts separately. Distinguish an original observation from a generated hypothesis, guide render or derived map. Multiple derivatives of one frame share its errors.

| Symptom | First action |
| --- | --- |
| Cropped feet, reversed profile, inconsistent pose, missing fingers | Flag the exact slot and hold its sheet for review. Keep the assigned view fixed. |
| Head size changes between scales | Reproject shared landmarks, inspect perspective and pose, then compare both profiles. Do not resize a finished head to hide the discrepancy. |
| Neutral face loses likeness | Compare the face in the signed design, neutral view and reprojection at matched expression. Exclude a drifting generated view from identity fitting. |
| Apparent shadow beside nose, in ear or on limb | Check unlit colour, material channels and a moving light. Extend the existing checks with limb gradients and overlap comparisons. Keep asymmetric pigmentation where supported. |
| Depth or normal boundary differs from colour | Register, mask or downweight the field. Treat generated depth as relative. Never derive centimetres from it alone. |
| Several views repeat the same failure | Check shared guides, prompts, registration and renderer before buying replacements. |

Make a plan of missing outputs, cost ceilings and allowed retries before generation. Keep accepted evidence immutably cached. Missing required slots block the dependent stage. Show the affected file, view and reason. An authorised retry replaces the affected input. Keep other valid inputs. A region hidden in an otherwise valid panel is inferred from the fixed inputs. Never request another angle automatically.

**Holding out a character and withholding a camera view serve different purposes.** Sanaa and Lev receive the same inputs as the development cast when testing the frozen method. Their approved references can supply their own geometry and textures. A specific image reserved for independent scoring stays out of fitting, texturing and tuning for that comparison, whoever it depicts.

### Body geometry without hand sculpting

Fit a complete neutral body using approved proportions and the visible anatomy in the colour references. A swimwear contour can reflect pressure or support. Exclude these areas from direct anatomical fitting and report uncertainty beneath the garment. Keep local compression reversible. Loose clothing belongs to the wardrobe phase.

**First torso trial.** Use the full-body views and their registered maps. Reserve an oblique on the known figures before fitting or calibration. For the diagnostic front and back comparison, also withhold both profiles. Score the torso contour separately from crossing arms.

1. Establish a coarse template fit from the front and back outlines, joint locations and stated proportions. Fit the camera and lock the initial pose. Use the same template, scale, registration and regularisation in every comparison.
2. Compare that baseline with depth alone, normals alone and both together. Calibrate relative depth on reliable torso regions outside the test area. Check normal axis conventions and projected boundaries. Exclude arms crossing the torso, hems, hair, shadow edges and unreliable predictions. Both maps come from the same pixels and can share mistakes.
3. Use depth to move visible surface points along camera rays and normals to constrain the slopes between neighbouring points. Solve for a smooth displacement of the riggable mesh. Protect the rib cage, joints, neck and head. Check for inverted faces, collisions and implausible stretching. Reuse the [head solver's calibration and visibility approach](../pipeline/multifit.py), with body-specific tolerances evaluated on known geometry.
4. Compare the projected mesh with both held profiles at the same scale, including the amount and height of forward projection. First validate recovery on known digital shapes, then repeat on a second design. Use independent local test renders to evaluate the final fit with the complete grid.

The fitted surface describes a standing pose under gravity. Initialise physics so the character settles back to that pose with the intended support. Applying gravity a second time to an already settled shape can introduce sag. Test a step and stop before tuning jiggle. A still image cannot supply tissue stiffness or damping.

### Macro inspection of the sculpt

The [Phase 3 sculpt](roadmap.md#phase-3-full-body-sculpting) should withstand a continuous zoom from the full figure to an area small enough to see individual pores. Compare skin across regions such as the nose, cheek, forearm and knuckles. Fine relief should change in scale and character with the anatomy and stay continuous where references meet.

Save repeatable views in the shared viewer. Moving a light across a neutral surface lets both reviewers judge relief independently of pigment and shadows in the source image. Where the references cannot resolve individual pores, distinguish inferred detail from observed features. Revisit the same views with the finished materials in Phase 5 to catch detail that disappears or gets applied twice.

Both the master sculpt and the highest-quality [finished character](roadmap.md#phase-5-skin-textures-and-materials) must pass the macro review. Compare lighter versions with that character at their intended viewing distances.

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
3. **Complete unseen surfaces.** Fill small gaps from adjacent surface samples. Extend broad colours and continuous patterns in surface space, then synthesise fine detail from the character's own clean patches. Use approved regional skin samples for fine detail in larger gaps. Keep regional differences and mark any uncertain results for review. Label all inferred areas. Keep feature placement fixed across pose, detail level and wardrobe changes. A portrait alone cannot establish a unique back pattern.
4. **Separate materials from shape.** Store diffuse colour, fine normals, roughness and any special surface response separately. Record inferred material choices. Use coloured reference images for visual identity even if a different study supplies geometry. Never bake garment edges into skin.

**Current scope.** Use the chosen character's complexion and freckles to test skin continuity across the neck, shoulders and hands. Keep hairstyle and wardrobe choices independent of pigment. The [existing wardrobe path](../pipeline/wardrobe.py) still selects hand materials and neck tint by hairstyle.

**Future consideration.** Unconventional skin colours such as blue illustrate why the source design should remain authoritative.

**First wardrobe test.** On one fixed body, switch between opaque two-piece swimwear, a sleeveless top with shorts and a jacket over trousers. Test the reverse order too. Disable body masking first to isolate fit problems. Then enable conservative per-outfit masks and check the whole motion at each detail level, including transitions. Inspect straps, neck, armholes, waist, back, thighs and hems in Flat, then under moving light. Raise both arms, twist, crouch and walk. Confirm the same skin maps and landmarks persist. A source view hidden by an arm or garment remains inferred even when the finished texture looks convincing.

## 4. Solve one moving person

1. **Global fit.** Estimate cameras, pose, stature, skeleton proportions and coarse volume together. Front and side constrain different dimensions. Keep the scale anchor explicit. Alternate camera and shape fitting so a lens error cannot silently become a short limb or long face.
2. **Shared head, neck and shoulders.** Fit a continuous surface from skull through upper torso. Where available, use overlapping views to constrain head size, posture and neck insertion. Refine jaw, ears and facial landmarks at high resolution. Prevent wide-shot facial pixels from moving close-up features. Recheck the global silhouette after each refinement. Independently movable eyes, jaw and mouth interiors share the same rest frame.
3. **Choose topology against tests.** Compare a dense continuous mesh with a higher-resolution facial region joined through a shared neck boundary. Test matching positions, tangents, morphs, skin weights and detail transitions during head turn, shoulder raise and speech. MakeHuman, a fitted sculpt and the old heads are candidates or controls. None dictates the capture process.
4. **Allocate detail by screen coverage.** Keep dedicated face, eye, mouth, hand and body texture budgets. Match low-frequency colour across shared visible skin before transferring freckles, pores and local normals. Keep outfit, beard and scalp layers separate. Compare the close-up with the same face inside the assembled asset at equal pixel size. Check the actual runtime texture mip and detail level.
5. **Body shape.** Fit joint centres, skin weights and collision geometry to each character’s approved proportions. Additional builds of the same person belong to the [optional stretch goal](roadmap.md#phase-11-body-transformation-and-ageing-stretch-goal).
6. **Motion before simulation.** Combine root motion, foot and hand targets, spinal motion, gaze, blink, jaw and speech with clear ownership of each joint. Correct skin deformations first. Test secondary tissue motion on the rig in Phase 4. Hair and clothing should follow the resolved movement in Phases 7 and 8. Compare physics off and on, including abrupt stops and detail changes.
7. **Deliver one versioned character.** Export a common skeleton, meshes, material sets, pose controls, garments, groom, collision data and supported detail levels. Document what survives each export from Blender and what needs engine setup. Follow the [portability plan](character-portability.md) for native Thrum delivery, Three.js demos, Godot imports and the deferred Unity and Unreal checks. Keep the previous validated cast available.

A change to shoes should refit feet contacts, affected garments and movement tests. A change to body shape should refit the body, neck, skeleton, clothes and collisions and rerun facial comparisons. Neither should regenerate the portrait. Cache by input dependencies and solver versions.

## 5. Optional study of overlapping views

**If regional views look promising, does a shoulder view improve the join between head and body enough to justify its cost?** A static comparison can inform Phase 2. Motion checks can follow once a rig exists.

**Offline first.** Use two contrasting known geometries. Render the same cameras at three scales with known dimensions. Hide the target geometry from the fitter, perturb the starting body and camera, and test recovery. Include one inconsistent profile and one displaced eyelid as negative controls. The framing calculation above establishes pixel coverage only.

**Overlap study.** Compare the variants using the same full-body, shoulder and head inputs. Withhold an independently rendered body oblique and a close head oblique on the known figures. For the generated character, compare consistency in the existing grids. No additional generation is part of this comparison.

| Variant | Inputs | What it tests |
| --- | --- | --- |
| A | Body views with face crops | How much the wide images alone lose |
| B | Body and native head views | Value of dedicated head pixels |
| C | B plus shared-region views | Value of shoulder overlap |
| Reference | Saved close-up references | How well the full-body fit preserves identity |

The signed full-body image supplies the evaluation crop for all variants. Keep it out of the geometric fit in A so it cannot substitute for the missing close-ups. Freeze solver settings, budgets per texture region, pose and evaluation cameras. Compare neutral geometry first. Then apply the same diagnostic motions to each candidate and label inferred expressions. Generated panels share a source and can agree on the same error. Use known geometry for dimensional accuracy and human comparison for likeness.

**Decide before scaling.** Record the following separately for each subject and each side.

- Wide shot — silhouette overlap, segment ratios and foot placement. Report physical errors only when scale is known.
- Shoulder shot — head-to-shoulder ratio, neck contour, landmark reprojection and colour or normal discontinuities in the overlap.
- Close shot — blinded comparison with the signed face crop, pupil-normalised facial landmarks, eyelid and lip boundaries, tooth exposure, texture detail and hairline at fixed screen size.
- Motion — foot slip, skin collapse, jaw and neck seams, lash and mouth contacts, hair and cloth crossings, plus time and memory per stage.

Estimate measurement noise by repeating the baseline with camera and landmark perturbations. Set tolerances from that spread and the intended screen size before opening the held results. Require no meaningful close-up regression relative to the saved reference and no body regression relative to B. Report whether C improves the overlap beyond repeat variation on a second, untuned design. Use that result when choosing the standard capture format for the five characters. Record ambiguous results and per-person regressions. A failure at all scales sends us back to casting or calibration.

Save the frozen inputs, cameras, costs, matched renders, short motion review and rejected trials under a new proof number. This experiment evaluates one candidate capture strategy. Publication still requires the normal checks plus full-body and wardrobe validation.
