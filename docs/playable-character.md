# One character across engines

**Proposed production plan · 20 December 2026**

This is the first application of the [general sculpting pipeline](sculpt-pipeline.md). The shared result is a measurable surface. The humanoid work adds anatomy, animation topology, rigs, clothing and hair. Include a scripted offline replay, cost report and [fresh-agent handoff](sculpt-pipeline.md#skills-and-handoff-for-fresh-agents) with each new capability.

The product is a character that another team can take away, edit, dress, groom and animate in its own game. The character should work after the team closes our tools. Game logic, animation controllers and simulation at play time belong to the receiving project.

**[Portability plan and Thrum feature requests](character-portability.md).** Thrum is a first-class delivery target from the first moving sample. Use the existing Three.js viewer for convenient demos and Godot for an independent import. Unity and Unreal are required targets. Design for them now and defer installing and testing their editors.

## The shot that decides whether this works

Start wide. The character leans forward, pushes off a chair, takes two steps and begins talking. The camera moves in while they walk. They catch someone's eye, turn a little, smile through the last few words and settle into a listening expression. Hold the close-up long enough to see the smile fade. Keep it one take.

Try the line “Maybe we can meet at five.” The repeated lip closures, change into a smile and lower lip touching the upper teeth give us specific frames to inspect. Use a recorded performance with permission to redistribute it. Keep the audio, timing, chair height, contact frames and camera path with the sample so another team can reproduce the shot.

Replay in swimwear and a layered winter outfit, then change the haircut independently. Keep the movement and camera fixed. In a separate stress test change one body control during the rise. The first shot judges the acting. The repeat reveals whether customisation breaks it.

**The strongest test comes afterwards.** Hand the kit to an animator in a clean project. Ask them to change a line, retarget another walk and swap the jacket without touching our solver. A beautiful baked movie alone would leave that question open.

## Where we are

| What we can already use | What it leaves open |
| --- | --- |
| [Seven refined heads](../proof/80-surface/README.md) from hairless turnarounds. The broad cheeks and folds on Sanaa and the long, narrow lower face on Lev remain distinct from the front and left three-quarter views. | These are static exteriors, roughly 0.9–1.2 million triangles each. Lids need to slide over eyes, lips need to part, and the inferred neck closure has to give way to a moving throat and shoulders. |
| [70 saved camera comparisons](../proof/80-surface/checks/runs/holdout/land/viewer.csv) give median per-view coverage of 97.8%, depth agreement of 49.9% and normal agreement within 10° of 46.9%. | All 70 views contributed to fitting. These figures measure consistency with generated maps. They cannot score human likeness or establish physical accuracy. Keep the [failed first attempts](../proof/80-surface/holdout/README.md) in the record. |
| The [motion pilot](../proof/80-surface/motion_assets.py) has Orla and Arun blinking, smiling and speaking. The earlier actors have 52 facial controls, oral geometry, [strain maps](../pipeline/strain.py), [grooms](hair.md) and [facial hair](facial-hair.md). | The pilot and refined head use different source meshes. Orla's compact set has neutral, stretch, compress and blink. Her smile is inferred. The older [speech study](../proof/62-generalisation/mouth/speech.md) found fast changes between individually plausible poses. |
| [Orla's body study](../proof/65-body-study/README.md) shows where a smooth outfit acquired folds. The clay variant (local `proof/65-body-study/clay/preview.png`) avoids the seams but changes the character's proportions and facial style. [Known geometry](../proof/78-depth/controls.md) demonstrated the value of oblique and close views on a dressed model. | A clean silhouette can still be the wrong shape. Neither experiment demonstrates full skin recovered under clothes. Mara and Ivar have suits and boots, but none of the five saved viewer actors has a leg animation track. |

These are observations about the saved versions. Record the source, mesh and camera hashes for each future comparison. New solver trials can move independently of the version we use to test rigging.

## What goes in the download

| Delivery | What the recipient can do |
| --- | --- |
| Editable source | Open a Blender project with the complete skin, fitted skeleton, animator controls, corrective shapes, garment pieces, hair guides, material maps and a documented recipe. Make a change and export again. |
| Portable character | Import a ready-dressed character, use the same skeleton with separate wardrobe pieces, apply facial shapes by name, retarget movement and play sample clips. Include a complete base body, hair cards, ordinary skin and fabric materials, and lighter detail levels. Basic playback should work with simulation disabled. |
| Optional enhancements | Use linked body and outfit controls, pose correctives, expression wrinkle maps, strand grooms or cloth simulation where supported. Supply the mappings, masks, anchors, collision surfaces and example settings. Clearly label features that require a shader, driver or plug-in. |
| Evidence and usage | Include import presets, versioned compatibility results, supported combinations and ranges, known failures, source credits and [redistribution records](provenance.md#open-character-releases). Check the rights for the editable files, motion and voice as well as the final meshes. |

Keep a single authored source for each character. Derive a GLB for general interchange, native Thrum animation sources and an FBX profile for Unity and Unreal. Preserve the same identity, rest pose, control meanings, outfit choices and reference performance across exports. Keep target-specific conversions at export time.

The [Blender glTF exporter](https://docs.blender.org/manual/en/latest/addons/scene_gltf2.html) supports animation of bones and shape keys. Bake evaluated controls into those channels for sample playback. Supply the control definitions separately so a new performance can activate the same corrections. Keep the highest quality version even when a target needs a simplified one. Record every difference in the [compatibility report](character-portability.md#evidence-for-each-release).

## The first three investigations

These are briefs for future work. Pair the first investigation with the [small geometry control](sculpt-pipeline.md#first-engineering-brief) so human assumptions stay visible as the solver evolves. The body study can proceed independently. Use saved inputs for all three and document any missing captures and their expected cost. Follow the [project's build budget](../AGENTS.md). Keep candidates private and leave publication checks intact.

### 1. Can we keep the sculpt when we rig it?

Use Orla to measure what changes between the refined neutral, an animatable neutral and the reimported animated asset. The local refined viewer key was `68b15eace2cdd20c`. The separate motion pilot was `paint2`. The existing [detail transfer](../pipeline/clay/assemble.py) relies on matching subdivisions and protects the eye and lip margins. Find out how much it can preserve on a remeshed exterior.

The leading idea is to fit a stable animation mesh to the sculpt. Keep a consistent address on the skin for each lip corner, eyelid edge, freckle, garment attachment and hair root. Reserve geometry for silhouettes and moving folds. Bake finer relief into maps where it survives the close-up. The dense sculpt remains available for comparison. Choose the topology by the evidence.

**Decision.** Compare against the current pilot at equal face size in clay and skin, front, both profiles and three-quarter views. Show where the neutral changed, then blink, open the jaw, turn the neck and return to rest. Check lid contact, lip seal, changing silhouette, UV drift and intersections after reimport. A new visible identity loss or broken contact needs a local explanation before we build more expressions. Repeat the winning approach on Arun without person-specific fixes.

### 2. Does a 3D expression target improve acting?

Use Mara first. Her [existing capture set](../pipeline/capture_set.py) includes front and oblique colour, depth and normals for the full smile and open jaw, plus dental and lip studies. The [existing expression fit](../pipeline/expression_fields.py) already uses fields. The question is whether jointly fitting a coherent posed surface improves the result beyond that baseline.

Compare the current rig with a rig fitted to a 3D smile target. Then add an open-jaw target to see whether it helps distinguish jaw travel from cheek, lip and lid movement. Remove rigid head motion before measuring either pose. Keep one set of teeth, with the upper arch fixed to the skull and the lower arch following the jaw. Fit visible edges and exposure across poses. Treat hidden tongue shape and contacts as uncertain. An open mouth needs separate surfaces for lips, lining, teeth and tongue so the reconstruction can see through the opening.

**Decision.** Compare the smile ramp, smile during speech and return to neutral, including intermediate frames. Inspect corner paths, upper lip thinning, tooth and gum exposure, cheek lift, lower lids and asymmetry. Ask reviewers blind to the method which clip looks more like the person and which feels more natural. Report ties and contact failures. The old [profile fit](../pipeline/character_fit.py) uses the smile profile already. Count it as a diagnostic unless excluded from both fits and their derived measurements. Reserve a new angle or take for independent evaluation.

If the pose improves and the motion still feels wrong, investigate timing, gaze and how neighbouring sounds change the mouth before buying more stills. If it transfers, test a compact character such as Orla with the smallest additional set justified by the comparison.

### 3. Can we recover the body without copying a garment?

Extend the [known-body experiment](../proof/78-depth/body.py) to complete bodies with different proportions. Keep a known neutral surface private from the fitter. Render it as a smooth opaque mannequin, then in a fitted garment with known local compression and a loose layer. This isolates what each view actually reveals. Use the same scale and pose. A compressed outline may be inside the resting body while loose cloth sits outside it.

Compare silhouette and measurement fitting with the addition of depth, normals and both. Use the [three-scale comparison](full-character.md#5-first-experiment--does-the-middle-view-earn-its-cost) to decide whether dedicated neck and shoulder images improve the join. Keep an oblique out of fitting and camera calibration. Measure hidden areas separately against the known body. Include hands, feet, inner limbs, underarms and the underside of the jaw.

**Decision.** Choose the least costly evidence that improves held views and cross-sections beyond repeat variation on a second design. Reject a method that copies a waistband, changes stature, or degrades the close face to improve the torso. For generated people, use an approved proportion brief and a simplified matte mannequin for volume, separate references for pigment, and masks for fabric or pressure. Mark unseen skin as inferred. Store support and compression as reversible garment effects. Preserve complete skin when an outfit comes off.

For each investigation, save the matched assets or their private keys, commands and output, elapsed time, comparisons and the most informative failure under a new `proof/` study. Set tolerances from repeat runs and intended screen size before opening withheld results. Give a clear recommendation to adopt, revise or retire the approach.

## From the first experiments to a release

The small import test can begin with existing assets while the three investigations are under way. Use the results to choose the first whole character. If transfer loses likeness, address the animation mesh before growing the pose library. If a body fit is reliable only in visible areas, use an approved body preset elsewhere. A failed smile experiment still leaves the existing facial rig available for the integration test.

| Milestone | What to deliver | What earns the next investment |
| --- | --- | --- |
| 1. Import a small sample early | A moving head, a seated-to-standing body test, one fitted sleeve and one shared arm shape control. Document units, forward axis, rest pose, joint hierarchy, bind transforms, shape names, ranges and evaluation order. Existing assets can stand in for unfinished parts. | Check the plain GLB in Three.js and Godot. Exercise the native Thrum export on the same poses. Compare scale, bone motion, face shapes, sleeve fit and materials. Change the control after import. Record missing features and prepare the deferred editor checks. |
| 2. Assemble one whole person | Choose one approved adult design. Fit a complete body and continuous neck, including palms, nails, feet and consistent pigment. Provide an animator rig with hand and foot targets, a simpler export skeleton, twist support, joint corrections and root-motion and in-place clips. | Play the rise and walk. Check weight transfer over the feet, chair contact, hand release, foot slide, shoulder and hip volume, knee folds and neck continuity. Add a squat, overhead reach, twist and prop grip to cover what the shot misses. |
| 3. Finish the dialogue | Deliver editable facial controls for eyes, lids, brows, cheeks, nose, jaw, lips and tongue. Fit left and right independently. Add timed mouth shapes for speech, breath, gaze, blinks and combinations such as smiling through a lip closure. | Complete the continuous shot with sound. Compare normal speed and frame steps. Check changing highlights, wet eye and lip edges, teeth and mouth shadows, and the timing of the final smile. Retarget a second line without generating a new face. |
| 4. Change clothes and hair | Ship fitted swimwear, an everyday outfit, then a winter jacket, trousers and boots. Include a short cut and a longer style that touches the collar. Make skin, hands, eyebrows and garment selection independent of hairstyle. | Swap in both directions, including after reload. Inspect with body masks disabled, then with conservative coverage masks. Look for intersections, unsupported straps, lost skin, pigment changes, hair through collars and foot height changes. Repeat at each detail level. |
| 5. Prove variation | Add independent fat and muscle loss and gain, younger and older adult versions, and cut, shave and regrowth states. Start with the small live control tested in milestone 1. Test the same outfit and motion on a contrasting character. | Show neutral, extremes, combinations, intermediate values and return to the original. Publish the compatible ranges per garment and groom. A third character outside tuning must be able to use the same process, motion and garment without new character-specific code. |
| 6. Package and release | Deliver source, exports, sample performances, import recipes, version history and per-engine results. Keep a working reference build for comparison. | A recipient completes the independent handoff test. Record visual regressions, export validation, resource costs and rights for each deliverable. Release only supported combinations that pass the existing checks and the new motion and import checks. |

## Performance and contact tests

These are part of milestones 2–5. Keep the continuous shot for judging acting. Use short repeatable actions to isolate failures. Save the original take, the driven controls, the matching frames after export and the worst failure with its time and camera. Agree tolerances using repeat variation and the intended screen size before judging a new person.

### Eyes and attention

Supply separate left and right eye pivots, a common gaze target, lid follow, independent blink and squint controls, and a simple eye material that survives export. Keep the tear line, corneal reflection and lid shadow separately adjustable. Look from a hand to a distant face, glance sideways during a head turn and blink while smiling. Compare both eyes from the front and an oblique angle under moving light. Measure where the eyes converge and when the lids meet. Inspect for exposed gaps, lashes entering the eye, sliding pupils or highlights fixed in the skin texture. Repeat with enhanced materials disabled to isolate geometry.

### Timing and speech

Keep the recorded performance, audio clock and timed facial controls together. Document which controls a new voice track can replace while preserving expression, gaze and head motion. Compare the same sentence spoken neutrally and with a smile, then try a second sentence with different timing. Check anticipation, pauses, breath, lip seals, tongue contacts and the release back to listening. Sample between authored keys and at different playback rates. Record drift against the audio and sudden motion at the lip corners, cheek lining and jaw. If stills look right and playback feels wrong, compare timing on the same rig before changing anatomy.

### Hands, feet and props

Deliver articulated fingers and thumbs, open and grip poses, hand attachment points, sole markers and contact intervals. Include the chair, a handled prop and a two-handed prop with their dimensions and intended contact points. Push off the seat, release, take two steps, pick up the handle and shift the two-handed grip. Repeat on another build and in boots. Check finger closure, thumb opposition, wrist twist, palm pressure, foot slide, toe roll and penetration at the seat. Log the largest drift during each planted interval and inspect the first free frame. Compare the baked clip with retargeted movement so a solver in the host cannot hide a bad source pose.

### Skin in motion

Shoulder lift, elbow flexion and smiling need the skin to change shape as the skeleton moves. Use corrective shapes for large volume changes and local folds. Let stretching and compression drive finer wrinkle normals and roughness. Separate permanent age lines from expression wrinkles so a crease appears once. Test with detail muted, then under moving light. Compare relaxed, compressed, stretched and relaxed again. A body captured standing already includes gravity, so test whether enabling secondary motion makes it sag twice.

Supply a breathing cycle, seated compression, chair release and abrupt stop as separate examples. Compare ordinary skinning, corrective shapes and optional soft-tissue motion on identical poses. Review volume at the shoulders, abdomen, hips and thighs, pressure under clothing and how long motion takes to settle. Check for a pop when a contact ends or the detail level changes. Keep the best non-simulated results available for basic playback.

### Clothing and the NVIDIA experiment

Fit the pattern, size, seams and allowance for movement first. Each garment needs a visible mesh, skin weights, shape adjustments, layer order, covered regions and compatible body ranges. Loose panels can also carry a simpler simulation mesh, attachment weights, thickness, material parameters and a mapping back to the visible surface. A fitted swimsuit needs different support from a loose parka. Keep a usable skinned version of both.

The likely research match is [Neural Deformable Optimizer (NeDO)](https://zhoujingyu.com/nedo/) with [Divide and Truncate (DAT)](https://ankachan.github.io/Projects/DAT/). NeDO iteratively solves the deformation. DAT limits motion to prevent crossings. The [reference implementation](https://github.com/zhojyu/nedo) lists Linux with an NVIDIA GPU and CUDA 12 as its tested setup. Treat it as a candidate for offline drape, collision testing and generating corrective shapes. Real-time support in a particular engine requires a separate demonstration.

Compare the same coat as a skinned asset, with corrections learned from offline simulation, and with live simulation where available. Stress the seated hem, armpit, crossed arms, collar and abrupt stop. Measure penetration depth, visible area, duration, settling and cost on the final rendered garment. Check initial fit and body self-contact as well as the solver. If the offline benefit survives export, everyone can use it. If only live simulation wins, document the host requirements and retain the simpler version.

### Hair that can change

Use the styled portrait and isolated hair turnarounds to constrain the part, silhouette, clump direction and ends. Bind editable guides to the clean scalp. A generated hair volume cannot determine every hidden root. Preserve the observed hairline and map density, curl, length and colour independently. Attach beard roots to moving facial skin, brows to the brow region and lashes to lid edges. Remove baked hair shadows and beard pigment that would survive shaving.

Start with a short crop, a loose cut and a tied style. Test winds, head turns, blink, jaw opening, a collar and a hat. For growth, store length by region and provide compatible guide shapes at several lengths. A cut changes the length history. Combing changes direction. A ponytail needs a new guide arrangement. Check a shave, regrowth, trim and reload sequence. Compare close strands with portable cards at the same screen size.

## How much can change live

Real-time customisation can mean moving an existing slider or solving a new character while the game runs. The difference matters to teams taking the assets away.

| Option | What the player sees | Cost and limits for the recipient |
| --- | --- | --- |
| Fitted presets | A change on selection, at a rest point or between scenes. Each state can have its own silhouette, joints, garment size and groom. | Easiest to verify and import. Extra variants cost storage and an exposed swap can pop. |
| Matched live shapes | Smooth change while moving. The same value drives the body, sleeves and any affected equipment. | Requires compatible shapes on every affected mesh and detail level, plus a small amount of host wiring. Extra shapes cost memory. Interpolated fits and combined poses can collide between clean endpoints. |
| Continuous refitting | Large changes can alter proportions, joints, clothing support and how hair rests on the body while visible. | Requires a solver or a much larger set of prepared states, live collision updates and animation adjustments. Cost and visual stability depend on the host. A mesh file alone cannot provide this behaviour. |

**Recommendation.** Ship fitted presets and design for matched live shapes from the first sleeve test. Offer each live control over a range that works with the selected outfit. Export endpoints, any required intermediate corrections, bindings and limits. If a change exceeds a limit, expose the next fitted size or a clear incompatibility. Let the host choose when to swap. Keep a saved recipe so the same person can be rebuilt later.

**Example.** As an arm gains muscle, the skin expands and the fitted sleeve follows. At a bent elbow the sleeve may need an additional correction. A padded coat might barely change outside, while its inner collision surface must expand. Test the moving elbow halfway through the slider, then reverse it. Doing this with one arm and two garments tells us more about portability than preparing a hundred body variants.

Use generated variations as targets registered to the same neutral person. Hold camera, pose, scale and identity landmarks steady. Test low, neutral and high muscle against low, neutral and high body fat, including mixed cases. Separate skeletal frame from tissue distribution. Check that changing muscle leaves leg length and foot contacts intact. Treat a requested change in stature as a new fitted skeleton until live retargeting is demonstrated.

For age, compare younger, current and older adult designs with a shared identity. Separate facial volume, skin texture, hands, hairline, greying, posture and performance. Allow the artist to choose which change together. Test identity in motion and under a different light. Childhood proportions would need their own anatomy and rig study.

## What “game ready” means here

Agree on reference hardware, camera distance, resolution, target frame rate and number of visible characters before setting budgets. Publish the measured results for dialogue, normal gameplay and distance. Include triangles, joints and influences, active shapes, texture and mesh memory, draw calls, import size and the time spent on deformation, hair and cloth. Compare transitions between levels during the camera move.

Use the [per-target results table](character-portability.md#evidence-for-each-release). Compare the same frames in Blender, the viewer and each clean import. Track geometry and contact errors separately from material differences. A missing driver can leave the supplied clip looking perfect and the animator's next clip broken. The handoff test catches that failure.

Scale the library once a second person can use the same rig controls, outfit and performance and a second team can use the download independently. Spend on additional captures according to the failures that remain.
