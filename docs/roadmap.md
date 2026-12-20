# From ten views to a portable character

**A phase is a group of tasks. Each task is one checkbox.** Ask for either by number. Track progress here and use the linked studies for technical detail.

> Complete Phase 1 of docs/roadmap.md.

> Complete task 01 of docs/roadmap.md.

| Phase | Tasks |
| --- | --- |
| [Phase 1. Sculpting](#phase-1-sculpting) | 01–05, including 01a |
| [Phase 2. Face](#phase-2-face) | 06–10 |
| [Phase 3. Body](#phase-3-body) | 11–15, including lettered tasks |
| [Phase 4. First performance](#phase-4-first-performance) | 16–20 |
| [Phase 5. Customisation](#phase-5-customisation) | 21–31 |
| [Phase 6. Production](#phase-6-production) | 32–38 |
| [Phase 7. Deferred editors](#phase-7-deferred-editors) | 39–40 |

**For a phase**, resume at its first unfinished task. Work in order, updating each checkbox with evidence as you go. If blocked, continue with independent tasks in that phase. Stop at the phase boundary and report results and remaining blockers. A phase is complete when all its tasks are checked.

**For a task**, complete only that checkbox and stop. “Do the next task” means the first ready unchecked task. Keep phase and task numbers stable when the plan changes.

| Milestone | What you can see |
| --- | --- |
| 01 · First sculpt | A clay model beside its ten reference views, with a repeatable build. |
| 20 · First performance | One person rises from a chair, walks and speaks as the camera moves into a close-up. |
| 31 · Customisation | The same take in swimwear and winter gear, with different hair and a changing body. |
| 38 · Handoff | Another team edits and animates the kit without our pipeline. |

## One place to review the work

**[Open the local viewer](http://127.0.0.1:5204/compare/?view=front&joined=)** · [Launch instructions and private inputs](../proof/80-surface/README.md#look-at-the-same-surface)

Today this opens the seven heads. Extend that review experience across all seven phases, starting in 01a. Keep one local starting page where the user and agent can choose a task, character and build, see what changed, and open the same result. The roadmap tracks progress. The viewer is where both people and agents assess the work.

**Report a bug.** Select the problem in the viewer, mark the spot or frame and copy the review link. The agent opens it, verifies the asset revision and checks the same area. After a fix, return a comparison with the original on one side and the candidate on the other. The original link must still reproduce the fault.

| Phase | What to inspect together in the viewer |
| --- | --- |
| 1 · Sculpting | Switch between the source panel, depth, normals and reloaded mesh. Keep camera and zoom fixed while comparing builds and inspecting errors. |
| 2 · Face | Scrub the same expression or syllable on the reference and rig. Inspect eyelids, lip seals and teeth at the marked frame. |
| 3 · Body | Select a sheet and panel, then compare the source, masks, skin maps and rotating body. Toggle inferred regions and inspect seams at the same scale. |
| 4 · First performance | Play and scrub the reference take beside matched captures from Three.js, Thrum and Godot. Mark a missed contact or timing difference. |
| 5 · Customisation | Hold the pose and camera while changing one body control, garment, groom or simulation setting. Replay the exact transition that clips. |
| 6 · Production | Compare quality, time, memory and failures across a batch. Open the affected character and build directly from a failed check. |
| 7 · Deferred editors | Compare recorded Unity and Unreal imports with the reference at matching frames. Label untested features and missing evidence explicitly. |

Add each capability when its task first needs it. Follow the [shared review requirements](sculpt-pipeline.md#shared-review-requirements) for reproducible links and offline evidence.

## How to close a task

- Follow the list in order. If a prerequisite is missing, record **Blocked**, the exact missing input and the next useful action beside the item. Finish any independent checks within that item. Body studies can start independently of face work. Leave deferred editor tasks until explicitly requested.
- Build each capability into the scripted pipeline. Use approved evidence and record rights before spending on captures. Keep private captures local. Plan any new AI work with its cost and use only authorised calls. A replay of approved inputs must need zero new AI calls or agent reviews. Follow the [build budget](../AGENTS.md). Keep preview output separate from publication.
- Save the command, output or private asset key, matched comparison, worst failure, timings, peak memory and AI cost under `proof/` as applicable. Inspect the exported asset in the relevant view or motion. Include a short replay example for the next person. Add or test a [specialist skill](sculpt-pipeline.md#skills-and-handoff-for-fresh-agents) when a recurring judgement needs one.
- Open the result in the [shared viewer](#one-place-to-review-the-work) and verify the link reopens what you saw. For nonvisual work, show the measured result or failure in the same place. Mark `[x]` only when the stated result is demonstrated. Append the date, review link and one-line finding on that item. An experiment can conclude that a method lost. Keep a failed delivery open. If the work needs another prompt, add a focused follow-up such as `03a` with its own finish line.

## Phase 1. Sculpting

**Starting point.** [Seven static heads](../proof/80-surface/HANDOFF.md) already exist. The shared recipe passed topology and export checks, but [none of 70 views](../proof/80-surface/checks/runs/holdout/land/common.csv) passed the strict whole-view depth test. The [capture tools](../proof/80-surface/README.md#new-portrait) and [offline solver](../proof/80-surface/heads.py) cover parts of the path. The earlier animated actors use different meshes. Keep the [shared solver](sculpt-pipeline.md#where-the-sculpt-ends-and-the-character-begins) independent of human anatomy from 01 onward.

- [ ] **01 · Turn ten reference views into an inspectable sculpt.** Give the user one scripted entry point from Orla’s reviewed ten-view sheet through depth and normal generation or reuse, registration and fitting to a clay GLB. Open the reloaded mesh beside all ten views. Show the map requests a fresh run needs, then replay saved inputs offline with matching results, per-view errors and elapsed time. Show that a mismatched map is rejected.
- [ ] **01a · Reproduce a reported bug in the same viewer.** Extend the [head viewer](../proof/80-surface/README.md#look-at-the-same-surface) into the common review entry point. Register 01 and one earlier build. Mark a visible defect, copy the link and reopen it in a fresh session after changing the default build. Verify the same export, camera, crop, overlay and measurements. Compare the candidate at that spot and test a missing asset. Keep the existing head links working.
- [ ] **02 · Prove the same reconstruction works beyond heads.** Render the [asymmetric test object](sculpt-pipeline.md#first-engineering-brief) locally with a recess, thin edge and opening. Test how much the shared path recovers without human landmarks. Show a held-out angle, a conflicting input and what geometry was inferred. Recheck Orla after separating human assumptions.
- [ ] **03 · Improve one measured sculpt defect.** Trace Arun’s shallow ear fold or another visible failure from the reference through registration, fitting and export. Compare the candidate and baseline in matched clay views and on a second head. Report coverage, fine relief and normal losses alongside gains. Keep the better shared recipe.
- [ ] **04 · Make sculpt iteration faster.** [Benchmark](sculpt-pipeline.md#fast-iteration-and-batch-production) a cold solve, unchanged replay and single edited view. Remove the largest measured source of wasted time. Compare elapsed time, memory, invalidation and geometry against a clean solve. Test Rust if the measured bottleneck warrants it. Retain the baseline if the improvement falls within measurement noise or harms quality.
- [ ] **05 · Take a new portrait to a reviewed turnaround.** Use a permitted portrait and the [capture workflow](../proof/80-surface/README.md#new-portrait). Check identity, pose, illumination and missing angles, isolate a rejected observation and resume from an approved replacement. Deliver a ten-view input accepted by 01, its rights record, cost and a tested capture-review skill for ambiguous cases.

## Phase 2. Face

Use the [face investigations](playable-character.md#the-first-three-investigations) and [previous lighting comparisons](../proof/63-lighting/README.md). Keep the dense neutral as the reference for every expression.

- [ ] **06 · Put the sculpt on an animation mesh.** Transfer Orla’s likeness and fine detail to stable topology. Compare the sculpt, neutral rig and reimported asset at equal face size through blink, jaw opening, neck turn and return to rest. Repeat on Arun without person-specific fixes.
- [ ] **07 · Make eyes track and blink convincingly.** Fit eye surfaces, lid contact, wet line and lashes. Show close-ups looking near, far, up and sideways with a blink and moving light. Check convergence, intersections, catchlights and return to rest.
- [ ] **08 · Test a smile sculpt against the existing rig.** Use Mara’s saved smile and open-jaw views to fit posed surfaces after removing head motion. Compare the existing and candidate smile ramps through speech and back to neutral. Show cheek lift, asymmetry, lips and tooth exposure. Record which method to keep and why.
- [ ] **09 · Make a changeable line of dialogue.** Anchor upper teeth to the skull and lower teeth to the jaw. Fit gums, tongue and mouth lining for speech. Animate “Maybe we can meet at five” from permitted audio, then change the line. Inspect lip seals, lower lip to teeth, tongue contacts and audio timing from front and profile.
- [ ] **10 · Restore expression range and moving skin.** Map the existing facial controls onto the new rig. Play a laugh, frown, asymmetric smile and speech with brow and gaze changes. Show stretch, compression and wrinkles under moving light, with and without extra shaders. Check neutral recovery and the worst combined poses.

## Phase 3. Body

**Goal.** A complete, textured, rigged adult character whose proportions and skin survive outfit changes. Keep the realistic colour references through the entire process. Use clay for inspecting geometry. Loose clothing and outfit simulation belong in Phase 5.

**Standard input.** Start with Nano Banana and the [fixed panel layout](full-character.md#standard-panel-layout). Every character uses the same six sheets, including the ten-view head from Phase 1. Reuse matching approved sheets. Scripts validate known slots and never choose additional views. Treat the layout as a proposed first version to test.

**What to review first.** Open sheet B in the shared viewer. Check the same adult in opaque athletic swimwear across all eight angles. A selected panel should stay in view when switching between colour, depth, normals and the fitted surface. Flag pressure lines and garment edges so they stay out of the skin fit.

### Reference sheets

- [ ] **11 · Establish the full-body sheet.** Choose a fictional adult with [traceable rights](provenance.md#open-character-releases), an approved portrait and explicit proportions. Test one eight-panel colour turnaround in opaque athletic swimwear with Nano Banana. Compare all angles for identity, posture, seams and pressure. Record the prompt, cost and quality verdict. A failed pilot leaves dependent captures blocked.
- [ ] **11a · Capture the remaining standard sheets.** Use the accepted design for shoulders, head, arms and hands, legs and feet, and regional skin detail. Reuse the approved head when compatible. Show all six indexed sheets and check overlapping regions, anatomical sides, marks and scale. Record any rejected sheet without expanding the recipe.
- [ ] **12 · Turn sheets into registered maps.** Script the fixed crops and corresponding depth and normal passes for the five geometry sheets. Show aligned colour, depth, normals and masks for every geometry slot. Reject a swapped panel and a stale map. Replay from saved inputs offline with no new generation.

### Reconstruction

- [ ] **12a · Measure what the fit can recover.** Render the same grids locally on two [known figures](playable-character.md#3-can-we-recover-the-body-without-copying-a-garment). Hide the target surfaces from the solver. Compare outlines, depth and normals with and without the shoulder sheet. Report held-view error, shape under covered areas and whether the close-up survives assembly.
- [ ] **13 · Build the neutral body.** Fit torso and limbs at the approved scale. Exclude swimwear, pressure lines and their shadows from skin evidence. Reconstruct hidden regions from measurements and the fitted anatomy. Show the textured preview beside the clay geometry, cross-sections and confidence masks.
- [ ] **13a · Join the head, neck and shoulders.** Use the method from 06 to fit this character’s own head and join it using the overlapping views. Compare the standalone and joined faces at equal scale. Check jaw, throat, nape and shoulder contours, colour and normal continuity during a head turn.
- [ ] **13b · Finish hands and feet.** Fit both sides from their detail panels, including digits, nails, palms and soles. Inspect separate fingers, grip clearance, toe alignment and floor contact. Show the wrist and ankle joins under moving light.

### Skin and rig

- [ ] **14 · Build the complete skin atlas.** Project the [character’s own skin](full-character.md#complete-skin-across-outfit-changes) into stable UVs. Fill gaps from regional samples, label inferred areas and preserve unique marks. Change coverage masks and check for blank areas, duplicated freckles, seams and garment shadows.
- [ ] **14a · Build and test the skin materials.** Separate base colour, geometric relief, fine normals, roughness and microdetail. Compare optional displacement and subsurface response under moving light. Verify that pores stay at the right scale and relief is applied once. Check the exported basic material without custom shaders.
- [ ] **15 · Rig the full body.** Fit joints, weights, twist and pose corrections using the [current foundation](../pipeline/base.py) as a control. Save an editable rig and deformation skeleton with units, axes and rest pose. Reimport and test squat, reach, grip, foot placement and neck rotation. Check shoulder volume, fingers and skin continuity in motion.

## Phase 4. First performance

Use one [reference take](playable-character.md#the-shot-that-decides-whether-this-works) and [common import sample](character-portability.md#one-source-and-a-small-common-test). Ship assets and examples. The receiving engine owns gameplay and runtime simulation.

- [ ] **16 · Animate the rise and walk.** Retarget a permitted clip onto 15. Release the hands from the chair, plant both feet, walk, turn and settle. Export in-place and root-motion versions. Show contact drift and verify travel happens once.
- [ ] **17 · Make a small moving export.** Combine that body with a blink, lip closure, removable sleeve and hair card. Preserve names and bindings for the planned Unity and Unreal exports. Export a GLB from editable source. Reopen, scrub and reload it, swap the sleeve and bend the arm through a matched shape change. Save reference frames and control values for imports.
- [ ] **18 · Test native Thrum delivery.** Recheck [Thrum’s current capabilities](character-portability.md#thrum-as-a-first-class-target). Export and cook the supported skeleton, animation and locomotion data. Compare posed vertices and foot contacts to 17. Give each missing feature a reproducible [request draft](character-portability.md#draft-requests-for-the-thrum-repository) and record the actual fallback.
- [ ] **19 · Test a clean Godot import.** Play 17 in a fresh project, retarget another walk and reopen the saved setup. Compare feet, hip height, fingers, face tracks, sleeve and hair transparency. Keep import settings and separate source errors from retargeting losses.
- [ ] **20 · Watch the first complete take in Three.js.** Combine rise, walk, gaze, dialogue and smile in a single camera move into close-up. Deliver a one-command local demo with play, scrub, reset and plain versus enhanced playback. Replay the same take in Thrum and Godot. Show matching frames and label missing features per target.

## Phase 5. Customisation

Keep skin, wardrobe and groom choices independent. Start with fitted presets. Use [live changes](playable-character.md#how-much-can-change-live) within tested ranges. Show what happens at the limit and what requires a refit.

- [ ] **21 · Change weight and muscle independently.** Register lighter, heavier, less muscular and more muscular targets to one identity. Test the nine low, neutral and high combinations, checking circumferences, joint placement, stride and facial identity. Save the recipes and compare with the current athletic control.
- [ ] **22 · Fit a different skeletal frame.** Change stature, limb ratios, hips and shoulders. Refit joints and replay the chair rise, walk and a two-handed prop grip. Document measurement inputs, compatible poses and where a new bind pose is required.
- [ ] **23 · Swap swimwear and a fitted outfit.** Fit a swimsuit, top, trousers and footwear independently of the groom. Change outfits on two builds, including seated and raised-arm poses. Check seams, skin exposure, gaps and pressure. Show that removing a garment restores the original body.
- [ ] **24 · Fit winter layers.** Add a loose jacket and boots with explicit layer order, covered regions and sizing. Swap the jacket during playback. Inspect collar, cuffs and hem through crouching, turning and reaching with simulation off.
- [ ] **25 · Change shape while moving.** Animate muscle and weight through the supported range and back during the rise. Drive matching body and garment shapes. Check intermediate collisions, bent elbows, size limits and save/reload. Compare memory and frame cost with fitted presets.
- [ ] **26 · Test cloth motion and clipping.** Compare the skinned jacket with a simulated or corrected hem through a turn, abrupt stop and seek. Assess the [NVIDIA candidate](playable-character.md#clothing-and-the-nvidia-experiment) against the same clip where supported. Report crossings, cost, host requirements and the portable result with simulation disabled.
- [ ] **27 · Swap scalp hairstyles.** Fit editable guides from styled and isolated hair views. Deliver short, loose and tied styles with portable cards. Compare temples, crown, nape and silhouette under rotating light and during a head turn with a hat and collar.
- [ ] **28 · Groom facial hair, brows and lashes.** Attach roots to moving skin and lid edges. Show clean-shaven, stubble and beard states through blink, smile and speech. Inspect root drift, residual pigment and clipping with the [existing grooming evidence](facial-hair.md).
- [ ] **29 · Grow, cut and restyle hair.** Change regional lengths, comb, trim, shave and regrow. Save halfway and reload. Check continuity, collisions and which changes require switching guide sets. Repeat in wind and after a sudden stop.
- [ ] **30 · Age the same adult.** Compare younger, current and older adult variants under identical light and acting. Separate facial volume, skin, hands, hairline, greying and posture. Confirm likeness in motion and identify which controls can change live.
- [ ] **31 · Replay the customisation demo.** Add independent outfit, hair and fitted body choices to 20. Replay swimwear and winter gear on the same timeline, then stress a live change separately. Test breathing and soft-tissue settling with secondary motion on and off. Record contact failures and per-engine differences.

## Phase 6. Production

- [ ] **32 · Build a second character without code changes.** Reuse the rig controls, outfit, groom and clip on a contrasting identity. Keep a third person outside tuning and test the frozen recipe on them. Compare close-ups, transfers and failures before expanding the cast.
- [ ] **33 · Test interactions beyond the demo.** Move between walking, running, stopping and stairs. Reach for a prop, grip it with both hands and speak while carrying it. Check sockets, contact, uneven ground and independent upper-body motion on both characters.
- [ ] **34 · Budget close-up, gameplay and crowd assets.** Set [reference hardware and scene targets](playable-character.md#what-game-ready-means-here). Export detail levels and measure deformation, materials, cloth, hair, draw calls and memory. Show the camera crossing each transition and document supported crowd sizes.
- [ ] **35 · Package an editable character kit.** Export Blender source, GLB, FBX variants, textures, rigs, clips, modular parts, mappings and presets from one revision. Verify file contents and round trips. Include provenance, redistribution terms and a [compatibility table](character-portability.md#evidence-for-each-release). Mark untested imports explicitly.
- [ ] **36 · Run a production batch.** Agree a cast size, deadline, machine and cost budget. Compare serial and bounded parallel builds, interrupt a worker and include one missing input. Verify recovery, equivalent accepted results within declared tolerances, time to first asset, memory, cost and distinct accepted characters per machine-hour. Repeat the optimisation decision from 04 on the measured bottleneck.
- [ ] **37 · Hand the pipeline to a fresh agent.** Test the [skills and handoff](sculpt-pipeline.md#skills-and-handoff-for-fresh-agents) in a clean checkout. Reproduce the public fixture offline, diagnose a planted error and identify missing private inputs. With approved inputs, resume one edit. Fix gaps and record commands, skill evaluations and quota used.
- [ ] **38 · Hand the kit to an animator.** In a clean project, change the line, retarget another walk and swap the jacket without our solver. Verify the edits survive reopening. Compare the final reference take in Three.js, native Thrum and Godot. Record remaining feature requests, rights and release checks. Keep unsupported claims out of the release.

## Phase 7. Deferred editors

Both targets are required. Prepare their files in 35. Defer editor installation and practical validation until requested. Use the [editor test specifications](character-portability.md#required-editor-checks-deferred).

- [ ] **39 · Validate Unity.** Compare Generic and Humanoid imports, blend shapes, root motion and modular binding in a clean project. Replay the changed line, jacket and retargeted walk. Save version, preset, matched frames and losses.
- [ ] **40 · Validate Unreal Engine.** Import skeletal meshes, animation and morph targets. Test retargeting and modular assembly with the same changed performance. Save version, preset, matched frames and losses. Update the compatibility table for each verified feature.
