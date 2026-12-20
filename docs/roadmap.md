# From ten views to a portable character

Build a general sculpting pipeline. Prove it first with humanoids that another team can edit, dress and animate in its own engine. The first demo follows one character rising from a chair, walking and speaking as the camera moves into a close-up.

| Phase | Tasks | Result |
| --- | --- | --- |
| [1. Sculpting](#phase-1-sculpting) | 01–05 | A reproducible sculpt from references |
| [2. Face](#phase-2-face) | 06–10 | An expressive face that retains its likeness |
| [3. Body](#phase-3-body) | 11–15 | A complete, textured and rigged body |
| [4. First performance](#phase-4-first-performance) | 16–20 | The same take across engines |
| [5. Customisation](#phase-5-customisation) | 21–31 | A character that can change while moving |
| [6. Production](#phase-6-production) | 32–38 | A pipeline and character kit others can use |
| [7. Deferred editors](#phase-7-deferred-editors) | 39–40 | Verified Unity and Unreal imports |

“Complete Phase 1” covers all unfinished tasks in that phase, including lettered tasks. Continue past blockers where work is independent. “Complete task 01” covers one checkbox. “Next task” means the first ready unchecked task.

Choose the approach that best achieves the result. The linked studies give context and options. Keep routine work scripted, fast and reproducible. Use authorised AI only for gaps. Approved inputs must replay offline with zero new AI calls. Respect [asset rights](provenance.md#open-character-releases) and the [build budget](../AGENTS.md). Keep private captures local.

## One place to review the work

Use the [shared viewer](http://127.0.0.1:5204/compare/?view=front&joined=) across phases so the user and agent can inspect the same result and reproduce a reported problem. It currently covers [head studies](../proof/80-surface/README.md#look-at-the-same-surface). Extend it as each new kind of work needs review.

Check off a task when its result is demonstrated. Add a short finding and a link to the exact comparison or measurements. Keep the replay command and output with the evidence in `proof/`. An experiment can rule out an approach. Leave incomplete work open and name the blocker.

## Phase 1. Sculpting

[Seven static heads](../proof/80-surface/HANDOFF.md) already export successfully. None of the 70 views passed the strict depth check. The [shared reconstruction](sculpt-pipeline.md#where-the-sculpt-ends-and-the-character-begins) should work independently of human anatomy.

- [ ] **01 · Ten views to a sculpt.** Turn a reference sheet into depth, normals and an inspectable 3D sculpt. Show that the scripted build replays from saved inputs.
- [ ] **01a · Shared review.** Let a user point out a defect and an agent reopen that exact view and compare a fix, even after newer builds exist.
- [ ] **02 · Beyond heads.** Reconstruct an object without a human template and show what the same process recovers or misses from an unseen angle.
- [ ] **03 · Sculpt accuracy.** Improve a visible defect and check whether the improvement carries to another character.
- [ ] **04 · Faster iteration.** Reduce time to build and revise a sculpt. Compare speed and quality with the baseline. Consider Rust where [profiling justifies it](sculpt-pipeline.md#fast-iteration-and-batch-production).
- [ ] **05 · New identity.** Produce a usable ten-view sheet from a new portrait. Show how to recognise and recover from a failed capture.

## Phase 2. Face

The [motion pilots and refined sculpts](playable-character.md#where-we-are) use different meshes. The goal is to preserve the person we see in the sculpt when they move.

- [ ] **06 · Rig transfer.** Show how closely the exported, moving face preserves the neutral sculpt.
- [ ] **07 · Eyes.** Make gaze and blinks convincing in close-up as the character shifts attention.
- [ ] **08 · Smile.** Compare a [posed 3D reference](playable-character.md#the-first-three-investigations) with the existing rig. Does the smile feel more like this person in motion?
- [ ] **09 · Speech.** Change the spoken line and show believable timing and contact between lips, teeth and tongue.
- [ ] **10 · Expression range.** Show how the face stretches, compresses, wrinkles and relaxes through a range of expressions.

## Phase 3. Body

Start with Nano Banana and the [fixed panel layout](full-character.md#standard-panel-layout). Use realistic colour references throughout. Flag failed panels within the fixed set. Keep extra angles out of the automated workflow. Keep clothing effects separate from the underlying body.

- [ ] **11 · Full-body reference.** Can one turnaround in opaque athletic swimwear preserve a fictional adult’s identity and natural proportions across views?
- [ ] **11a · Reference set.** Complete the six standard sheets for the same person. Show where the overlapping views agree or conflict.
- [ ] **12 · Body maps.** Produce depth and normals that align with the colour panels and reproduce the result offline.
- [ ] **12a · Reconstruction accuracy.** Use known bodies to measure what the references reveal and what the fit has to infer.
- [ ] **13 · Neutral body.** Recover the intended proportions without carrying garment seams or compression into the anatomy.
- [ ] **13a · Head and neck.** Preserve facial likeness and a continuous shoulder and neck transition during a head turn.
- [ ] **13b · Hands and feet.** Show detailed fingers and toes and seamless wrists and ankles in close-up.
- [ ] **14 · Complete skin.** Preserve the character’s own markings and [continuous skin](full-character.md#complete-skin-across-outfit-changes) as coverage changes. Identify inferred areas.
- [ ] **14a · Skin materials.** Show that skin colour and fine relief hold up under changing light after export.
- [ ] **15 · Body rig.** Deliver an editable full-body rig that retains volume and skin continuity through demanding poses.

## Phase 4. First performance

Use the [same take](playable-character.md#the-shot-that-decides-whether-this-works) to judge each target. Deliver assets that work in the receiving engine. Gameplay belongs to the host.

- [ ] **16 · Movement.** Animate the rise and walk with convincing weight transfer and stable hand and foot contacts.
- [ ] **17 · Portable sample.** Reopen an exported character with body and facial animation intact and change a wearable part.
- [ ] **18 · Thrum.** Demonstrate native playback from the first moving sample. Turn verified gaps into [reproducible feature requests](character-portability.md#draft-requests-for-the-thrum-repository).
- [ ] **19 · Godot.** Show what survives import and retargeting in a clean project.
- [ ] **20 · Three.js demo.** Make the complete take easy to run locally. Compare it with Thrum and Godot and show any losses.

## Phase 5. Customisation

Keep body, outfit and grooming choices independent. Show which changes [work live](playable-character.md#how-much-can-change-live) and which need a newly fitted asset.

- [ ] **21 · Body composition.** Gain and lose weight and muscle independently while preserving identity and movement.
- [ ] **22 · Proportions.** Change stature and build while keeping the character’s reach and footing believable.
- [ ] **23 · Outfit swaps.** Switch between swimwear and a fitted outfit without damaging the underlying skin or fit.
- [ ] **24 · Winter layers.** Show layered clothing fitting and moving together through the performance.
- [ ] **25 · Live changes.** Change body shape during motion and establish the range over which clothes still fit.
- [ ] **26 · Cloth movement.** Compare clipping, motion and cost with and without simulation. Assess the [NVIDIA option](playable-character.md#clothing-and-the-nvidia-experiment) where available.
- [ ] **27 · Haircuts.** Swap distinct hairstyles while preserving the hairline and natural movement.
- [ ] **28 · Facial hair.** Show beard, brows and lashes following expressions without visible drift.
- [ ] **29 · Grooming.** Grow, trim, shave and restyle hair. Show the result survives saving and reloading.
- [ ] **30 · Age.** Make the same person recognisable in younger and older adult performances.
- [ ] **31 · Integrated demo.** Replay the take in swimwear and winter gear with different hair and body shapes. Show how skin, hair and cloth settle.

## Phase 6. Production

- [ ] **32 · New characters.** Demonstrate that the same process, outfits and performance transfer to unseen identities without bespoke fixes.
- [ ] **33 · Interaction.** Show convincing contact with props and uneven ground during movement and speech.
- [ ] **34 · Runtime cost.** Establish [quality and performance limits](playable-character.md#what-game-ready-means-here) for dialogue, gameplay and crowds.
- [ ] **35 · Character kit.** Deliver editable source and portable exports with redistribution terms and [verified compatibility](character-portability.md#evidence-for-each-release). Prepare Unity and Unreal variants now.
- [ ] **36 · Batch production.** Measure accepted characters per machine-hour and cost per character, including failures and recovery.
- [ ] **37 · Agent handoff.** Provide the [skills and context](sculpt-pipeline.md#skills-and-handoff-for-fresh-agents) a fresh agent needs to reproduce, diagnose and extend a build without this conversation.
- [ ] **38 · Animator handoff.** Have another person change dialogue, retarget a walk and swap clothing in a clean project without our pipeline.

## Phase 7. Deferred editors

Both targets are required. Defer installation and [editor validation](character-portability.md#required-editor-checks-deferred) until requested.

- [ ] **39 · Unity.** Verify the kit and the animator’s edits in Unity. Document what works and any losses.
- [ ] **40 · Unreal Engine.** Verify the same kit and edits in Unreal. Document what works and any losses.
