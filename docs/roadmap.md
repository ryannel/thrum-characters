# From references to portable characters

Build reusable sculpting technology, starting with humanoids. A developer should be able to take a character into another engine, change its appearance and animate it without our pipeline.

| Phase | Result |
| --- | --- |
| [1. Sculpting foundation](#phase-1-sculpting-foundation) | A reusable surface solver and early evidence about rigging and portability |
| [2. Human reference generation](#phase-2-human-reference-generation) | Consistent turnarounds, depth, normals and skin references |
| [3. Full-body sculpting](#phase-3-full-body-sculpting) | Three development sculpts and an independent test on two new people |
| [4. Animation topology and rigging](#phase-4-animation-topology-and-rigging) | One editable body and face rig with 52 facial controls |
| [5. Skin, textures and materials](#phase-5-skin-textures-and-materials) | Continuous skin that holds up in motion and close-up |
| [6. Animation and performance](#phase-6-animation-and-performance) | A character rises, walks and speaks as the camera moves in |
| [7. Body transformation and ageing](#phase-7-body-transformation-and-ageing) | The same identity across builds and ages |
| [8. Hair and grooming](#phase-8-hair-and-grooming) | Editable hair that can move, grow and change |
| [9. Clothing and accessories](#phase-9-clothing-and-accessories) | Swappable outfits from swimwear to winter gear |
| [10. Portable character delivery](#phase-10-portable-character-delivery) | A kit another team can use independently |
| [11. Production and scale](#phase-11-production-and-scale) | Measured throughput and repeatable production on new identities |

“Complete Phase 3” covers the unfinished work in that phase. “Complete task 3.2” covers one checkbox. “Next task” means the first ready unchecked task. Record blockers and continue independent work within the requested scope. Skip deferred tasks unless explicitly requested.

## One place to review the work

Use the [shared viewer](http://127.0.0.1:5204/compare/?view=front&joined=) so the user and agent can inspect the same result. It currently covers [head studies](../proof/80-surface/README.md#look-at-the-same-surface). Extend it as new results need review.

- Check off a demonstrated result with a short finding and a stable link to the exact comparison or measurements. Keep the replay command and output in `proof/`. An experiment can rule out an approach. A failed deliverable stays open.
- Make routine work scripted. Approved inputs must replay offline without credentials, new AI calls or agent review. A missing input should be identified without triggering generation. Use authorised AI for gaps and maintain [skills and handoff notes](sculpt-pipeline.md#skills-and-handoff-for-fresh-agents) alongside the work.
- Track [rights](provenance.md#open-character-releases), build time and cost per accepted result, including failures, from the first study. Respect the [build budget](../AGENTS.md). Keep private inputs local and publication checks intact.

## Phase 1. Sculpting foundation

[Seven static heads](../proof/80-surface/HANDOFF.md) export successfully. None of the 70 fitted views passed the strict depth check. Preserve what works and expose the limitations. Keep other asset categories out of scope beyond one small test.

- [ ] **1.1 · Establish the baseline.** Compare the seven selected heads with the [shared recipe](../proof/80-surface/checks/runs/holdout/land/common.csv). Establish tolerances for coverage, depth and relief alongside a blind likeness comparison before changing the solver.
- [ ] **1.2 · Ten views to a sculpt.** Demonstrate one repeatable path from a reference sheet through depth and normals to a reloaded 3D sculpt. Check the result against the saved baseline and expose any visible regression.
- [ ] **1.3 · Shared review.** Reopen a reported defect in a fresh session and compare a fix at the same spot, even after newer builds exist.
- [ ] **1.4 · Separate anatomy from reconstruction.** Reconstruct a simple object with the [shared solver](sculpt-pipeline.md#first-engineering-brief) without human landmarks. Use a withheld view to distinguish recovered detail from features the starting mesh already supplied. Check for head regressions.
- [ ] **1.5 · Test likeness in motion.** Compare a refined head with its animated and reimported versions through a blink, smile and neck turn. Check transfer on a second head before choosing production topology.
- [ ] **1.6 · Test portable animation.** Reuse [a small moving sample](character-portability.md#one-source-and-a-small-common-test) in plain Three.js and Godot. Show which body, face and removable part controls remain editable after import.
- [ ] **1.7 · Test native Thrum playback.** Compare the same sample against the current engine. Record skeletal and facial results separately and draft [Thrum requests](character-portability.md#draft-requests-for-the-thrum-repository) for demonstrated gaps.
- [ ] **1.8 · Improve iteration speed.** Compare fresh builds, unchanged replays and one edit at equivalent quality. Consider Rust where [profiling justifies it](sculpt-pipeline.md#fast-iteration-and-batch-production).

Keep the rig and import trials small. Carry their findings into production. General topology discovery and full engine support can wait.

## Phase 2. Human reference generation

Start with Nano Banana and the [fixed panel layout](full-character.md#standard-panel-layout). Use realistic colour references and preserve the original skin evidence for Phase 5. Flag failed slots without adding ad hoc angles.

- [ ] **2.1 · Pilot the body turnaround.** Take one fictional adult from portrait to a full-body sheet in opaque athletic swimwear. Can the sheet preserve identity, pose and natural proportions without misleading clothing pressure?
- [ ] **2.2 · Test the camera scales.** On [known geometry](full-character.md#5-first-experiment--does-the-middle-view-earn-its-cost), compare body views alone, dedicated head views and shoulder overlap. Show what each contributes before funding the complete set.
- [ ] **2.3 · Complete one reference set.** Take the successful pilot through the standard sheets, including a ten-view head, hands, feet and skin detail. Show that the same person is recognisable across scales.
- [ ] **2.4 · Prepare the reconstruction inputs.** Produce registered colour, depth, normals and masks. Demonstrate offline replay and recovery from a rejected panel without repeating accepted work.

## Phase 3. Full-body sculpting

Develop on **three contrasting characters**, beginning with the pilot. Reserve **two genuinely unseen identities** for the frozen process. All [seven existing heads](../proof/80-surface/holdout/README.md) have informed development.

- [ ] **3.1 · Recover a neutral body.** Compare the pilot’s fit with the intended proportions. Keep garment pressure out of anatomy and distinguish observed surfaces from inferred ones.
- [ ] **3.2 · Preserve the face.** Join head, neck and shoulders. Compare the integrated sculpt with the dedicated head at equal close-up size.
- [ ] **3.3 · Complete the first sculpt.** Resolve hands, feet, wrists and ankles. Show a continuous whole person and expose the worst remaining defect before expanding the cast.
- [ ] **3.4 · Establish repeatability.** Bring two more development characters through capture and sculpting. Demonstrate one shared process and compare quality across all three.
- [ ] **3.5 · Test two unseen people.** Freeze capture, rejection and retry rules, solver, quality thresholds and budget before seeing either case. Preserve both first attempts. Report what transferred without tuning and which failures require a new revision.

## Phase 4. Animation topology and rigging

Use the early transfer results and [rigging studies](playable-character.md#the-first-three-investigations) to choose the production mesh. Keep the sculpt as the likeness reference.

- [ ] **4.1 · Animation topology.** Preserve silhouette and fine detail on an animation mesh with stable UVs and attachment points. Compare the reimport with the sculpt.
- [ ] **4.2 · Body rig.** Deliver an editable skeleton and skin weights that preserve joint volume and hand and foot placement through demanding poses.
- [ ] **4.3 · Eyes and mouth.** Demonstrate convincing gaze, lid closure and contact between lips, teeth and tongue through jaw movement.
- [ ] **4.4 · Expression references.** Build smile and open-jaw sculpts from expression references and compare the resulting motion with the existing rig. Which better preserves the person through the transition?
- [ ] **4.5 · Facial rig.** Verify all 52 [named facial controls](faces.md) individually and in combination on the exported full-body character. Show that the rig transfers to another build.

## Phase 5. Skin, textures and materials

- [ ] **5.1 · Whole-body skin.** Recover [continuous skin](full-character.md#complete-skin-across-outfit-changes) from the character’s own references. Show how hidden regions were completed and preserve distinctive markings.
- [ ] **5.2 · Surface detail.** Preserve fine relief and regional skin response at close range under changing light without duplicating sculpted detail.
- [ ] **5.3 · Eyes, mouth and nails.** Check these materials in motion and compare the exported appearance with the authoring view.
- [ ] **5.4 · Dynamic skin.** Show wrinkles, stretch, compression and soft tissue settling during movement. Compare with the portable appearance when extra shading features are unavailable.

## Phase 6. Animation and performance

- [ ] **6.1 · Rise and walk.** Show believable weight transfer, hand release and planted feet with both root motion and in-place playback.
- [ ] **6.2 · Dialogue.** Animate a spoken line with coordinated gaze, expression and mouth contacts. Change the line without rebuilding the face.
- [ ] **6.3 · Interaction.** Combine speech and gestures with believable prop contact and movement over uneven ground.
- [ ] **6.4 · First performance.** Deliver the [continuous chair-to-close-up take](playable-character.md#the-shot-that-decides-whether-this-works) in an easy local Three.js demo. Compare matching moments in Thrum and Godot and record gaps.

## Phase 7. Body transformation and ageing

- [ ] **7.1 · Body composition.** Gain and lose weight and muscle independently while preserving identity, skeletal proportions and movement.
- [ ] **7.2 · Frame and stature.** Change height and limb proportions. Show what happens to reach, contacts and animation reuse.
- [ ] **7.3 · Age.** Make the same person recognisable in younger and older adult performances.
- [ ] **7.4 · Live changes.** Establish which transformations [work during motion](playable-character.md#how-much-can-change-live), their cost and when a fitted variant is needed.

## Phase 8. Hair and grooming

- [ ] **8.1 · Scalp hair.** Turn styled references into editable, interchangeable hairstyles that preserve the hairline and silhouette.
- [ ] **8.2 · Facial hair.** Show beard, brows and lashes following expressions without drifting or leaving baked shadows.
- [ ] **8.3 · Growth and grooming.** Grow, trim, shave and restyle hair. Demonstrate that changes survive saving and reloading.
- [ ] **8.4 · Hair motion.** Show movement, collision and settling during the performance. Compare playback with and without simulation.

## Phase 9. Clothing and accessories

- [ ] **9.1 · Outfit swaps.** Change between swimwear and a fitted outfit on different builds. Verify that removing clothing restores the underlying body and skin.
- [ ] **9.2 · Winter gear.** Fit layers, footwear and accessories. Show how they interact with hair and the moving body.
- [ ] **9.3 · Changing fit.** Establish how far body shape can change during playback before an outfit needs refitting.
- [ ] **9.4 · Cloth motion.** Compare clipping, movement and cost with simulation enabled and disabled. Assess the [NVIDIA option](playable-character.md#clothing-and-the-nvidia-experiment) where supported.
- [ ] **9.5 · Customised performance.** Replay the same take in swimwear and winter gear with different hair and body shapes. Inspect contacts and settling across the swaps.

## Phase 10. Portable character delivery

Deliver [assets and examples](character-portability.md). The host owns gameplay and runtime simulation. Design for Unity and Unreal throughout. Their editor checks remain required for verified support and deferred until explicitly requested.

- [ ] **10.1 · Editable kit.** Package Blender source, portable exports, clips, parts and redistribution terms from one revision. Include Unity and Unreal variants.
- [ ] **10.2 · Native Thrum.** Verify the complete character against the current engine. Demonstrate supported behaviour and turn confirmed gaps into [reproducible feature requests](character-portability.md#draft-requests-for-the-thrum-repository).
- [ ] **10.3 · Independent imports.** Compare the standalone Three.js demo and a clean Godot import with the original take. Record what works directly and what needs setup.
- [ ] **10.4 · Runtime budgets.** Establish [quality and performance limits](playable-character.md#what-game-ready-means-here) for dialogue, gameplay and crowds, including detail transitions.
- [ ] **10.5 · Animator handoff.** Have another person change dialogue, retarget a walk and swap clothing without our pipeline.
- [ ] **10.6 · Unity · deferred.** Verify the kit and edits in a clean Unity project. Record the tested version and any losses.
- [ ] **10.7 · Unreal Engine · deferred.** Verify the same kit and edits in a clean Unreal project. Record the tested version and any losses.

## Phase 11. Production and scale

- [ ] **11.1 · Reusable library.** Assemble a new character from reusable body, wardrobe, grooming and performance assets. Expose incompatible choices before building.
- [ ] **11.2 · Automated review.** Show which failures the scripts reliably catch and which still require judgement. Make failed cases inspectable in the shared viewer.
- [ ] **11.3 · Batch production.** Measure accepted characters per machine-hour, peak memory and cost including retries. Demonstrate recovery from interruption.
- [ ] **11.4 · Fresh-agent handoff.** Verify that the [skills and project context](sculpt-pipeline.md#skills-and-handoff-for-fresh-agents) let a new agent reproduce, diagnose and extend a build from a clean checkout.
- [ ] **11.5 · End-to-end transfer.** Test fresh identities beyond the sculpt holdouts through rigging, wardrobe, animation and delivery. Report first-pass quality, intervention and cost per accepted kit.
