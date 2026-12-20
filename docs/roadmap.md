# From references to portable characters

An animator should be able to take one of our characters into their own game, change how they look and give them a new performance. We want that quality across a whole cast at a cost that makes iteration practical.

**Our production focus is complete humanoids.** Reuse existing heads and close-ups as identity references. Standalone head builds are out of scope.

“Complete Phase 3” asks for the outcome of that phase. “Complete task 3.2” asks for one result in the context of its phase. “Next task” means the first ready unchecked core task. Choose the most effective route. The checkboxes track results and can share work. The linked studies explain what we know and what we’ve tried. Phases 1–10 cover the core product. Leave Phase 11 and deferred editor checks until explicitly requested.

[1 Sculpting](#phase-1-sculpting-foundation) · [2 References](#phase-2-human-reference-generation) · [3 Full body](#phase-3-full-body-sculpting) · [4 Rigging and animation](#phase-4-rigging-and-animation) · [5 Skin](#phase-5-skin-textures-and-materials) · [6 Showcase](#phase-6-performance-showcase) · [7 Hair](#phase-7-hair-and-grooming) · [8 Clothing](#phase-8-clothing-and-accessories) · [9 Delivery](#phase-9-portable-character-delivery) · [10 Scale](#phase-10-production-and-scale) · [11 Stretch goal](#phase-11-body-transformation-and-ageing-stretch-goal)

## Five development characters and two holdouts

**Can the process work on someone we didn’t design it around?** We develop on **Orla, Arun, Mara, Ivar and Ren**. We reserve **Sanaa and Lev** for testing. We [already know their faces](../proof/80-surface/holdout/README.md), so the test is specific to each phase. We want to see how well that phase’s method works before anyone has tailored it to either of them.

Phase 1 is the only exception. It explores one development character, a building and a dragon. From Phase 2 onwards, including the stretch goal if undertaken, each phase ends with the same test.

1. **Develop on the five.** Start small where useful. Choose and refine the method on these characters and demonstrate the phase outcome on all five.
2. **Freeze the method and test both holdouts.** Before trying either, record the version, recipe, success criteria and budget. Run that same method on Sanaa and Lev using each character’s own inputs. Save both first attempts before making any fixes.
3. **Show what transferred.** Link both first results in the shared viewer, including failures. Explain where the method needed help. Test shared fixes on the development cast and show any reruns separately. A repair can make the asset usable without changing the first result.

For example, Phase 2 ends by generating Sanaa’s and Lev’s references with the chosen recipe. In Phase 3 we return to the five to develop the sculpting method. Only once it’s frozen do we use Sanaa’s and Lev’s approved references to sculpt them.

## One place to review the work

The user and agent should be able to open the [same result](http://127.0.0.1:5204/compare/?view=front&joined=), point to a problem and see what changed. The [viewer](../proof/80-surface/README.md#look-at-the-same-surface) currently covers heads. Extend it as each phase needs it.

Check off demonstrated outcomes here with a short finding and a link to the exact comparison or measurements. Keep the replay command and output in `proof/`. An experiment may rule out an approach. Leave blocked results open, explain what’s missing and continue independent work within scope.

Script repeatable work so approved inputs replay offline without new AI calls or agent review. Use authorised AI where it adds value. Keep [agent context](sculpt-pipeline.md#skills-and-handoff-for-fresh-agents), [rights](provenance.md#open-character-releases) and cost per accepted result current as the pipeline grows. Respect the [build budget](../AGENTS.md), private inputs and publication checks.

**Generation budget.** Use the existing Nano Banana quota first. Account for rejected renders and retries when estimating a batch. If the quota runs out, discuss costs before switching providers or renting compute. A licensed open-weight workflow is an option to evaluate on quality, throughput and total cost.

## Phase 1. Sculpting foundation

**Decide how far depth and normal sculpting can generalise, and design the code around what we learn.** We want to keep building people without making it harder to support other subjects later. The [seven heads](../proof/80-surface/HANDOFF.md) show what works for faces. We still need to learn how much of that success depends on knowing what a face looks like.

Use the same starting experiment for each subject. Create a ten-view turnaround, derive depth and normals and attempt a rough sculpt. Workarounds are welcome. Show what failed and what the workaround contributed in the [shared review](#one-place-to-review-the-work). An explained failure can settle the question without a polished sculpt.

- [ ] **1.1** What breaks when we take one development character from a head to a full body?
- [ ] **1.2** How well does the same approach recover a building’s flat surfaces, edges and openings?
- [ ] **1.3** What does a dragon reveal about unfamiliar anatomy, overlapping forms and thin features?
- [ ] **1.4** Is general-purpose sculpting viable? Use the three trials to explain what transfers, where subject knowledge helps or becomes essential, and what remains beyond reach.
- [ ] **1.5** The [shared code](sculpt-pipeline.md#first-engineering-brief) supports what proved reusable across the trials. A contributor can add support for another subject without taking on human-specific assumptions.

## Phase 2. Human reference generation

**Find the repeatable set of reference images that gives us the best full-body sculpt and skin textures.** The number of images, angles, framing, resolution and layout are all open. The [body study](../proof/65-body-study/README.md) left only about 82 pixels across the mouth and garment folds looked like anatomy. More images could reveal missing detail or introduce contradictions between views.

Start with Nano Banana and keep the base hairless until Phase 7. Judge [candidate sets](full-character.md#choosing-the-reference-set) by what we can recover from them. Rough sculpts and texture samples are enough to guide this decision. Phase 3 and Phase 5 take them to production quality.

- [ ] **2.1** Which opaque coverage preserves a fictional adult’s natural contours and leaves the most useful skin visible?
- [ ] **2.2** Which views and levels of detail give us enough evidence to reconstruct the whole person, including the face, hands and easily hidden areas?
- [ ] **2.3** How can we generate that set while keeping identity, proportions, pose and skin markings consistent?
- [ ] **2.4** What detail survives from the whole silhouette down to individual skin pores? Where would different references improve the sculpt or texture, and which images can we drop?
- [ ] **2.5** Which set should we standardise for scripted production, given the quality, consistency and cost per usable set?
- [ ] **2.6** Orla, Arun, Mara, Ivar and Ren each have an approved, replayable set of colour, depth and normal references from that recipe.
- [ ] **2.7** Does the frozen recipe produce usable reference sets for Sanaa and Lev within the same budget?

## Phase 3. Full-body sculpting

**Produce a full-body sculpt that holds up as we zoom from the whole silhouette down to individual skin pores.** At [macro range](full-character.md#macro-inspection-of-the-sculpt), the skin should have convincing relief that varies naturally across the face and body. We want to see that quality in the sculpt before adding skin colour and materials in Phase 5.

Use the shared design from Phase 1 and the references chosen in Phase 2. Rebuild the solver if the evidence calls for it. The person should look natural from every angle, including regions where separate references meet.

- [ ] **3.1** One complete sculpt preserves the intended proportions without copying garment pressure into anatomy.
- [ ] **3.2** The person remains recognisable in close-up, with a natural transition from face to shoulders.
- [ ] **3.3** Hands, feet and partially hidden surfaces hold up on inspection. Inferred regions are identifiable.
- [ ] **3.4** A macro zoom in the shared viewer reveals natural pores and fine creases under moving light, without visible seams, repeated patterns or surface noise.
- [ ] **3.5** One repeatable process achieves that quality across all five development characters.
- [ ] **3.6** How well does the frozen process work on Sanaa and Lev without individual fixes?

## Phase 4. Rigging and animation

**Give animators a full-body character that moves, speaks and expresses emotion convincingly.** A sculpt of the same person smiling could tell us where the face needs to go. A smile also combines many movements. Matching the peak pose alone can hide a poor transition or controls that cannot move independently.

Prove the individual movements here, including skin and soft tissue. The [existing rig](faces.md#playback-in-another-engine) gives us a comparison. Use the results of the [expression study](playable-character.md#2-does-a-3d-expression-target-improve-acting) to decide which additional renders are worth the quota.

- [ ] **4.1** The editable animation mesh preserves the sculpt’s likeness, detail and surface correspondence.
- [ ] **4.2** The body rig supports weight transfer, reach, grip and stable foot contact.
- [ ] **4.3** Does a 3D target sculpted from open-smile references improve the smile, including how it starts and fades?
- [ ] **4.4** Does that approach transfer to a different expression such as anger? What does another camera angle add?
- [ ] **4.5** Gaze, blinking and lid contact remain convincing through expressions.
- [ ] **4.6** The jaw, teeth, gums, lips and tongue work together through speech and expression changes.
- [ ] **4.7** All 52 facial controls work independently and in combination on the complete rig.
- [ ] **4.8** Skin stretches, compresses and folds. Muscle and fat respond to motion and settle naturally.
- [ ] **4.9** Individual rise, walk, speech and interaction tests expose any remaining rig failures before the showcase.
- [ ] **4.10** How well do Sanaa and Lev move, speak and express emotion with rigs produced by the frozen method?

## Phase 5. Skin, textures and materials

**Give teams several quality levels of the same finished character. The highest must hold up under a macro zoom down to individual pores.** A team should also be able to use that person in dialogue, gameplay or a crowd at a cost that suits the scene. Use high-end game characters as a benchmark and our own comparisons to decide how many levels we need and what each should preserve.

- [ ] **5.1** What should each quality level deliver, and how will we judge its appearance and cost?
- [ ] **5.2** The character’s [skin and markings](full-character.md#complete-skin-across-outfit-changes) remain continuous as clothing coverage changes.
- [ ] **5.3** At the highest level, the fully textured character preserves individual pores and fine creases in the [Phase 3 macro views](full-character.md#macro-inspection-of-the-sculpt). Eyes, mouth, nails and skin look natural together under changing light.
- [ ] **5.4** Wrinkle and material changes follow the rig’s stretch and compression without doubling the geometry.
- [ ] **5.5** Lighter versions reduce memory and rendering cost while preserving likeness, complexion and distinctive markings at their intended distances.
- [ ] **5.6** Can we move between levels in the shared viewer without distracting changes in colour, detail or shading?
- [ ] **5.7** How well do Sanaa and Lev hold up at every level, including the fully textured macro zoom?

## Phase 6. Performance showcase

**Make us believe the person getting out of the chair is speaking to us.** Phase 4 tests the parts. Here we judge the [uninterrupted performance](playable-character.md#the-shot-that-decides-whether-this-works) as a whole. It becomes our reference for later changes to the character.

- [ ] **6.1** The character stands, walks and speaks as the camera moves from a full-body shot into a sustained close-up.
- [ ] **6.2** Where, if anywhere, does the performance lose credibility when seen at normal speed?
- [ ] **6.3** The take is easy to replay locally and revisit at the exact moment a reviewer flags.
- [ ] **6.4** Can Sanaa and Lev each carry the uninterrupted shot without manual changes to the performance or camera?

## Phase 7. Hair and grooming

**Add hair that belongs to the character but can grow, move and be restyled independently.** Keep the earlier base free of baked hair and shadows. Try an isolated hairstyle from Nano Banana against the approved character. We need to find out how much its sculpt can tell us about the strands and their attachment.

- [ ] **7.1** Can an isolated hair turnaround and sculpt improve on our [existing grooms](hair.md) for shape, strand direction and root placement?
- [ ] **7.2** Distinct haircuts fit the same moving scalp and remain editable.
- [ ] **7.3** Facial hair, eyebrows and eyelashes follow the face through expressions.
- [ ] **7.4** Growth, trims, shaving and restyling persist across sessions.
- [ ] **7.5** Hair moves, collides and settles believably during the showcase.
- [ ] **7.6** How well do the grooms fit and move on Sanaa and Lev through a hairstyle change and the showcase?

## Phase 8. Clothing and accessories

**Let players dress the same person for a swim or a winter walk without breaking the performance.** We want garments whose construction, fit and drape make sense on different bodies. Investigate high-end pattern and panel workflows and [NVIDIA’s cloth research](playable-character.md#clothing-and-the-nvidia-experiment). Our responsibility is to deliver useful assets and describe what the receiving engine needs to do.

- [ ] **8.1** What does a garment built from panels and draped on the body need to carry into a game?
- [ ] **8.2** Swimwear and fitted clothing swap cleanly without leaving permanent changes to the body.
- [ ] **8.3** Winter layers, footwear, hair and accessories work together during movement.
- [ ] **8.4** Can the same garment design fit all five development builds?
- [ ] **8.5** Which drape and clipping improvements survive export, and which depend on runtime simulation?
- [ ] **8.6** Can Sanaa and Lev swap outfits and hairstyles independently and complete the showcase without manual refitting?

## Phase 9. Portable character delivery

**Give another team a character they can use and change after closing our tools.** A convincing demo can hide a broken import. The strongest evidence is an animator successfully changing the dialogue, walk and outfit in a clean project. We supply the [assets and examples](character-portability.md). Thrum is the primary target. The receiving engine owns gameplay and runtime simulation.

- [ ] **9.1** The kit includes editable source, portable assets and clear redistribution rights.
- [ ] **9.2** Native Thrum playback makes clear which body, face and clothing features work. Verified gaps have [reproducible feature requests](character-portability.md#draft-requests-for-the-thrum-repository).
- [ ] **9.3** The Three.js demo and Godot import show what works out of the box.
- [ ] **9.4** Which quality levels survive import on each target, from macro close-ups to crowds? What does each cost in memory and frame time?
- [ ] **9.5** An independent animator can adapt the kit without our pipeline.
- [ ] **9.6** How do Sanaa’s and Lev’s kits import and play in Thrum, Three.js and Godot with the established export process?
- [ ] **9.7 · Unity · deferred.** The kit and edits work in a clean Unity project.
- [ ] **9.8 · Unreal Engine · deferred.** The kit and edits work in a clean Unreal project.

Design for both deferred targets now. Leave [editor validation](character-portability.md#required-editor-checks-deferred) open until explicitly requested.

## Phase 10. Production and scale

**Make a whole cast affordable to produce at the quality we demonstrated for one person.** Our [earlier cast run](../proof/62-generalisation/README.md) stopped before release and repeatability checks finished. We need to know how many usable kits we can deliver across the seven, including the cost of failures, rework and human attention. That evidence should guide [optimisation decisions](sculpt-pipeline.md#fast-iteration-and-batch-production), including whether Rust is worthwhile.

- [ ] **10.1** The five development characters can reuse the library without bespoke integration.
- [ ] **10.2** Which quality decisions can scripts make reliably, and which need judgement?
- [ ] **10.3** How many accepted characters per machine-hour can we sustain, and at what cost including retries and interruptions?
- [ ] **10.4** A [fresh agent](sculpt-pipeline.md#skills-and-handoff-for-fresh-agents) can reproduce, diagnose and extend a build without this conversation.
- [ ] **10.5** Do Sanaa and Lev meet the production cost and quality targets on their first runs? How many of the seven yield usable kits without individual fixes?

## Phase 11. Body transformation and ageing (stretch goal)

**Let a game show the same person at different weights, levels of muscularity and ages by swapping complete characters between scenes.** Each [state](playable-character.md#complete-character-states) stands on its own with a fitted body and facial rig, skin, hair and wardrobe. A player should recognise the person, the outfit they chose and the way they move. Smooth transitions are a separate research question and can be left out entirely.

Body fat and muscle each run from **1 to 5**, with **3,3** the natural build. The expense depends on how much of the original character survives a change of build. Learn that from contrasting states before committing to the full set. Explore adult age separately.

- [ ] **11.1** Can we sculpt a recognisable variation of one character from a new turnaround while changing only body fat?
- [ ] **11.2** Does that variation hold up as a fully rigged, dressed and groomed character in the same performance?
- [ ] **11.3** What can we reuse when changing muscle independently? What does each additional finished state cost to build, test and store?
- [ ] **11.4** A recipient can swap states between scenes and keep the same animation, dialogue, outfit and hairstyle choices.
- [ ] **11.5** All 25 combinations have replayable turnarounds and sculpts of the same person.
- [ ] **11.6** The production scripts deliver a complete, tested character kit for each build. Which states still need individual work?
- [ ] **11.7** Younger and older adult versions of the same person work as complete characters in the showcase.
- [ ] **11.8** Do the same changes in build and age preserve Sanaa’s and Lev’s identities, performances and wardrobe choices?
