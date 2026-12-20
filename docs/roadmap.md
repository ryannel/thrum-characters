# From references to portable characters

An animator should be able to take one of our characters into their own game, change how they look and give them a new performance. We want that quality across a whole cast at a cost that makes iteration practical.

“Complete Phase 3” asks for the outcome of that phase. “Complete task 3.2” asks for one result in the context of its phase. “Next task” means the first ready unchecked task. Choose the most effective route. The checkboxes track results and can share work. The linked studies explain what we know and what we’ve tried.

[1 Sculpting](#phase-1-sculpting-foundation) · [2 References](#phase-2-human-reference-generation) · [3 Full body](#phase-3-full-body-sculpting) · [4 Rigging](#phase-4-animation-topology-and-rigging) · [5 Skin](#phase-5-skin-textures-and-materials) · [6 Performance](#phase-6-animation-and-performance) · [7 Transformations](#phase-7-body-transformation-and-ageing) · [8 Hair](#phase-8-hair-and-grooming) · [9 Clothing](#phase-9-clothing-and-accessories) · [10 Delivery](#phase-10-portable-character-delivery) · [11 Scale](#phase-11-production-and-scale)

## One place to review the work

The user and agent should be able to open the [same result](http://127.0.0.1:5204/compare/?view=front&joined=), point to a problem and see what changed. The [viewer](../proof/80-surface/README.md#look-at-the-same-surface) currently covers heads. Extend it as each phase needs it.

Check off demonstrated outcomes here with a short finding and a link to the exact comparison or measurements. Keep the replay command and output in `proof/`. An experiment may rule out an approach. Leave blocked results open, explain what’s missing and continue independent work within scope.

Script repeatable work so approved inputs replay offline without new AI calls or agent review. Use authorised AI where it adds value. Keep [agent context](sculpt-pipeline.md#skills-and-handoff-for-fresh-agents), [rights](provenance.md#open-character-releases) and cost per accepted result current as the pipeline grows. Respect the [build budget](../AGENTS.md), private inputs and publication checks.

## Phase 1. Sculpting foundation

**Turn the head solver into a [reusable way to sculpt from references](sculpt-pipeline.md#where-the-sculpt-ends-and-the-character-begins).** Our next subject is a whole person. We want the freedom to sculpt buildings or creatures later, so one small nonhuman example is enough for now to expose assumptions about faces.

The [seven heads](../proof/80-surface/HANDOFF.md) export, yet none of the 70 fitted views passed the strict depth check. The [moving pilots](playable-character.md#where-we-are) use different meshes from the refined heads. We’re ready to move on when we can judge what quality survives reuse and know which rigging or engine limits could change our next investment.

- [ ] **1.1** What would count as a real improvement over the seven heads?
- [ ] **1.2** Ten reference views yield a reproducible sculpt using depth and normals.
- [ ] **1.3** A reviewer can revisit a defect and its fix after later builds.
- [ ] **1.4** Which parts of reconstruction work without human anatomy?
- [ ] **1.5** How much likeness survives the move to an animated face?
- [ ] **1.6** What survives a first import into Three.js and Godot?
- [ ] **1.7** What can Thrum play natively, and where does it need support?
- [ ] **1.8** Where can we save the most iteration time at equivalent quality?

## Phase 2. Human reference generation

**Give the sculpting process a dependable set of views of one person.** The [first body study](../proof/65-body-study/README.md) produced consistent outlines but also garment folds and too little facial detail. Those mistakes can become part of the body if we accept the images uncritically.

Use our existing seven characters. Develop the new body references with **Orla, Arun, Mara, Ivar and Ren**. Reserve **Sanaa and Lev** for the [full-body transfer test](#phase-3-full-body-sculpting), including their new turnarounds.

Start with one of the five, Nano Banana and [fixed panels](full-character.md#standard-panel-layout) so scripts know what to expect. Test the body sheet before spending on the set. We need one approved example that supports both geometry and later skin work, with no automatic requests for extra angles.

- [ ] **2.1** Can a full-body turnaround in opaque swimwear preserve identity and natural proportions?
- [ ] **2.2** Which camera scales earn their cost in the standard set?
- [ ] **2.3** The complete colour references agree on the person from full length to close-up.
- [ ] **2.4** The reference set yields aligned, reusable depth and normals.

## Phase 3. Full-body sculpting

**Produce a complete, recognisable person from the standard references without custom fixes.** The sculpt has to hold up from a wide shot to a facial close-up and under changing outfits. A garment’s pressure should disappear when it comes off.

Prove the whole result on the pilot before expanding to all five development characters. Give them contrasting builds so we can see where the scripts assume a particular body shape.

We [already know Sanaa and Lev’s faces](../proof/80-surface/holdout/README.md). The open question is whether the new process works on their bodies without tuning. Freeze the turnaround and sculpting process, acceptance criteria and budget before either full-body attempt. Preserve both first results, including failures.

- [ ] **3.1** The neutral body preserves the intended build. Unseen anatomy is identified as inferred.
- [ ] **3.2** The head looks as convincing on the body as it does alone, with a natural transition into the shoulders.
- [ ] **3.3** The first sculpt holds up in close-up, including hands and feet.
- [ ] **3.4** One process produces all five development characters.
- [ ] **3.5** How well does the frozen process work on Sanaa and Lev, from turnaround to finished sculpt?

## Phase 4. Animation topology and rigging

**Give animators a body and face they can direct together without losing the sculpt’s identity.** The [existing actors](faces.md#playback-in-another-engine) already expose 52 facial controls. We want to carry that expressive range to new bodies. The test is whether an animator can create a convincing new pose and still recognise the person after export.

- [ ] **4.1** The animation mesh retains the detail and silhouette that define the person.
- [ ] **4.2** The body bends, reaches and bears weight convincingly.
- [ ] **4.3** The eyes and mouth maintain believable contact in motion.
- [ ] **4.4** Do [posed 3D references](playable-character.md#2-does-a-3d-expression-target-improve-acting) improve the smile and its transitions?
- [ ] **4.5** All 52 facial controls remain editable and usable together across characters.

## Phase 5. Skin, textures and materials

**Make the character look like the same person in different light and with different skin exposed.** Phase 2 gives us their colours and markings. Parts of the body will still be [inferred](full-character.md#complete-skin-across-outfit-changes). In a moving close-up, changing the light or coverage should reveal continuous skin without seams, garment shadows or a change of complexion.

- [ ] **5.1** The character has complete, individual skin across the body.
- [ ] **5.2** Fine surface detail looks natural at different distances and under moving light.
- [ ] **5.3** Eyes, mouth and nails hold up alongside the skin after export.
- [ ] **5.4** Stretch, compression and wrinkles follow the performance and relax with it.

## Phase 6. Animation and performance

**Make us believe the person who rises from the chair is speaking to us.** The [first take](playable-character.md#the-shot-that-decides-whether-this-works) brings the camera from the whole body into a talking close-up. Seeing the movement uninterrupted lets us judge whether weight, attention and speech belong to one performance. This take becomes our common reference for later changes.

- [ ] **6.1** The rise and walk feel grounded.
- [ ] **6.2** A new line of dialogue still feels connected to the face and gaze.
- [ ] **6.3** The character can interact with the surroundings while speaking.
- [ ] **6.4** The complete take is easy to watch locally and compare across Three.js, Thrum and Godot.

## Phase 7. Body transformation and ageing

**Let a player’s character change over time and remain recognisably themselves.** Live changes are valuable when the character can keep performing through them. We need to know [which changes work live](playable-character.md#how-much-can-change-live) and where a different fit is worth the interruption. That decision tells wardrobe creators which shapes their clothes must follow.

- [ ] **7.1** Weight and muscle can increase or decrease independently.
- [ ] **7.2** Changes in stature and proportions preserve believable movement.
- [ ] **7.3** Younger and older adult versions retain the same identity.
- [ ] **7.4** What range of live change is reliable, and what does it cost?

## Phase 8. Hair and grooming

**Let the same character grow, cut and restyle their hair while keeping the face and performance intact.** We already have [editable grooms](hair.md) and [facial hair studies](facial-hair.md). When the animator reopens a scene, the new cut should still fit the person and move naturally with them.

- [ ] **8.1** Distinct hairstyles are interchangeable on the same head.
- [ ] **8.2** Facial hair, brows and lashes follow expressions naturally.
- [ ] **8.3** Growth, trims and shaving persist across sessions.
- [ ] **8.4** Hair moves and settles convincingly within the target’s capabilities.

## Phase 9. Clothing and accessories

**Let players dress the same person for a swim or a winter walk without breaking the performance.** The [earlier wardrobe](../pipeline/wardrobe.py) tied some garment and skin choices to hairstyle. On replay, swapping a coat should change how the fabric hangs and how it touches the body. The person underneath should stay the same.

- [ ] **9.1** Fitted outfits and swimwear swap cleanly across body types.
- [ ] **9.2** Winter layers and accessories work together with the body and hair.
- [ ] **9.3** How far can a moving body change before clothes need refitting?
- [ ] **9.4** Does simulation, including the [NVIDIA candidate](playable-character.md#clothing-and-the-nvidia-experiment), improve movement and clipping enough to justify its cost?
- [ ] **9.5** The complete performance survives independent changes to outfit, hair and build.

## Phase 10. Portable character delivery

**Give another team a character they can use and change after closing our tools.** A convincing demo can hide a broken import. The strongest evidence is an animator successfully changing the dialogue, walk and outfit in a clean project. We supply the [assets and examples](character-portability.md). The receiving engine owns gameplay and runtime simulation.

- [ ] **10.1** The kit includes editable source, portable assets and clear redistribution rights.
- [ ] **10.2** Thrum has a native character sample and reproducible feature requests for verified gaps.
- [ ] **10.3** The Three.js demo and Godot import show what works out of the box.
- [ ] **10.4** What quality and performance can teams expect in dialogue, gameplay and crowds?
- [ ] **10.5** An independent animator can adapt the kit without our pipeline.
- [ ] **10.6 · Unity · deferred.** The kit and edits work in a clean Unity project.
- [ ] **10.7 · Unreal Engine · deferred.** The kit and edits work in a clean Unreal project.

Design for both deferred targets now. Leave [editor validation](character-portability.md#required-editor-checks-deferred) open until explicitly requested.

## Phase 11. Production and scale

**Make a whole cast affordable to produce at the quality we demonstrated for one person.** Our [earlier cast run](../proof/62-generalisation/README.md) stopped before release and repeatability checks finished. We need to know how many usable kits we can deliver across the seven, including the cost of failures, rework and human attention. That evidence should guide [optimisation decisions](sculpt-pipeline.md#fast-iteration-and-batch-production), including whether Rust is worthwhile.

- [ ] **11.1** Characters across the cast can reuse the library without bespoke integration.
- [ ] **11.2** Which quality decisions can scripts make reliably, and which need judgement?
- [ ] **11.3** What throughput and cost per accepted character can we sustain, including interruptions?
- [ ] **11.4** A [fresh agent](sculpt-pipeline.md#skills-and-handoff-for-fresh-agents) can reproduce, diagnose and extend a build without this conversation.
- [ ] **11.5** How many of the seven reach a usable, rigged and dressed character kit without individual fixes?
