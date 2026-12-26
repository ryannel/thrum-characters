# Vision

**Hero-asset craft, at world scale — proven on people first.**

Building a believable 3D game world has always forced an ugly compromise. Hand-crafting a single hero character takes weeks of specialist work; populating an entire town, forest, or cast at that standard is out of reach for an independent team. First-generation AI 3D tools — Meshy, TRELLIS, and their peers — didn't solve that. They just made bad assets faster: melted silhouettes, baked lighting, broken topology, and meshes no artist can actually edit, rig, or ship.

We are building an open-source, offline build-time asset pipeline to end that trade-off: **exceptional visual fidelity, genuinely editable masters, and first-class runtime packages across every kind of game asset.**

Developed alongside [Thrum](https://github.com/ryannel/Thrum), our Rust game engine, every asset ships as an **editable master** in Blender plus a **runtime package** in two layers: a **portable baseline** (standard rigs, materials, and fallbacks) that works reliably in Blender, Three.js, Godot, Unity, and Unreal, and **companion data** that unlocks advanced shading, deformation, physics, and game behaviour in Thrum and any other engine that supports them.

Digital humans are our first production focus because they are the hardest test in 3D graphics. Keep shared foundations clean, but do not build speculative abstractions for buildings, foliage, or creatures until real work on them demands it.

---

## Two users, one pipeline

- **Creators giving individual care to hero assets.** Bring inspiration images, references, or a rough description and collaborate with an agent — backed by specialist skills — to explore, refine, and approve a complete design (such as a turnaround sheet). From that signed design, the pipeline builds an editable, AAA-grade master and runtime package, whether it is a lead character, a signature building, a creature, or a place.
- **Agents and engines populating a whole world.** When building a game with Thrum, world-building agents should be able to request the cast, architecture, foliage, and props a world needs — honouring the game's art direction, scale, and lighting calibration — and receive complete, shippable runtime packages in batch builds fast enough to populate a world as it comes together.

---

## What we are building toward

### 1. Fidelity ceiling first, world scale second
We will gladly spend extra compute and build time now whenever it unlocks a level of craft that wasn't viable before AI. "Good for AI" is not the bar; contemporary AAA hero craft is the benchmark we aim to match and, where AI-assisted iteration allows, push beyond.

Once we prove how to reach that quality reliably, we scale it for whole worlds — by automating the pipeline, cutting cost and turnaround, and leaning on shared standards and composition. One rig convention lets animations, hairstyles, and outfits transfer across a cast; modular kits snap into varied architecture; controlled variation across foliage, props, and crowds makes a world feel alive rather than cloned.

### 2. Reference fidelity, free of baked lighting
The game brings the art style; this pipeline brings faithfulness to the approved design. Once a design is locked, the pipeline should honour it down to fine detail — whether the target world is stylised or photorealistic. We focus on photorealism first because it is the least forgiving test of anatomical and physical craft.

Every asset should separate clean surface form from delit, calibrated materials appropriate to its target style — without directional shadows or studio lighting baked into textures — so it holds up under midday sun, rain, or candlelight rather than one studio render. For photorealistic assets, that means full physically based surface response: subsurface scattering, calibrated roughness and sheen, wet reflections, anisotropy, and weathered micro-surface detail.

### 3. One shared backbone, specialist craft per asset class
Over time, buildings, trees, creatures, props, mechanisms, and people should share as much infrastructure as possible — design sign-off, evidence capture, reconstruction, materials, inspection, LOD generation, and export. A better way to calibrate cameras, recover surface detail, or verify an export should lift every branch that uses it.

We specialise only where the subject demands real domain knowledge:
- **Buildings & places** — scale, construction, modular kits, clearances, pivots, and destructible structure.
- **Trees & foliage** — branch structure, variation, wind response, and distant canopy silhouettes.
- **Creatures** — unfamiliar anatomy, articulation, membranes, skin, and ground contact.
- **People** — likeness, anatomy, facial mechanics, soft tissue, grooming, and wardrobe.

### 4. Protect the editable master; ship playable packages
Never bake away an artist's freedom. Every asset produces an editable master in Blender structured around layered, non-destructive authoring where practical, so artist refinements on locked topology survive downstream swaps — new outfits, hairstyles, material tweaks, or LOD re-exports — without starting from scratch.

From that master, the pipeline delivers a complete runtime package:
- **Runtime hierarchy** — accurate real-world scale, rigs, controls, and full levels of detail from cinematic close-ups down through hero, gameplay, background, and crowd tiers, including impostors and billboards where distance allows. Geometry, textures, shaders, bones, and simulation scale together so transitions stay invisible.
- **Game semantics and affordances** — everything an engine or world-building agent needs to use the asset in play: collision, pivots, attachment sockets (grips, seats, mount points), doorway and navigation clearances, and physical surface tags (wood, stone, leather, foliage) for footsteps, impacts, and acoustics.

### 5. Own the asset side of motion, mechanics, and physics
Realism breaks the second a static sculpt moves, speaks, or gets hit. We draw a bright line between what a game engine brings and what an asset brings.

**The engine and game team** own runtime physics solvers, shaders, simulation stepping, fracture triggers, gameplay logic, and bespoke in-game performances. **The asset** owns everything required to drive them faithfully — and everything on the asset side is in our scope:
- **Animatable anatomy and soft-body data** — clean deformation topology, retargetable skeletons, facial controls and oral mechanics (eyes, lids, teeth, gums, tongue), pose-space correctives, dynamic strain and wrinkle drivers, soft-tissue regions and stiffness masks, collision proxies, garment rest drapes, simulation meshes, pin weights, and physical material parameters.
- **Moving parts and destruction** — articulated sub-parts, joint axes and travel limits, fracture geometry, breakable seams, interior cross-sections, and damage states.
- **Fallbacks** — clean skinned and static representations so every asset works even when live simulation is turned off.

### 6. Open to the community, with clear commercial rights and provenance
No walled garden, no subscription lock-in. Both the pipeline and the released models — editable master and runtime package alike — are built as open contributions so developers can use, modify, redistribute, and ship them commercially without needing Thrum or an active AI service.

CC0 is welcome where clean, not a dogma: attribution licences (such as CC BY) or sensible ethical guardrails (such as prohibitions on deepfakes) are acceptable when surfaced clearly and agreed up front. Non-commercial or restricted rigs and weights may be used for R&D and benchmarking only, never shipped silently in an open release. Every release carries verifiable provenance tracing its models, weights, textures, and adapted rigs, alongside strict likeness hygiene when working from inspiration images so real people's faces or uncleared third-party IP never enter an open asset.

---

## How we approach the work

These rules govern how we build and judge the pipeline without prescribing which techniques to use:

- **Combine AI, proven craft, and reusable skills.** No single generative model produces a shippable asset in one shot. Combine the best available models with established art tools, adapted rigs (where a rig already embodies years of anatomical craft and its terms allow), and reusable agent skills — both to co-develop an approved design with a creator and to critique built assets against real evidence.
- **Prove transfer with a development set and holdouts.** We are building a generic, repeatable pipeline, not a one-off demo. Develop each capability across a varied development set (different faces, builds, ages, and complexions), freeze the method, and test it on held-out subjects the method was never tuned around. A capability only counts once it transfers to unseen subjects without per-asset hand-tuning.
- **Verify visually against independent evidence.** Passing metrics, unit tests, or renders from the same camera angles used to fit a surface cannot prove visual quality. Inspect the actual output from unfamiliar angles, under moving light, in motion, and after reloading the exported runtime package in a clean target engine. Keep what was recovered from references distinct from what was inferred.
- **Script what repeats; spend AI where it earns its keep.** Automate repeatable build, baking, and verification steps into deterministic scripts that replay approved inputs offline without re-running unrelated stages. Spend AI compute and agent judgement where they genuinely raise the ceiling — concept collaboration, hard creative steps, and ambiguous visual critique.
- **Stay loyal to the outcome, never the technique.** Multi-view turnarounds, depth and normal sculpting, anatomical templates, Gaussian splats, neural cloth, generative 3D — every method is disposable. Whatever produces a better master, cleaner motion, and stronger holdout transfer on real evidence replaces what came before.

---

## Our proving ground: people

Everything above is proved first on complete digital humans. Viewers notice a fraction of a millimetre of error in an eyelid, a lip seal, or a stride; if the pipeline passes here across held-out subjects, its shared foundations will carry the rest of a game world.

- **Sculpt quality at every scale.** The editable master must hold up in plain grey clay under moving light before skin materials are ever applied: convincing *silhouette* and weight; believable *anatomy* (skeleton, muscle, fat, soft tissue); crisp *secondary forms* (knuckles, tendons, eyelids, lips, ears, creases); and naturally varying *microdetail* (fine wrinkles and pore relief).
- **Lifelike skin, eyes, and surfaces.** Delit, physically calibrated materials built for close-up inspection under any light: translucent skin with subsurface scattering, regionally varied pore sheen and roughness, wet corneas and tear lines, anisotropic hair response, and believable fabric weave.
- **Uncompromising identity.** Iterate from a description or inspiration to an approved, original full-body character sheet, then preserve that signed person — proportions, asymmetries, complexion, and distinctive marks — through reconstruction, animation, and optimisation.
- **Truly editable beneath the wardrobe.** Keep the body complete and continuous underneath clothing, free of baked garment seams or shadows. Artists should be able to swap hair, brows, lashes, facial hair, makeup, and outfits independently — from swimwear to layered winter gear — and propagate master edits downstream cleanly.
- **Bodies, faces, and clothes in motion.** The decisive test is **one uninterrupted take**: the character rises from a chair, walks toward us, catches our eye, and speaks as the camera moves into an intimate close-up until the smile fades. The face proves real articulation — skin stretching and wrinkling, wet eyes tracking, lips sealing over proper teeth, gums, and tongue — while muscles flex, soft tissue settles, hair responds, and cloth drapes naturally rather than acting like a painted shell. Then another animator takes the exported runtime package into a clean project, closes our tools, and swaps the walk, dialogue, and outfit without breaking it.
- **Stretch goals.** Independently adjust body fat and muscle, and age the same adult younger or older, while preserving identity, movement, and wardrobe fit.
