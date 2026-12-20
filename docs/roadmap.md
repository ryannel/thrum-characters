# From portraits to portable characters

**[General sculpting, humanoids first](sculpt-pipeline.md).** Keep camera solving, depth and normal fusion, surface reconstruction and evaluation reusable from the outset. The first product is a humanoid character kit. Prove the separation with one small synthetic shape alongside the head work. Other asset categories can wait.

**[Scripted builds and agent handoff](sculpt-pipeline.md#what-should-run-without-an-agent).** An approved recipe should replay without new AI calls. Include stage timings, cache behaviour, costs and a reproducible example with each capability. Use [specialist skills](sculpt-pipeline.md#skills-and-handoff-for-fresh-agents) to resolve gaps that scripts cannot settle. A new agent should be able to resume the work from the checkout.

**[Fast iteration and batch production](sculpt-pipeline.md#fast-iteration-and-batch-production).** Start measuring with the first sculpt. Track time to the first usable result, time to revise one feature and distinct characters accepted per machine-hour. Test selective Rust implementations where profiling shows a bottleneck. Carry the same quality checks through every comparison.

**Release goal.** A developer should be able to download a finished character and its editable source, change the body, swap clothes, animate it, sell a game with it or redistribute the character itself, including modified versions. Plan for [open character releases](provenance.md#open-character-releases) when choosing references, tools and assets. A subscription or per-generation fee to create the character is acceptable. The existing showcase has separate terms.

**[First humanoid investigations](playable-character.md#the-first-three-investigations).** Measure how much of a refined sculpt survives transfer to an animated face. Test a smile on saved evidence and run the [whole-character capture experiment](full-character.md) on known bodies alongside it. The plan below gives the wider release goals and candidate foundations.

**[Target engines and demo plan](character-portability.md).** Deliver native Thrum assets from the first moving sample. Use Three.js for easy demos and Godot for an independent GLB import. Design for Unity and Unreal now. Their [required editor checks](character-portability.md#required-editor-checks-deferred) are deferred. Record Thrum gaps as [feature requests](character-portability.md#draft-requests-for-the-thrum-repository).

![Full body, shared shoulder view and head close-up](images/capture-scales.jpg)

**First integrated milestone** — recover known proportions from matched images at several scales. Compare full-length images alone, dedicated head views and additional shoulder views. Judge the integrated face against a dedicated close-up and the body against its intended shape. Repeat on a contrasting design.

**First portable milestone** — one character stands up, walks and speaks as the camera moves in to a facial close-up. Compare the same performance in Three.js, Godot and Thrum, and identify any missing features per target. Change an outfit and haircut, then replay. Repeat on a contrasting build before expanding the library. Reserve a third person for an untuned test.

## What the earlier studies can teach us

I inspected the local viewer's highest-detail GLBs. These observations describe the saved files. They say little about how the joints deform under load.

| Available today | What we still need to establish |
| --- | --- |
| Ivar and Mara include a suit, boots, hands and collar. Orla, Arun and Ren end at a neck base. All five carry limb joints. | Can the portrait workflow build a complete body with continuous skin under interchangeable clothes? |
| The [base mesh and rig](../pipeline/base.py) use template targets, joint landmarks and weights. The embedded performances include upper-body tracks. None of the five files contains leg animation. | Can we retarget one walk, preserve foot contact and combine it with speech and gaze? |
| The current athletic control blends average to maximum muscle at average weight. The bundled universal targets cover those two endpoints. | We need licensed or authored lower-muscle and independent body-fat shapes, plus evidence that combinations deform well. |
| The [wardrobe code](../pipeline/wardrobe.py) fits one suit pattern and shoes. Hair style currently influences garment shape, knit colour and hand tint. | Separate clothing and skin choices from the groom. Support different cuts, layers and exposed skin. |
| The [lighting study](../proof/63-lighting/README.md) tested working-preview maps and playback on frozen heads. | Validate the actual bake, fit, exported files and engine rendering. Keep the last validated cast available. |

## Body capture checklist

- [ ] Select one character with an auditable path to an open GLB and editable Blender source. Identify the rights behind every included texture, mesh, motion, groom and outfit before spending on captures.
- [ ] Compare eligible paid and self-hosted depth and normal estimators against silhouettes alone. Record cost per accepted fit. Use known geometry first and keep a side view outside fitting. Measure depth residuals, angular errors and final silhouette error separately.
- [ ] Lock a whole-person brief and plan the three camera scales. Define the inputs, hidden checks and scale anchor before fitting.
- [ ] Render two known figures offline. Change the initial proportions and camera estimates, then measure how much the fit recovers.
- [ ] Compare the [capture variants](full-character.md#5-first-experiment--does-the-middle-view-earn-its-cost) on identical inputs. Review the head at the same pixel size before and after assembly.
- [ ] Test [reference-derived skin](full-character.md#complete-skin-across-outfit-changes) on the chosen freckled character. Change hairstyle and outfit without changing pigment. Check inferred areas separately.
- [ ] Plan the smallest missing set of generated observations. Record per-view cost, allowed retries and rejected images before expanding to a batch.
- [ ] Test the leading design in motion. Keep the results and failed cases in a new proof directory.

## Foundation candidates

The [existing MPFB data](provenance.md), the 52-bone Mixamo-compatible layout and [MHCLO bindings](https://static.makehumancommunity.org/mpfb/docs/assets/concept_clothes_hair_bodyparts.html) provide a useful control. Evaluate their [shape range](https://static.makehumancommunity.org/mpfb/docs/assets/concept_targets.html), [joint fitting](https://static.makehumancommunity.org/mpfb/developer/rigging_and_posing.html), face resolution and garment behaviour against the new requirements. A locally refined face on a continuous body and a separately parameterised face with a shared neck boundary are both candidates.

Use Ivar and Mara as inexpensive motion controls for joint coverage, squat, reach, twist, stride and collar clearance. Choose the foundation on fit, deformation, detail retention, licensing and runtime cost. The previous wardrobe and joint hierarchy have no special status in the new design.

## Build order

These milestones describe the humanoid work. Start with the [shared reconstruction proof](sculpt-pipeline.md#first-engineering-brief) during the first face transfer. Keep the face work below running alongside body development. Scripted replay, cost reporting and handoff evidence start with the first study.

| Order | Work | Evidence to move on |
| --- | --- | --- |
| 1 · Complete body | Establish units, axes, rest pose, joint names, skin topology and the head-to-neck join. Finish hands, fingers, feet, nails, skin colour and detail across exposed areas. Define a body recipe independent of hairstyle and outfit. | One existing dressed character and one portrait-only character can share the body process. Inspect seams under Flat and moving light during neck and shoulder motion. Verify the close-up against the dedicated head reference. |
| 2 · Rig and movement | Fit joint centres per body, transfer weights, add twist support and pose corrections where needed. Define root motion, in-place playback, foot and hand targets, gaze and facial layering. Test imports early. | Stand, walk, stop, turn, reach and talk on two bodies. Compare the same frames in Three.js, Godot and the native Thrum sample. Test a third person outside tuning. |
| 3 · Body variation | Add independent muscle and fat controls below and above neutral. Support height, limb ratios, shoulder and hip breadth, torso length and regional distribution. Refit joints, collision shapes and weights from the resolved body. | Test low, neutral and high on both axes including all four corners. Record circumference, reach, floor height and deformation. A change to muscle must not silently change height, face identity or outfit selection. |
| 4 · Wardrobe | Define an outfit recipe and test two different garment patterns. Add a fitted top and trousers, then a loose jacket and footwear. Define garment slots, layer order, ease, attachment, material variants, coverage masks, fit corrections and supported shape ranges. | Swap outfits on the same actor and fit the same garment on different builds. Raise arms, sit, crouch and walk. Check exposed skin, seams, hair, cloth intersections and silhouette before enabling simulation. |
| 5 · Secondary motion | Add breathing, soft-tissue jiggle, and cloth motion for loose panels, hems and sleeves. Share body collision shapes with hair and accessories. Define stiffness, damping, limits, garment support and per-region controls. | Compare simulation off and on during a jog, stop, jump landing and turn. Check settling, collisions, frame-rate changes, pauses, teleports and transitions between detail levels. A stable fallback works with physics disabled. |
| 6 · Production and scale | Validate sustained batch throughput, versioned exports, clip and outfit libraries, import presets, performance budgets and publication checks. | A new portrait uses an existing body recipe, clip and outfit without new code. The batch meets its agreed time, cost and memory budgets and survives interruption. An approved build replays without AI. A fresh agent can resume it from the documented evidence. Each advertised detail level meets its published resource budget in the reference scenes. |

See the [performance and contact tests](playable-character.md#performance-and-contact-tests) for the evidence required at each milestone.

**Why this order?** Test the moving rig before multiplying body shapes. Stabilise body shape and garment fit before adding dynamics. Try a rough garment and an engine import early so their constraints feed back into the body design.

## Ongoing face and hair work

Use the [previous comparison](../proof/63-lighting/README.md) as the baseline. Pick one visible failure per pass and keep a contrasting case outside tuning.

| Priority | Investigation | Check |
| --- | --- | --- |
| 1 · Eyes and skin | Residual baked light around the eyes, displaced eyelid evidence, wet line, lid contact, gaze convergence and catchlights. Check the forehead-to-cheek regressions on Mara and Arun. | Compare portrait, generated front, UVs, Flat, Clay and moving light. Blink while looking up, down and sideways. Review false accepts and false rejects on the next authorised captures. |
| 2 · Likeness and expression | Orla's lower-face proportions, smile, lip corners, gum and tooth visibility. Recheck the nose, ear, chin and neck in the production bake. | Match lens and expression before comparing landmarks. Inspect neutral, Soft, full smile, laugh and speech from both sides. Preserve distinct smiles and the original control range. |
| 3 · Scalp and facial hair | Orla's temple transition and sparse bob, Arun's crown, rear silhouette, chin coverage and residual openings. Keep Ivar's stubble and clean faces as controls. | Separate cards, fibres and lighting. Rotate the key, check side and rear gaps at matched pixels, then repeat in motion with a collar and wind. |

## Character delivery checks

- **Hands and interaction.** Grip poses, two-handed props, sockets for tools and accessories, reaching, seated contact, stairs and uneven ground.
- **Animation tests.** Walk and run transitions, starts, stops, turns, gestures, expression timing, speech sync, eye contact and independent upper and lower body layers. Supply clips and rig mappings. Host projects own gameplay controllers.
- **Character authoring.** Reusable presets, measurement inputs, outfit previews, seeded variation, clear unsupported combinations and a record of what came from references versus defaults. A face alone cannot determine build, height or clothing size.
- **Rendering and scale.** Match skin and fabric under different environments. Budget bones, morphs, textures, draw calls, simulation and memory separately for close dialogue, gameplay and crowds. Check popping when switching levels.
- **Asset ownership and portability.** Track source licences and redistribution rights. Record which features survive interchange, which remain editable in Blender and which need optional engine setup. Test each advertised export in a clean project.

## Decisions to make before committing to the body format

| Question | Proposed starting point | Revisit when |
| --- | --- | --- |
| Are body sliders live in game? | Export a ready-fitted character and test matching live morphs on the body and garments over a declared range. | A shape needs a different bind pose, garment size, collision setup or hair layout. |
| What drives the body? | Use explicit measurements or presets. Keep a shared skeleton hierarchy with fitted joint positions. | The baseline exposes a topology or motion constraint. |
| How are clothes made? | Reuse licensed patterns and deterministic fitting. Treat colour and fabric separately from cut. | A garment cannot fit its declared range or needs a distinct construction. |
| What owns movement? | Supply a root-motion clip and an in-place version. Document the root track and foot contacts. | A receiving project imports the motion twice or loses it. |
| What gets simulated? | Start with stable skinned shapes, then add bounded motion where it visibly improves a shot. | The on/off comparison establishes a benefit within budget. |

## Review cadence

Follow [the test and runtime notes](../AGENTS.md). Use saved assets, targeted checks and short matched clips during development. For each pass record the baseline, changed inputs, elapsed time, held case, regressions and what remains uncertain. Keep new work in a preview until the existing publication checks and the relevant body, outfit and motion checks pass. Reserve full-cast rebuilds for decisions that actually require them.
