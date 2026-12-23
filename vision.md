# A world of editable game assets

**Give game developers the means to populate an entire world at a level of craft once reserved for a handful of hero assets.** Build an open-source asset pipeline alongside [Thrum](https://github.com/ryannel/Thrum), our primary engine, and make the assets useful in any engine.

Imagine approaching a town through a forest. From the ridge, thousands of trees move in the wind. At the gate, you can follow the grain of the timber as the doors swing open. A dragon folds its wings on the roof. Someone in the crowd recognises you, walks over and speaks. You can see the skin crease beneath her eyes.

We want one pipeline to make everything in that scene. A team should be able to change the shape of the gate, the species of tree or the character’s expression and put the revised asset back in the game quickly.

## What we optimise for

**Find the highest attainable fidelity first.** We will spend more time and compute when the improvement warrants it. We aim to surpass what a creator can get directly from tools such as Meshy or TRELLIS. Compare the same design from unfamiliar angles, under changing light, in motion and after an artist edits it. Let the results decide which tools earn a place in the pipeline.

**Make that quality repeatable at world scale.** Once we know what works, automate it, reuse good work and rebuild only what changed. Measure elapsed time, cost, retries and human attention per accepted asset. The ideal is for Thrum to request the assets a world needs and receive complete packages fast enough to keep building.

**Protect the master.** Authoring can be expensive. Playing the game must be efficient. Keep the highest quality editable source and derive versions suited to the screen space, hardware and number of instances in a scene.

## Share the tools and specialise the craft

Start with a description, an image or an existing design. Let the creator refine and approve the complete subject. Carry that decision through reference generation, reconstruction, materials, editing, optimisation and export.

Share as much technology as possible across asset types. A better way to calibrate cameras, recover surface detail, inspect a seam or verify an export should benefit every branch that needs it. Specialise where the subject demands different knowledge.

| Asset | What a specialist branch understands | What a player should see |
| --- | --- | --- |
| Buildings | Construction, scale, modular parts, pivots and collision | A gate that fits its wall, opens on its hinges and lets the player through |
| Creatures | Anatomy, articulation, skin and contact | A dragon whose wing membrane stretches and folds as it lands |
| Trees | Branch structure, foliage, variation, wind and distant silhouettes | A living canopy from the ridge and distinct bark and leaves at arm’s length |
| People | Likeness, anatomy, expression, grooming, clothing and soft tissue | The same individual across a crowd shot, a conversation and a change of outfit |

These are examples. The [shared technology](docs/sculpt-pipeline.md) should leave room for any kind of game asset.

## Use AI to raise the quality ceiling

Combine the best available models, established art tools, existing rigs and specialist agent skills. A facial rig can embody years of work on eyelids, lips and expressions. Where the rights allow, adapt that rig to the individual and improve how it moves. Build new tools where the available ones fall short.

Agents should inspect their own work, find defects, trace them to their source, make corrections and check for regressions. A hand that looks right from the front may have joined fingers. A freckle may have become a dent. Teach those judgements through reusable skills and turn repeatable checks into scripts.

Give artists and agents the [same inspection tools](docs/roadmap.md#one-place-to-review-the-work). A link should reopen the exact build, viewpoint and frame where something went wrong. Preserve the evidence behind each decision, distinguish recovered features from plausible additions and replay approved inputs offline.

## People are our first production focus

We want to push human realism beyond what game teams have been able to achieve by hand. AI should let us bring that care to every member of a cast, from the shape of a single eyelid to the credibility of an entire performance.

### One recognisable person

Approve the face and body together on a complete character sheet. Preserve the person’s proportions, asymmetries, complexion and distinctive marks across views, expressions and levels of detail. We should recognise the same person by their gait across a street and by their smile in close-up.

The full-body master sculpt should stand up to inspection in plain clay under moving light. Follow the silhouette into the forms of muscle and fat, then down to individual fingers, lid folds, fine creases and regionally varied pore relief. Skin colour, surface relief and lighting should remain independently editable.

### A character an artist can change

Keep the body complete beneath the wardrobe. Let artists change hair, brows, lashes, facial hair, makeup, clothing and accessories independently. A change from winter layers to swimwear should reveal continuous skin without permanent garment edges or shadows. Refining a feature on the master should carry through to the game versions while preserving unrelated edits.

**Stretch goals** include increasing or decreasing body fat and muscle independently and making the same adult look older or younger. Preserve identity, movement and the fit of the chosen wardrobe across those changes.

### A performance we believe

Watch the character [rise from a chair, walk towards us and speak](docs/playable-character.md#the-shot-that-decides-whether-this-works) in one uninterrupted take. Feet plant, hands grip, eyes meet and lips close. Skin folds, soft tissue responds and hair and clothing settle. Stay close enough to watch the smile fade.

Then give the character to another animator. They should be able to change the walk, dialogue and outfit in their own project after closing our tools.

## What arrives in the game

Deliver a complete package appropriate to the asset and its intended use.

- **Editable source** includes the master, named parts, materials, textures and the information needed to revise and re-export the asset.
- **Game assets** include correct scale, pivots, collision, attachment points and, where appropriate, complete rigs, controls, deformation data and example animations.
- **Levels of detail (LODs)** account for geometry, textures, materials, rig complexity and simulation. Use impostors or billboards where they preserve the distant appearance efficiently. As the camera moves from a crowd shot into close dialogue, the player should never notice the model change.
- **Engine integration** includes portable files, documented dependencies and sensible fallbacks. Verify the imported result, memory use and frame time in each supported engine. Make clear which features require additional runtime support.

## Give the community the assets

**The tools and the finished models should both be contributions to the community.** Aim for the most permissive release we can offer. People should be free to use, study, modify, sell and redistribute the assets themselves, including editable source and derivatives, without needing Thrum or a generation subscription.

Prefer CC0 where we can dedicate the rights. Track the origins and terms of every component, including adapted rigs. Check redistribution rights early, replace incompatible parts and ship clear notices with each release. The [release policy](docs/provenance.md#open-character-releases) governs individual assets.

---

The [roadmap](docs/roadmap.md) tracks what we have demonstrated and what remains open. This vision describes where we want to go.
