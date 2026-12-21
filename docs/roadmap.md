# From references to portable characters

An animator should be able to take one of our characters into their own game, change how they look and give them a new performance. We want that quality across a whole cast at a cost that makes iteration practical.

**Our production focus is complete humanoids.** Begin each asset with a user-approved image of the complete subject. Use that version as the sole design reference, including the face. Standalone head builds are out of scope.

[How we work](#how-we-work) · [Shared review](#one-place-to-review-the-work) · [Finishing a task](#how-to-close-a-task) · [Holdouts](#five-development-characters-and-two-holdouts)

[1 Sculpting](#phase-1-sculpting-foundation) · [2 References](#phase-2-human-reference-generation) · [3 Full body](#phase-3-full-body-sculpting) · [4 Rigging and animation](#phase-4-rigging-and-animation) · [5 Skin](#phase-5-skin-textures-and-materials) · [6 Showcase](#phase-6-performance-showcase) · [7 Hair](#phase-7-hair-and-grooming) · [8 Clothing](#phase-8-clothing-and-accessories) · [9 Delivery](#phase-9-portable-character-delivery) · [10 Scale](#phase-10-production-and-scale) · [11 Stretch goal](#phase-11-body-transformation-and-ageing-stretch-goal)

## How we work

**A short request like “Complete Phase 1” should be enough.** This roadmap is the single progress tracker. Each phase explains the outcome we want and why it matters. Choose the most effective way to get there. The linked studies give context and options. Challenge assumptions, try alternatives and let the evidence change the approach.

Work independently through the requested scope. “Complete Phase 3” covers all its unfinished work. “Complete task 3.2” covers one result. “Next task” means the first ready unchecked core task. Share findings as you go and keep iterating without waiting for a review of every attempt. If blocked, record what’s missing and continue independent work in scope. Stop at the requested boundary. Phases 1–10 cover the core product. Leave Phase 11 and deferred editor checks until explicitly requested.

### One place to review the work

**The user and agent judge the same result in the local viewer.** Start with [rough sculpts](http://127.0.0.1:5204/sculpt/) or [the seven heads](http://127.0.0.1:5204/compare/?view=front&joined=). [Launch and replay instructions](../proof/81-sculpt/HANDOFF.md) cover the public fixture and private dependencies. Extend the viewer as each phase needs it. Either reviewer should be able to find a task, subject and build, inspect intermediate results and failures, and compare revisions offline without rebuilding.

**Use the UI yourself throughout development.** Inspect the actual output, including the reloaded export where relevant. Check what changed against a baseline under matching conditions and look for regressions. Show the worst remaining failure alongside improvements. Measurements help explain what we see. A passing test alone cannot establish likeness, natural movement or a convincing surface.

**One link should reproduce a reported problem.** Let either reviewer mark a spot or frame and share the view. When given a link, open it, verify the build and reproduce the issue. After a fix, return a [matched comparison](sculpt-pipeline.md#shared-review-requirements) and verify that the original link still opens the original defect in a fresh session. If the requested build is unavailable, say what’s missing and leave the visual check open.

| Work | What we should be able to inspect together |
| --- | --- |
| Sculpting and references · 1–3 | Compare the source, masks, depth, normals and reloaded surface at the same angle and zoom. See where a template or workaround supplied missing shape. |
| Rig, materials and performance · 4–6 | Scrub a smile or syllable beside the target, inspect skin at macro range under moving light and revisit a missed contact in the full take. |
| Hair, clothing and optional body states · 7–8, 11 | Compare the same pose or action across changes. Reopen the moment a collision, fit or attachment fails. |
| Delivery · 9 | Compare the source with matched captures from actual imports. Distinguish recorded evidence, live playback and untested features. |
| Production · 10 | Compare quality, time, memory and failures across a batch. Open the affected build directly from a failed check. |

### Scripts, AI and cost

**Make the next iteration cheap.** [Script repeatable work](sculpt-pipeline.md#what-should-run-without-an-agent) and demonstrate that approved inputs replay offline without provider credentials, new AI calls or another agent review. Reuse unaffected work. If an input is missing, identify it and let the job resume once it’s available. Never trigger an automatic paid request to fill the gap.

**Spend AI quota where it improves the result.** Reference generation and ambiguous visual judgements are good candidates. Check [usage and redistribution rights](provenance.md#open-character-releases) before committing to inputs. Estimate new calls, retries and cost before a batch. Use the existing Nano Banana quota first. If it runs out, discuss costs before switching providers or renting compute. A licensed open-weight workflow remains an option. Keep private captures local and preserve publication checks.

**Measure speed from the first study.** We care about both time to see one change and the cost of producing a cast. Follow the [build budget](../AGENTS.md#budgeting-character-rebuilds). Compare fresh builds, cached replays and small edits as relevant. Count failures, retries and human attention when reporting cost per accepted result. [Profile bottlenecks](sculpt-pipeline.md#fast-iteration-and-batch-production) and consider Rust where it could materially improve end-to-end performance at equivalent quality.

### How to close a task

**Leave evidence the next person can check.** Update the checkbox here as soon as the outcome is demonstrated. Add the date, a short finding and a verified link to the exact comparison or measurements. Distinguish observed detail from inference. A view used to fit a sculpt can tell us how well it matches that input. An independent test needs evidence the fit never saw. An experiment can establish that an approach failed. A missing deliverable stays open with its blocker and next useful action.

**Make the work easy to pick up without this conversation.** Keep coherent commits. Save the replay command, output or private asset key, relevant checks, timings, costs and remaining limitations with the study in `proof/`. Keep the [handoff and agent context](sculpt-pipeline.md#skills-and-handoff-for-fresh-agents) current as each capability lands. A fresh agent should be able to reproduce the result, understand the decision and continue from the same review link.

Use `prompting-agents` for agent briefs. When a recurring judgement needs specialist context, use `skill-creator` to write or improve the relevant `SKILL.md` and test it on real examples. Keep routine checks in scripts. At the requested stopping point, report the main finding, show the comparisons and explain what remains uncertain or blocked.

## Five development characters and two holdouts

**Can the process work on someone we didn’t design it around?** We develop on **Orla, Arun, Mara, Ivar and Ren**. We reserve **Sanaa and Lev** for testing. We [already know their faces](../proof/80-surface/holdout/README.md), so the test is specific to each phase. We want to see how well that phase’s method works before anyone has tailored it to either of them.

Phase 1 is the only exception. It explores one development character, a building and a dragon. From Phase 2 onwards, including the stretch goal if undertaken, each phase ends with the same test.

1. **Develop on the five.** Start small where useful. Choose and refine the method on these characters and demonstrate the phase outcome on all five.
2. **Freeze the method and test both holdouts.** Before trying either, record the version, recipe, success criteria and budget. Run that same method on Sanaa and Lev using each character’s own inputs. Save both first attempts before making any fixes.
3. **Show what transferred.** Link both first results in the shared viewer, including failures. Explain where the method needed help. Test shared fixes on the development cast and show any reruns separately. A repair can make the asset usable without changing the first result.

For example, Phase 2 ends by generating Sanaa’s and Lev’s references with the chosen recipe. In Phase 3 we return to the five to develop the sculpting method. Only once it’s frozen do we use Sanaa’s and Lev’s approved references to sculpt them.

## Phase 1. Sculpting foundation

**Decide how far depth and normal sculpting can generalise, and design the code around what we learn.** We want to keep building people without making it harder to support other subjects later. The [seven heads](../proof/80-surface/HANDOFF.md) show what works for faces. We still need to learn how much of that success depends on knowing what a face looks like.

Use the same starting experiment for each subject. Create a ten-view turnaround, derive depth and normals and attempt a rough sculpt. Workarounds are welcome. Show what failed and what the workaround contributed in the [shared review](#one-place-to-review-the-work). An explained failure can settle the question without a polished sculpt.

20 December 2026 · [Explore the findings in the viewer](http://127.0.0.1:5204/sculpt/?guide=1) or [revisit the first ten-view attempts](../proof/81-sculpt/README.md#first-intersection). The same reconstruction engine transfers across the three subjects. Hidden connections need another observation or an explicit assumption.

- [x] **1.1** What breaks when we take one development character from a head to a full body? 20 December 2026 · One rounded section per arm reduces duplicate front intersections from 971 to 6 of 1,580 samples. Fingers fuse. [Compare](http://127.0.0.1:5204/sculpt/?v=2&a=7536fcccada19b7327969cbf97c0b930e4a9c6c4b3fb394ee48ed6c6bcc04b8a&b=28273f63ede40469f72f5f4ffcb77ef6400ac97a5702c293bdccd34647e6657f) · [Measurements](../proof/81-sculpt/trials.json)
- [x] **1.2** How well does the same approach recover a building’s flat surfaces, edges and openings? 20 December 2026 · The passage survives. Explicit planes and depth-guided recesses restore the windows at the cost of assumed construction. [Compare](http://127.0.0.1:5204/sculpt/?v=1&a=79714489f92ae4543a6fc6584a6e74fd42a06c754bbfef68ee105aa43175c837&b=ccc0aa59a2fbb30cf8f8c0eae89fed865779f56ae7fe0f4c9bbaa96ebbd55346) · [Measurements](../proof/81-sculpt/trials.json)
- [x] **1.3** What does a dragon reveal about unfamiliar anatomy, overlapping forms and thin features? 20 December 2026 · Assumed membranes improve frontal coverage but lose rear agreement. The tail and wing roots remain unresolved. [Compare](http://127.0.0.1:5204/sculpt/?v=5&a=f8eace34b3b6de7f4627a462a9e75dec85d705feed7ecf799e7fddb399e07ca7&b=28aca7bd1c1511f0064ccde6f6db12ea5c7fb256dec6d4aedb91397f72ff616b) · [Measurements](../proof/81-sculpt/trials.json)
- [x] **1.4** Is general-purpose sculpting viable? 20 December 2026 · [Rough exteriors transfer](../proof/81-sculpt/README.md#what-generalises). Two different interiors give identical ten-view fields. [One extra angle](http://127.0.0.1:5204/sculpt/?a=fc86040290287691f70b7e179a2759e149274d1e8a7dbc5e59a62bd5332d7cad&b=d70523c6d18a41f71c864acec7c5248b1e6f6311d6e97e637a80fa47d889905e&mode=depth&source=depth&v=11&z=2) opens 447 of 540 rays. [Controlled test](../proof/81-sculpt/control.md)
- [x] **1.5** The [shared code](sculpt-pipeline.md#first-engineering-brief) supports another subject without human assumptions. 20 December 2026 · A [public reel replay](../proof/81-sculpt/HANDOFF.md#public-replay) reproduced the [control report](../proof/81-sculpt/control.json) without templates, credentials or captures. [Orla replay and edit timings](../proof/81-sculpt/benchmark.json)

## Phase 2. Human reference generation

**Find the repeatable set of reference images that gives us the best full-body sculpt and skin textures.** The number of images, angles, framing, resolution and layout are all open. The [body study](../proof/65-body-study/README.md) left only about 82 pixels across the mouth and garment folds looked like anatomy. More images could reveal missing detail or introduce contradictions between views.

Start with Nano Banana and keep the base hairless until Phase 7. Judge [candidate sets](full-character.md#choosing-the-reference-set) by what we can recover from them. Rough sculpts and texture samples are enough to guide this decision. Phase 3 and Phase 5 take them to production quality.

### Current production path

- [x] **Step 1 · Approve a character sheet.** 21 December 2026 · The user signed [Orla’s four views](http://127.0.0.1:5204/references/?person=orla&a=e1500060353774322cdf16159c74497290ba22641c4b762b8ea0773cd5b08303&b=e1500060353774322cdf16159c74497290ba22641c4b762b8ea0773cd5b08303&v=Left&free=1) together. The [registry](../proof/82-references/designs.json) pins the 3,061 × 1,312 original as the sole source for the new technical turn. The front has 50 px between pupils. Finer details need separate checks.
  - Go directly from the character description to one clothed front, three-quarter, profile and back sheet for sign-off. [Orla’s first text-only proposal](http://127.0.0.1:5204/references/?person=orla&a=31f9c9bd4c6a244616a2ef695d8077afc2babd9d49856bfc4c615c62d93b4953&b=31f9c9bd4c6a244616a2ef695d8077afc2babd9d49856bfc4c615c62d93b4953&v=Left&free=1) shows [more forward projection](http://127.0.0.1:5204/references/?person=orla&a=df0bf954875c2b2c3208d2b45fdeeeb71470fe5ca265455828361167c00dc683&b=31f9c9bd4c6a244616a2ef695d8077afc2babd9d49856bfc4c615c62d93b4953&u=Left&v=Left&region=Torso&y=0.1&Y=0.1) with a slightly narrower front and a different face. [Offline replay](../proof/82-references/HANDOFF.md#character-sheet) verified.
  - 21 December 2026 · With the original portrait and seed 12345 fixed, changing “very” to “extremely” moved the [tank profile](http://127.0.0.1:5204/references/?person=orla&a=df25d202af172b9495b3983c918e0cecbfb08725afece3cd23905bbb68ae1310&b=d6d751ce6515f28e4b9d8e6401108f5c465ca703d871671094197657f63f900b&u=Left&v=Left&region=Torso&y=0.1&Y=0.1) only 1 px by the same measure. [Replay and limits](../proof/82-references/HANDOFF.md#original-portrait-to-four-views).
  - 21 December 2026 · [Original portrait directly to four views](http://127.0.0.1:5204/references/?person=orla&a=df25d202af172b9495b3983c918e0cecbfb08725afece3cd23905bbb68ae1310&b=df25d202af172b9495b3983c918e0cecbfb08725afece3cd23905bbb68ae1310&v=Left&free=1) with a very large bust in the brief. [Face](http://127.0.0.1:5204/references/?person=orla&a=3de4a0359e05634feeb7764101ce72e4dcff11004148e5e0b817c6d316f831c6&b=df25d202af172b9495b3983c918e0cecbfb08725afece3cd23905bbb68ae1310&region=Face) is recognisable but loses freckles. [Profile](http://127.0.0.1:5204/references/?person=orla&a=3b4fc09b9eb33b79a055c4014b58b9143439e2dc428aac2f882ea61158ad6668&b=df25d202af172b9495b3983c918e0cecbfb08725afece3cd23905bbb68ae1310&u=Left&v=Left&region=Torso&y=0.1&Y=0.1) shows little additional projection versus C. Proposal only.
  - 21 December 2026 · [Character seeds](../proof/82-references/HANDOFF.md#character-seeds) stay fixed through prompt tweaks and sheet edits. Nano Banana 3 accepted seed 12345. [Identical requests](http://127.0.0.1:5204/references/?person=orla&a=774c7e57706867a6f9d06efaf9461e1b4afae4fd8b18658eb9e20d7e117d687e&b=4069eb070234443d872977ebbca5bfb394348323a041d5a8b5539b1044f8ad8f&region=Face) produced different pixels and poses, with similar faces. [Adding a phrase](http://127.0.0.1:5204/references/?person=orla&a=774c7e57706867a6f9d06efaf9461e1b4afae4fd8b18658eb9e20d7e117d687e&b=3b4fc09b9eb33b79a055c4014b58b9143439e2dc428aac2f882ea61158ad6668&u=Left&v=Left&region=Torso&y=0.1&Y=0.1) moved the profile contour 1 px beyond A, less than the 3 px A/B difference. [Three 2K results](../proof/82-references/seed_trial.json) reproduced offline. No different-seed control.
  - 21 December 2026 · [Editing the earlier four-view sheet](http://127.0.0.1:5204/references/?person=orla&a=df0bf954875c2b2c3208d2b45fdeeeb71470fe5ca265455828361167c00dc683&b=86d254ff19dad663a44de2d8ea831738f243d7c76ad0e54674a3deaba9afe062&u=Left&v=Left&region=Torso&y=0.1&Y=0.1) gave a subtle profile change and [preserved the face more closely](http://127.0.0.1:5204/references/?person=orla&a=df0bf954875c2b2c3208d2b45fdeeeb71470fe5ca265455828361167c00dc683&b=86d254ff19dad663a44de2d8ea831738f243d7c76ad0e54674a3deaba9afe062&region=Face) than the text-only revision. Some freckles changed. [Replay](../proof/82-references/HANDOFF.md#character-sheet).
  - The earlier experiment used [five full-length designs](http://127.0.0.1:5204/references/?looks=ba54f42e6469e307ffeef474fe2b58e6aeaf8f78484ecc66e3613a9c81d2c1ec) as inputs. [Verify exact originals](../proof/82-references/HANDOFF.md#signed-designs) independently of portraits or prior generations.
- [ ] **Step 2 · Orla only.** Check ten full-body views and an initial editable sculpt against the signed sheet. Earlier experiments tested which observations derived from [this front](http://127.0.0.1:5204/references/?person=orla&a=c8736989d0eecb8a5e3b0ec98a97cf2b2e541c2c45578872f00cb1fab4026055&b=c8736989d0eecb8a5e3b0ec98a97cf2b2e541c2c45578872f00cb1fab4026055&region=Face&free=1&native=1) support a consistent full-body rough fit and usable skin samples. [Proposed capture comparisons](full-character.md#orla-from-one-signed-image) still need evidence. The first technical set predates this design and cannot establish transfer.

  - 21 December 2026 · [One signed-design 8K turn](http://127.0.0.1:5204/references/?person=orla&a=c8736989d0eecb8a5e3b0ec98a97cf2b2e541c2c45578872f00cb1fab4026055&b=abd8c71bdaef7089ac5d68f172df1b4ee763d14c0c7241d82fafc9b8707276c5&region=Face) preserved a recognisable face at 3,073 px body height. Freckles, hand pose, hip coverage and camera pitch still need scrutiny. [Replay and limits](../proof/82-references/HANDOFF.md#orla-ten-view-trial). Colour only, no fit or technical approval.

  - 21 December 2026 · Reject the individual Nano Banana views. [The profile](http://127.0.0.1:5204/references/?X=-0.050128845334335176&Y=-0.15405794143962137&Z=10.965159777110046&a=fcaf62c63f50a815684c7bef7d4c310e49cae39f52e9b2546201a95dc349b14d&b=fcaf62c63f50a815684c7bef7d4c310e49cae39f52e9b2546201a95dc349b14d&free=1&person=orla&u=Left&x=-0.050128845334335176&y=-0.15405794143962137&z=10.965159777110046) shows cloth stitching. [The back](http://127.0.0.1:5204/references/?person=orla&a=db4f4477900595eb1abb4a6cc9286de0e9fe45cd9a7c200fae60151f19f5b902&b=db4f4477900595eb1abb4a6cc9286de0e9fe45cd9a7c200fae60151f19f5b902&u=Left&v=Rear) contradicts the side band. Eight of ten cameras returned images, including a weak high view. The normal request returned `image_safety`, the depth request `image_other`. Keep the signed sheet. [Capture evidence and open-weight comparison](../proof/83-body/HANDOFF.md) remain separate from sculpt approval.

  - 21 December 2026 · [H3 Image on RunPod](http://127.0.0.1:5204/references/?person=orla&a=d786710769e5f82e1cd1eb3889629683027de4ca13a5b25ebcc528b3923d8bdd&b=5dc434bc10d5018c358a141c825d9f2c06ad507a2d67daa260be5da413712ea8&region=Face&native=1) returned two 47.58 MP fronts for about US$0.44 together. Adding [Ciara’s portrait](http://127.0.0.1:5204/references/?person=orla&a=cf8c553178f5325d7050bc587848d1f06029c49db739c78d3497a173472dcc9f&b=5dc434bc10d5018c358a141c825d9f2c06ad507a2d67daa260be5da413712ea8&region=Face) brought eye colour and freckling closer without obvious general softening. Both have stylised brows and even skin. One seed, no other angles or maps. This proposed change of identity remains unsigned. [Offline replay and photographic prompt proposal](../proof/83-body/H3-IMAGE.md#orla-results).

  - 21 December 2026 · [H3 Image controls and camera study](../proof/83-body/H3-TURN.md) · The Canadian A40 reported a two-hour provider stop at creation. The [bounded controller](../proof/83-body/h3_session.py) limits renewals and keeps credentials off the GPU. Compare native results with one fixed portrait, then measure pose and surface fields before accepting cameras.

  - 21 December 2026 · [Six base H3 fronts](../proof/83-body/H3-TURN.md#front-comparisons) failed the flat-light or garment checks. Changing [coverage wording](http://127.0.0.1:5204/references/?person=orla&a=3251235c1b8dcecb4b3b58d550ce5b8b24f6f73b6b8c6b7a37433dae3d911d0e&b=a2a0d97efdb82f7b474dda8957af54b10712482908efee7f9e219e646b91d984&region=Torso&l=nearNormal&r=nearNormal) reduced the upper normal turn from 26° to 6.5°. The waistband remains. A flat spot alone moved predicted normals. Keep inferred maps separate from geometry.
  - 21 December 2026 · [Fixed mannequin and colour layers](http://127.0.0.1:5204/references/?person=orla&a=855d6d66bc03490b2449895068027e45edce22f56fa81b93705a832bc7c2c695&b=855d6d66bc03490b2449895068027e45edce22f56fa81b93705a832bc7c2c695&region=Torso&l=labels&r=normal) · The reloaded GLB supplied identical depth and normals through label changes at ten cameras. The [reserved views](../proof/83-body/H3-TURN.md#geometry-and-colour) improved from 84.9% to 86.9% oblique outline overlap and 83.9% to 90.0% rear. The fitted form is a hypothesis from two clothed panels. Face, underlying shape and colour transfer remain unapproved.

  - 21 December 2026 · [Camera control](../proof/83-body/H3-TURN.md#camera-and-skin-checks) · The same requested elevation gave a 23° outline estimate with words and 35° with a posed guide. The latter fits joints at 33°. [Blue arcs remain in raw predictions](http://127.0.0.1:5204/references/?person=orla&a=bc8a3361c989ce543782d30935661e0685028e6c0a214851e4331c5a6f61d003&b=bc8a3361c989ce543782d30935661e0685028e6c0a214851e4331c5a6f61d003&u=High&v=High&region=Torso&l=nearNormal&r=meshNormal). Fine detail in seven [skin patches](http://127.0.0.1:5204/references/?person=orla&a=242f26be73cade3d0b5708f6fee1b4435581a96531b7962a90880570a0717e29&b=242f26be73cade3d0b5708f6fee1b4435581a96531b7962a90880570a0717e29&u=Cheek&v=Cheek&l=fine&r=obliqueFine) has near-zero cross-view correlation. Keep the shape study separate from observed detail.

  - 21 December 2026 · [Direct photographic turn](../proof/83-body/DIRECT.md) · Retire the mannequin for Orla. A complete sheet plus the face donor gave a stronger starting shape. The athletic edit opened the hands and cleared the brows. A second sheet repeated two angles. [One flat test spot](http://127.0.0.1:5204/references/?person=orla&a=fff38dc38660b972cdd892c996336793ebbf23e7cb9e76f1daa5a9931ade3e4d&b=fff38dc38660b972cdd892c996336793ebbf23e7cb9e76f1daa5a9931ade3e4d&region=Waist&l=spot&r=controlZ) changed predicted depth by 2.13% of its span at the boundary, 0.47% farther away. Treat colour boundaries as suspect input. The intended likeness, flat lighting and geometry are still under review.

  - 21 December 2026 · [Hue and brightness controls](../proof/83-body/DIRECT.md#separating-hue-and-brightness) · Swapping real coverage for equal-luminance grey moves the predicted normals by 2.50° at the edge on the 48 MP front against 0.46° away. Exact repetition gives zero. Grey alone also produces false edges. The [first oblique](http://127.0.0.1:5204/references/?person=orla&a=3c87a84ab957f593291dcebc25431a064fbb1f3a7b0b2b61fd3a093cce027446&b=3c87a84ab957f593291dcebc25431a064fbb1f3a7b0b2b61fd3a093cce027446&u=Front&v=L+45&free=1) fails orientation despite a convincing head turn.

  - 21 December 2026 · [High-resolution audit](../proof/83-body/DIRECT.md#checking-high-resolution-settings) · [Changing only the rear seed](http://127.0.0.1:5204/references/?person=orla&a=ff0258efe9b1c67c90aacc1283a48b1d6a0aeeaf1d69fcc5afb6b0ffb67500ae&b=ff0258efe9b1c67c90aacc1283a48b1d6a0aeeaf1d69fcc5afb6b0ffb67500ae&u=Euler&v=New+seed&free=1&native=1&region=Hand) at 47.6 MP reduced backdrop noise from 3.80 to 1.15 levels out of 255. A repeated edit at 16.6 MP reads 1.05. [Three samples on the first sculpt](../proof/83-body/DIRECT.md#measuring-real-samples) show no repeatable fine detail on the unused oblique.

  - 21 December 2026 · [Euler and LCM at one seed](../proof/83-body/DIRECT.md#isolating-the-linked-sampler) · [Inspect the wrist](http://127.0.0.1:5204/references/?person=orla&a=8df3d9c02ef2bc687ae9d580daddb04eb1155e20a615fd2bf16811c691245827&b=8df3d9c02ef2bc687ae9d580daddb04eb1155e20a615fd2bf16811c691245827&u=Euler&v=LCM&free=1&native=1&region=Hand). LCM reduces visible blotches but also loses small marks on the back. A cleaner image alone cannot confirm skin fidelity.

  - 21 December 2026 · [Soft edges on identical pixels](../proof/83-body/DIRECT.md#edge-softness) · A fade over the outer quarter of the test radius reduced the median normal response from 2.58° to 1.71°. A half-radius transition gave 1.06°. [Real hip boundaries](http://127.0.0.1:5204/references/?person=orla&a=cf7d16f7e09a2ff7006d72656a31385694cac56de4e549705d01f21f0b6aa6ab&b=a5f865358cc79d2416adfa968227b6c2867446b9db4faf6f2786221a92b1e344&region=Hips&l=nearNormal&r=nearNormal) still need review. The viewer now retains valid rays through the fade.

  - 21 December 2026 · [Coverage on five fronts](../proof/83-body/DIRECT.md#placement-of-opaque-colour) · [Low against Original](http://127.0.0.1:5204/references/?person=orla&a=feea6de2ccea2ea778e08241d63aee3c9e0e9c4e7b22a209e0a7310e9aca4f70&b=feea6de2ccea2ea778e08241d63aee3c9e0e9c4e7b22a209e0a7310e9aca4f70&region=Hips&u=Original&v=Low&free=1) · Low moved the centre from 192 to 465 pixels below the navel. Its lower blue footprint is 54.5% of the original. It is the only camera guide for this turn. [First profile](http://127.0.0.1:5204/references/?person=orla&a=e9c73ee2aef755e742c60cdc87cf5355fe3a970ada043714e659c1b595e9002a&b=e9c73ee2aef755e742c60cdc87cf5355fe3a970ada043714e659c1b595e9002a&u=Front&v=Left&free=1) shows offset feet and the far hand.

  - 21 December 2026 · [Same-photo detail](../proof/83-body/DIRECT.md#measurements-from-a-single-frame) · A native window gives sharper hand and eyelid predictions. Front normals differ by 6.23° on the hand and 9.56° on the head. [Profile revision](http://127.0.0.1:5204/references/?person=orla&a=590fc1ee39a628b2a99aa78c485f331a057136f5a3596141cc2044972c67f413&b=590fc1ee39a628b2a99aa78c485f331a057136f5a3596141cc2044972c67f413&region=Torso&u=Left&v=Right&free=1) increases apparent chest projection from 1.79% to 3.13% of body height. Camera and posture changed too. The [replay](../proof/83-body/h3_replay.py) checks original files and report hashes.

  - 21 December 2026 · [Rear obliques](http://127.0.0.1:5204/references/?person=orla&a=55935538592442a91a9d85de07449913fd83f87206928e173552f868be5e550b&b=55935538592442a91a9d85de07449913fd83f87206928e173552f868be5e550b&u=L+135&v=R+135&region=Fit&free=1) still show a broad upper edge and inconsistent side coverage. The user prefers the new right profile. For the next fit keep Front and Right as the two anchors and check the same unused left oblique.

  - 21 December 2026 · [Rear prompt audit](../proof/83-body/DIRECT.md#rear-prompt-audit) · Naming extra regions increased the measured blue area by 53%. Rephrasing the same request positively gave 66% more than the original. The [low camera](http://127.0.0.1:5204/references/?person=orla&a=2c0824b1bd787393dc9a77e0d07d9c8ce07d3cc125845196ce40e733b432512f&b=2c0824b1bd787393dc9a77e0d07d9c8ce07d3cc125845196ce40e733b432512f&u=R+135&v=Low&region=Fit&free=1) sees the top of the glass, with no view of the soles. Keep the floor out of the measured silhouette.

### Earlier Phase 2 evidence

The completed 2.1–2.7 trials below used the earlier inputs. Their approvals cover the recorded technical experiments only. Keep both holdouts reserved.

21 December 2026 · [Inspect all seven sets](http://127.0.0.1:5204/references/?batch=approved) · [Why this recipe?](http://127.0.0.1:5204/references/?batch=approved&guide=1) · [Toggle individual cameras](http://127.0.0.1:5204/references/?study=angles&person=orla&chooseA=125&chooseB=187) · [Limitations and transfer](../proof/82-references/README.md#holdout-transfer) · [Replay](../proof/82-references/HANDOFF.md#selected-sets). Keep all eight for colour. Withhold the front obliques when measuring a six-view fit. Treat concealed shape, uncertain correspondence and fine relief as unresolved.

[Orla’s clothed design trial](http://127.0.0.1:5204/references/?person=orla&a=3de4a0359e05634feeb7764101ce72e4dcff11004148e5e0b817c6d316f831c6&b=0697d45fcf27be5d2340536e55c5c662e2abd54d7acd3bd9b2efa22e706708d8&region=Face) was superseded. One portrait-led 8K request (~$0.38) preserved the broad likeness but softened eyes and freckles. The jacket obscures the requested fuller silhouette. Use 2K for future mockups. [Replay the comparison](../proof/82-references/HANDOFF.md#character-design).

21 December 2026 · [The five front views](http://127.0.0.1:5204/references/?batch=development) and [profiles](http://127.0.0.1:5204/references/?batch=development&tab=side) show similar proportions within each group. Four design heights cluster at 171–173 cm. [Measured widths and wardrobe proposals](../proof/82-references/wardrobe.md) separate the existing assets from suggested changes. [Five clothed proposals](http://127.0.0.1:5204/references/?looks=0fe6e5749e0201f2100e09d9fb25310642cce17d691945bee9b92e8da09657b8) used one 2K call per original portrait, no retries and an estimated $0.39 total. [Face comparisons](http://127.0.0.1:5204/references/?looks=0fe6e5749e0201f2100e09d9fb25310642cce17d691945bee9b92e8da09657b8&tab=faces) show recognisable features with reduced detail. The first lineup is design history. No new sculpts or motion tests.

21 December 2026 · [Revised lineup](http://127.0.0.1:5204/references/?looks=a4edfdf1cf2034747b7db29768c97a360b3249256f316d777dcbb68eea8e8c71) · [Three silhouette comparisons](http://127.0.0.1:5204/references/?looks=a4edfdf1cf2034747b7db29768c97a360b3249256f316d777dcbb68eea8e8c71&tab=changes) · [Face and neck](http://127.0.0.1:5204/references/?looks=a4edfdf1cf2034747b7db29768c97a360b3249256f316d777dcbb68eea8e8c71&tab=neck). Five additional 2K calls ($0.42 estimated) give more distinct builds. Review facial volume with the body. Pose and clothing limit shape judgements. [Selections and uncertainties](../proof/82-references/wardrobe.md#selected-revisions-for-design-review) led to the signed versions below.

- [x] **2.1** Which opaque coverage preserves a fictional adult’s natural contours and leaves the most useful skin visible? 21 December 2026 · [V-shaped swimwear](http://127.0.0.1:5204/references/?a=6969c7fce4cd24e276e5e2405c04bab44aad013d6a964a08fac477496c82579c&b=91d39fdd98f2017fb81b5aaaf65d14c54784057f077fbef80d7da503ae430436&person=orla&region=Torso&study=cut) improves the neckline and hip windows over broad colour masks, at the cost of back coverage. [Ignoring garments during measurement](../proof/82-references/README.md#ignore-clothing-in-the-fields) reduces seam artefacts. [Sanaa’s leg openings](http://127.0.0.1:5204/references/?study=edges&person=sanaa&region=Hips) still coincide with sharp changes. [Orla’s opening test](http://127.0.0.1:5204/references/?study=selected&person=orla&l=eight&r=eight&region=Neckline&opening=v&drop=26&dropB=31) loses all eligible colour in the last third of the deeper V. [Arun’s swim briefs](http://127.0.0.1:5204/references/?study=men&person=arun&region=Torso&areas=1) remove an unnecessary upper panel in a separate post-test trial. His front skin proxy rises from 83% to 93%, but the new foot normal fails review. [Removing the hip bands](http://127.0.0.1:5204/references/?study=hipfit&opening=hip&drop=44) raises Orla’s eligible surface to 74% on a new fit. [Text alone](http://127.0.0.1:5204/references/?study=fresh) drops the centre strap and restores the hip bands. [Explicit profile instructions](http://127.0.0.1:5204/references/?study=regions&region=Hips&u=L+45&v=L+45) still produce broad sides. [Round masks](http://127.0.0.1:5204/references/?study=minimal) are the preferred text-only colour example. Omitting shape instructions brings back a bandeau. [Explicitly disconnected shapes](http://127.0.0.1:5204/references/?study=gap&region=Hips&u=L+45&v=L+45) still leave hip bands. [Editing the generated turn](http://127.0.0.1:5204/references/?study=sides&region=Hips&u=L+45&v=L+45) clears both sides. Treat the new colour as inferred. [One text-only draw with matte pigment](http://127.0.0.1:5204/references/?study=pigmentedit) clears both hips with [more shading than a flat overlay](http://127.0.0.1:5204/references/?study=pigment). Depth and normal transfer remain untested on this candidate. [An illustrated mannequin](http://127.0.0.1:5204/references/?study=shell) retains continuous paint and large markers. Covered skin and undistorted shape remain unknown.
- [x] **2.2** Which views and levels of detail give us enough evidence to reconstruct the whole person, including the face, hands and easily hidden areas? 21 December 2026 · Keep eight level body views, a head ring with crown and underside, and overlapping palm, dorsum, thumb edge, instep, lateral and sole close-ups. The [calibrated controls](../proof/82-references/README.md#cameras) gain 14–15 points from four to eight views. [Separate camera check](http://127.0.0.1:5204/sculpt/?a=50193e9360c94cef79e87bf1a3e77aa4c539d71b3ad2dd366bee1d4933d48e26&b=cbc53201092d1ecf32aafd7878737b31f58c1c20784ac991fd6659debb491e18&v=1&mode=errors&source=mask) favours using two rear obliques with the four main views over intersecting all eight. Wrists remain fragile.
- [x] **2.3** How can we generate that set while keeping identity, proportions, pose and skin markings consistent? 21 December 2026 · [Eight head anchors](../proof/82-references/README.md#anchors-and-scope) identify the corresponding guide on 15/15 development views, up from 12/15 with one. Generate the body as a single turn, condition its fields and close-ups on that sheet and preserve the original colour. [All seven selected turns](../proof/82-references/README.md#identity-within-a-turn) matched their own opposite oblique in both directions. The original one- and eight-guide trials tied on that measure. [Ren](http://127.0.0.1:5204/references/?study=contourmatch&person=ren&u=R+45&v=R+45) shows how the hands, proportions and individual marks can still drift.
- [x] **2.4** What detail survives from the whole silhouette down to individual skin pores? Where would different references improve the sculpt or texture, and which images can we drop? 21 December 2026 · [Cheek samples](../proof/82-references/README.md#texture-samples) show broad colour agreement and little fine correspondence. Drop the shoulder redraw and full-size body maps. [4K and 8K fields](http://127.0.0.1:5204/sculpt/?a=06e11f99e4b2716d50e26a49b31c74a6fe6cc4c541ee5e2b335527166510576f&b=cbc53201092d1ecf32aafd7878737b31f58c1c20784ac991fd6659debb491e18&v=3&mode=errors&source=mask) give 87.29% and 87.32% mean overlap on Orla's four other views. Allowing [±1% registration error](http://127.0.0.1:5204/references/?batch=approved&tab=shift) reduces eligible colour on the development five from 67% to 47%. Pore positions remain unverified.
- [x] **2.5** Which set should we standardise for scripted production, given the quality, consistency and cost per usable set? 21 December 2026 · [Inspect the recipe and alternatives](http://127.0.0.1:5204/references/?batch=development&guide=1). Keep the hairless head, one eight-angle 8K body in opaque V masks, 4K fields and a 4K right hand and foot atlas with its own fields. [Eight views](http://127.0.0.1:5204/references/?study=cutsurface) cover 69.5% of the rough body on Orla. Edited swimwear wins at the centre front and loses at the back. The five selected sets cost an estimated $6.37 plus one unpriced refusal in 30 submissions. [Normal fallback](../proof/82-references/README.md#normal-evidence) uses depth again.
- [x] **2.6** Orla, Arun, Mara, Ivar and Ren each have an approved, replayable set of colour, depth and normal references from that recipe. 21 December 2026 · [All five approved](http://127.0.0.1:5204/references/?batch=development) for visible colour and coarse measurements. Keep [Arun’s iris colour](http://127.0.0.1:5204/references/?set=2162fdbcd05b8bf45897cd2746cb62c4c591ad3c2b1c022aa7d1b5a85a99e233&tab=skin) and [Ivar’s scar](http://127.0.0.1:5204/references/?set=3cab4abc01eb286f948e31430f71f83a675cbae291f50ab03a7d4e37b3e7a882&tab=skin) from their heads. [Ren’s foot](http://127.0.0.1:5204/references/?set=4cbaa77d123f6ff7494308f91a23b14461fe29daf0d96fefa6d0fd25884cef35&tab=feet) overlaps its far counterpart. [Five clean replays](../proof/82-references/development.json) restored every report in 66–71 seconds each without provider access. All 120 exported views reopened and 25 GLBs validated. A [clean replay of all seven reviews](../proof/82-references/pack_replay.json) including the diagnostic tabs took 919 seconds, then 12 seconds from cache.
- [x] **2.7** Does the frozen recipe produce usable reference sets for Sanaa and Lev within the same budget? 21 December 2026 · [Both first attempts](http://127.0.0.1:5204/references/?batch=first) approved and replayed unchanged under the [frozen contract](../proof/82-references/freeze.md). [Six requests each](../proof/82-references/first.json), zero retries, $2.39 estimated plus one unpriced refusal against a $3.50 forecast. [Sanaa](http://127.0.0.1:5204/references/?study=selected&person=sanaa) has only 58% eligible colour. Her [rear hip windows](http://127.0.0.1:5204/references/?study=selected&person=sanaa&u=Rear&v=Rear&l=eight&r=eight&region=Hips&opening=hip&drop=49&dropB=44) lose over 99% at both heights. [Lev](http://127.0.0.1:5204/references/?set=c9919b157bd0045c73dd5cfa38a6ba1c6eda90c2e934c4b9b25d9fbf759e8ff6&tab=slopes) needs the declared depth-derived body normals. [All 168 registered views and 35 reloaded meshes](../proof/82-references/cast.json) passed the export checks.

## Phase 3. Full-body sculpting

**Produce a full-body sculpt that holds up as we zoom from the whole silhouette down to individual skin pores.** At [macro range](full-character.md#macro-inspection-of-the-sculpt), the skin should have convincing relief that varies naturally across the face and body. We want to see that quality in the sculpt before adding skin colour and materials in Phase 5.

Use the shared design from Phase 1 and the references chosen in Phase 2. Rebuild the solver if the evidence calls for it. The person should look natural from every angle, including regions where separate references meet.

- [ ] **3.1** One complete sculpt preserves the intended proportions without copying garment pressure into anatomy.
  - 21 December 2026 · [Three photographic views and one unused angle](../proof/83-body/DIRECT.md#the-first-sculpt) · The shared rough solver reached 80.0% unused outline overlap. [Gradual filtering](http://127.0.0.1:5204/references/?person=orla&a=7a8a79181743d1a99ed952ed83fc3206bcd9c75320988b4148d3b213e97f7613&b=7a8a79181743d1a99ed952ed83fc3206bcd9c75320988b4148d3b213e97f7613&region=Torso&l=guardNormal&r=broadNormal) makes the circular edges fainter. The silhouette seed still leaves a shelf across both arms. No technical approval.
  - 21 December 2026 · [Trim the initial volume using visible depth](../proof/83-body/DIRECT.md#using-depth-earlier) · 85.64% on the same unused angle. The arms separate more cleanly at chest height, with new gaps near the outer contour. Keep for comparison with a wider set.
  - 21 December 2026 · [Three separate 47.6 MP views](../proof/83-body/DIRECT.md#can-independent-photographs-help-the-sculpt) · [Unused oblique](http://127.0.0.1:5204/sculpt/?a=2947754792a114f4e64b7e17e2a5068e30cc22fb51bb1db24353eef7f420677f&b=8b04a3256a36cb500b0497bbaee01013dc04b2891a32314cf112df0f45b75bfc&v=1&mode=errors&source=mask) 78.4%. Check the wrists, hips and feet. Camera and pose remain limiting factors.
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
