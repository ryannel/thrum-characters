---
name: minimax-h3-image
description: Write MiniMax H3 Image prompts and build reproducible stills and multi-reference edits with ComfyScript. Use when creating or revising a character image, composing a sheet or diagnosing drift with H3 Image in ComfyUI or on RunPod. For H3 video and LoRA training use separate guidance.
---

# MiniMax H3 Image

Decide which image is being changed and which features may move. For Thrum, use [the casting decision](../thrum-casting/SKILL.md). A requested change of build or face creates a candidate. Keep the approved source and its private bytes intact until sign-off. A character name or a trigger learned by another checkpoint cannot reproduce a face here.

For controlled figure turns, see [the first paired camera and skin checks](../../../proof/83-body/H3-TURN.md#camera-and-skin-checks). Anchor each angle at the same front. Use the matching rendered pose first. A correct outline can coexist with extra fingers, strong directional shadows and an invented skin pattern. Keep camera predictions, raw normals and mesh fields distinct. Check colour boundaries in at least one oblique before deciding that a flat mark is safe for the solver.

## Writing the prompt

**From words** describe the finished photograph in natural sentences. Establish the count, framing and main subject first. Specify the physical relationships that will show the requested difference. For a character sheet give rows, columns, reading order, constant pose, equal scale, floor line and outer margins. Say when the frame has no lettering. Leave pixel dimensions and seed to the graph.

**From pictures** inspect every guide. Put the base composition first. Send only evidence useful to this view. For a single figure from a sheet, use the matching panel first so the model need not undo the grid. A second guide can provide side projection. A crop can give a face more conditioning area, but it contains no extra observation.

Use [MiniMax's edit grammar](https://github.com/MiniMax-AI/MiniMax-H3-Image/blob/main/skills/h3-image-prompt-writing/references/edit-en.txt) in one paragraph.

1. Bind each independent source to a stable `<Subject N>` using `<Picture N>` in attachment order. A donor can be just a colour or a shape. Number only what the edit needs.
2. Start the result with `The target image` and define its count, layout and framing. For each binding state whether it stays intact, changes in part or supplies a specific attribute. Full preservation is only accurate if position, appearance and role all stay the same. A turn is a change.
3. Describe the new visible surfaces and what fills vacated areas. End when the change is specified. Prefer a single clear edit over conflicting references, repeated quality tags or a list of prohibitions.

For example, “The ceramic jug in <Picture 1> is <Subject 1>. The blue glaze in <Picture 2> is <Subject 2>. The target image shows one jug in its original position. <Subject 1> keeps its shape, handle and painted motif. <Subject 2> supplies only the blue colour on the unpainted body. The original highlights still follow the curved surface.”

For a human capture keep the adult figure opaque and covered. A colour instruction cannot certify that a covering is flush. Inspect edges, compression, bands and seams in the colour, depth and normals before fitting. [Orla's archived failure](../../../proof/83-body/HANDOFF.md) shows why. Do not copy prompts or sampler settings from H3 video or Krea training recipes.

## When faces look synthetic

Start with the [photographic brief and comparison](../../../proof/83-body/H3-IMAGE.md#photographic-brief). Give the portrait sole responsibility for likeness. If another guide supplies the body, say where its influence ends. Preserve the small differences between the eyes and corners of the mouth. Omit a second verbal casting of the face, especially intensified colour, arch and symmetry.

For skin capture, use flat neutral light. Describe symmetric diffuse sources, frontal fill above and below the lens, matte colour, no visible shine and the entire figure in focus. Keep the floor, exposure and background constant. Avoid film grain, defocus, cosmetic retouching and lists of quality tags. Cross-polarisation in a prompt describes an appearance. Generated RGB contains no measured diffuse/specular separation.

Check lighting in the [front comparison](../../../proof/83-body/H3-TURN.md#front-comparisons). Inspect the nose, brow, cheeks, hands and torso for clipping, directional shading and reflected light. Compare paired patches in linear light. A diffuse instruction can lose to an input photograph. The first six Orla fronts all exceeded the project's third-stop side screen. Keep a beautiful but uneven image for identity or proportion only.

Compare against the donor and the last result separately. Check at matched eye spacing first, then at native resolution. A believable photograph can still be the wrong person. If the change improves skin but shifts the eyes, mouth or silhouette, keep it as a lighting study. Never count newly drawn speckles as measured texture.

## Building a turn

Read [the evidence and sources](../../../proof/83-body/H3-TURN.md) before choosing a recipe. Distinguish the **H3 Image** checkpoint from H3 video workflows even when the titles overlap. Use the [official still instructions](https://github.com/MiniMax-AI/MiniMax-H3-Image/tree/main/skills/h3-image-prompt-writing) first. Preserve a base frame, original portrait, order, crops and the exact submitted graph. For a face donor try a native crop with scalp and jaw included. If two guides contain competing faces, keep a separate experiment that excludes the face from the body input. Check body proportions after cropping.

Try a single sheet for continuity and separate frames for detail. State the reading order in words. In a single-view edit use one fixed anchor for the entire orbit. Each successive re-edit can accumulate a new identity, new fingers and a new camera. Use image-left or image-right for the nose and toes, identify the visible ear, palm or back of hand and state which limb hides the other. Specify azimuth separately from height and elevation. A named bearing in a prompt is a target.

For difficult cameras test an orthographic dummy with nose, hands and feet. Assign the dummy only the camera, proportions, pose and opaque colour placement, then the photographic guide the actual person. Compare against the same target requested in words. Check for borrowed facial structure, material, camera scale and altered colour coverage. Use independent projected landmarks and a second view to check correspondence. If other views fail, retain the first good frame as a proposal and the failures as evidence.

For garment pressure, use [the editable form study](../../../proof/83-body/H3-TURN.md#geometry-and-colour). Fit broad proportions first. Hold back an oblique and a rear panel. Render depth and normals from the neutral form before applying any colour layer. Replay after swapping layers. Compute colour masks in object space so the same patch rotates with the surface. Keep model predictions separately to expose disagreement. A contact ridge present only in predicted maps is a reason to exclude that area. Keep all hidden anatomy and detail marked as supplied by the prior. Never describe a mannequin map as measured character geometry.

## Choosing a sampler

Run a same-size comparison first. The pinned [community sampler](https://github.com/igorls/comfyui-h3-sampler/tree/b50253713a8ae0936f88083c59cb3cdaadf752b4) offers six spectral evaluations or eight with a late texture step. Both keep six distilled intervals. Its classic texture setting uses a different noise schedule. Record which was used. A 16 MP baseline is useful before a 48 MP trial. Compare within a canvas at one seed. Changing resolution, GPU or quantisation can change composition. A new realism LoRA adds another variable. Check that the adapter is for stills and loaded successfully, then inspect the same face and hand without it. Preserve raw frames and all failures.

## Running and reviewing

Use [the ComfyScript study](../../../proof/83-body/h3.py) and [operating notes](../../../proof/83-body/H3-IMAGE.md). Keep the controller key off the pod. Budget before renting and respect the approved data transfer, region and stop time. Check current [licence and acceptable use](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/blob/main/LICENSE) and any applicable written waiver before reuse or publication.

For a rolling two-hour stop use the [bounded session controller](../../../proof/83-body/h3_session.py). Read the [rental checklist](../../../proof/83-body/H3-TURN.md#rental-and-provenance). The provider must report a valid stop before upload. Refresh during active work only and keep an absolute cost limit. Fetch, verify and terminate promptly. Never deploy a background process that can renew itself indefinitely.

- Use the image DiT, image VAE, MiniMax Qwen3-VL encoder and `MiniMaxH3ImageConditioning`. Connect the VAE for image anchors. The pinned node takes `images.image_1`, `images.image_2` and so on. Its vision input uses a 1,024 px short edge and its VAE guide a 1,024–2,048 px short edge. Set both output dimensions explicitly on a 32 px grid.
- [ComfyUI's edit template](https://github.com/Comfy-Org/workflow_templates/blob/main/templates/image_minimax_h3_image_edit.json) uses six steps, CFG 1, Euler and simple. Treat LCM and larger canvases as experiments. Freeze the final prompt or store the exact expansion. Do not expand an already authored edit silently.
- Keep the same seed across tweaks. Pin guide order and hashes, crop rectangles, graph, weights, dimensions and sampler. A seed cannot lock identity when conditioning or the noise grid changes. Retain the lossless PNG and receipts for offline replay.
- Compare like angles at equal scale and inspect the native face, fingertips, boundaries and worst discrepancy in the shared viewer. Report returned versus requested resolution and cost. Mark unsupported details as inferred. A 48 MP file alone says nothing about whether freckles or pores repeat across views. Return the marked link with the evidence for the decision.
