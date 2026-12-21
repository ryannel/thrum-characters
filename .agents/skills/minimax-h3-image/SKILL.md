---
name: minimax-h3-image
description: Write MiniMax H3 Image prompts and build reproducible stills and multi-reference edits with ComfyScript. Use when creating or revising a character image, composing a sheet or diagnosing drift with H3 Image in ComfyUI or on RunPod. For H3 video and LoRA training use separate guidance.
---

# MiniMax H3 Image

Decide which image is being changed and which features may move. For Thrum, use [the casting decision](../thrum-casting/SKILL.md). A requested change of build or face creates a candidate. Keep the approved source and its private bytes intact until sign-off. A character name or a trigger learned by another checkpoint cannot reproduce a face here.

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

Write what reached the camera. Describe one source of light, what fills the shadows and how the light changes across the skin. A faint shine along the nose, quieter cheeks and a soft shadow under the chin give the model different things to draw. Skip “photorealistic”, rendering terminology and blanket demands for sharp pores. Those are practitioner findings to check on the actual subject. For a turn, keep the camera level, the floor visible, the light fixed and the whole figure in focus. Film grain, defocus and retouching can hide failure.

Compare against the donor and the last result separately. Check at matched eye spacing first, then at native resolution. A believable photograph can still be the wrong person. If the change improves skin but shifts the eyes, mouth or silhouette, keep it as a lighting study. Never count newly drawn speckles as measured texture.

## Running and reviewing

Use [the ComfyScript study](../../../proof/83-body/h3.py) and [operating notes](../../../proof/83-body/H3-IMAGE.md). Keep the controller key off the pod. Budget before renting and respect the approved data transfer, region and stop time. Check current [licence and acceptable use](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/blob/main/LICENSE) and any applicable written waiver before reuse or publication.

- Use the image DiT, image VAE, MiniMax Qwen3-VL encoder and `MiniMaxH3ImageConditioning`. Connect the VAE for image anchors. The pinned node takes `images.image_1`, `images.image_2` and so on. Its vision input uses a 1,024 px short edge and its VAE guide a 1,024–2,048 px short edge. Set both output dimensions explicitly on a 32 px grid.
- [ComfyUI's edit template](https://github.com/Comfy-Org/workflow_templates/blob/main/templates/image_minimax_h3_image_edit.json) uses six steps, CFG 1, Euler and simple. Treat LCM and larger canvases as experiments. Freeze the final prompt or store the exact expansion. Do not expand an already authored edit silently.
- Keep the same seed across tweaks. Pin guide order and hashes, crop rectangles, graph, weights, dimensions and sampler. A seed cannot lock identity when conditioning or the noise grid changes. Retain the lossless PNG and receipts for offline replay.
- Compare like angles at equal scale and inspect the native face, fingertips, boundaries and worst discrepancy in the shared viewer. Report returned versus requested resolution and cost. Mark unsupported details as inferred. A 48 MP file alone says nothing about whether freckles or pores repeat across views. Return the marked link with the evidence for the decision.
