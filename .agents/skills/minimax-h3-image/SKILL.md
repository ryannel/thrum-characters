---
name: minimax-h3-image
description: Write MiniMax H3 Image prompts and build reproducible stills and multi-reference edits with ComfyScript. Use when creating or revising a character image, composing a sheet or diagnosing drift with H3 Image in ComfyUI or on RunPod. For H3 video and LoRA training use separate guidance.
---

# MiniMax H3 Image

Decide which image is being changed and which features may move. For Thrum, use [the casting decision](../thrum-casting/SKILL.md). A requested change of build or face creates a candidate. Keep the approved source and its private bytes intact until sign-off. A character name or a trigger learned by another checkpoint cannot reproduce a face here.

For a character turn, check the [pose against the proposed cameras](../../../proof/83-body/POSE.md) before generating. Start with one front. Compare it with the approved design, including expression, build, palm orientation, coverage and lighting. Keep the approved source constant through the turn. Use the [photographic study](../../../proof/83-body/DIRECT.md) for measurements and failure cases.

## Choosing the pose input

Inspect every new head input for copied hair, brows and lashes even with an explicit hairless instruction. Check the eyes, full figure and predicted geometry on the exact returned photo. [Two rejected transfers](../../../proof/83-body/COVERS.md#panel-and-dedicated-head) show why a higher-resolution face alone is insufficient.

MiniMax defines pose and composition as properties transferable in an edit. The base still model takes an ordered list of pictures. A skeleton occupies an ordinary picture slot and can affect appearance. Read [Pose, likeness and image order](POSE.md) before wiring the graph.

| Task | First picture | Second picture |
| --- | --- | --- |
| Pose an existing character with base H3 Image | Signed appearance | Pose drawing, with camera and framing assigned explicitly |
| Design from words and a pose | Pose guide | Leave empty |
| Recover a badly missed elevation | Camera guide | Appearance. Recheck for the guide’s body and face |
| Test the Z4z3 v2 pose adapter | Pose source | Original character, using the adapter’s own recipe |

These are starting points for different workflows. Inspect the final conditioning node and exact prompt. Save their input order, sizes and hashes. Do not copy a video ControlNet graph or mix the adapter order into the base recipe. Keep the signed sheet as Orla’s only likeness. Start from the base checkpoint.

## Writing the prompt

When a user supplies wording, preview the exact submitted text and pictures in order. Separate the editable draft from the text and graph used for each completed capture. See [the front comparisons](../../../proof/83-body/COVERS.md). Use one signed source of appearance. A native crop gives it more influence but contributes no additional evidence. Keep the joint drawing separate. Request opaque fitted covers and test their edges in raw depth and normals before approving a surface. A softer colour transition may still produce a ridge.


**From words** describe the finished photograph in natural sentences. Establish the count, framing and main subject first. Specify the physical relationships that will show the requested difference. For a character sheet give rows, columns, reading order, constant pose, equal scale, floor line and outer margins. Say when the frame has no lettering. Leave pixel dimensions and seed to the graph.

**From pictures** inspect every guide. Put the object being edited first unless the selected workflow requires another order. Send only evidence useful to this view. For a single figure from a sheet, specify one photograph and identify the same person across panels. A matching panel alone is a separate control where the brief permits. A crop can give a face more conditioning area, but it contains no extra observation.

Use [MiniMax's edit grammar](https://github.com/MiniMax-AI/MiniMax-H3-Image/blob/main/skills/h3-image-prompt-writing/references/edit-en.txt) in one paragraph.

1. Bind each independent source to a stable `<Subject N>` using `<Picture N>` in attachment order. A donor can be just a colour or a shape. Number only what the edit needs.
2. Start the result with `The target image` and define count, layout and framing. Name exactly what moves and what stays. For example, keep a character’s appearance and expression while transferring the posture from a drawing. Avoid vague requests for partial preservation.
3. Describe the new visible surfaces and what fills vacated areas. End when the change is specified. Prefer a single clear edit over conflicting references, repeated quality tags or a list of prohibitions.

For example, “The ceramic jug in <Picture 1> is <Subject 1>. The blue glaze in <Picture 2> is <Subject 2>. The target image shows one jug in its original position. <Subject 1> keeps its shape, handle and painted motif. <Subject 2> supplies only the blue colour on the unpainted body. The original highlights still follow the curved surface.”

For a human capture keep the adult figure opaque and covered. A colour instruction cannot certify that a covering is flush. Inspect edges, compression, bands and seams in the colour, depth and normals before fitting. [Orla's archived failure](../../../proof/83-body/HANDOFF.md) shows why. Do not copy prompts or sampler settings from H3 video or Krea training recipes.

## When faces look synthetic

Open [Prompt & inputs](../../../proof/83-body/POSE.md#what-changed-in-her-face) before changing any text. Check the actual files, their order, the submitted wording and the model settings. Choose two captures and **Compare prompts** to isolate changed sentences. **Samples** marks matched windows on the forehead, nose and cheeks. Compare redness and contrast at the source’s eye spacing. Changes in shading also affect these numbers. Do not equate detail with identity.

[Check the joint drawing](../../../proof/83-body/POSE.md#signed-sheet-and-joint-drawing) against the full approved character at signed scale. Our 301 px between pupils allowed open lids and a plausible mouth while losing the smile, cheek colour and fine variation. Preserve expression and complexion through the appearance binding. Verify the neck light and lower coverage separately.

First compare the face against the signed design at equal pupil spacing, then at native resolution. Recheck the jaw, lid shape, mouth, expression and distribution of marks. A faithful edit can preserve a drifted face. [All four earlier Orla fronts failed this check](../../../proof/83-body/REALISM.md). Her signed clothed four-view sheet is now the sole appearance source. Exclude earlier generated fronts, other portraits and their crops. If testing extra emphasis, use only a native crop of that same signed sheet. Record its exact bounds and hash, bind it to the same person and keep the original sheet present.

[Explicit frontal fill](../../../proof/83-body/POSE.md#does-asking-for-frontal-fill-help) still left the cheeks 0.58 stops apart. Confirm that colour across the nose and cheeks, iris tone and mouth corners survive. Keep failed lighting trials out of appearance conditioning.

In a photographic edit, describe the surface sparingly and preserve age and expression. Lists of fine lines exaggerated age here. Asking for equally fine texture on the neck and hands produced a band of parallel ridges. Deleting that one sentence at fixed seed removed them. Inspect **Low**, **Lines**, **Soft** and **Plain**, including the unmentioned regions, the shadow under the chin and the background at 1∶1. The same seed can reproduce fine background noise as convincingly as skin variation. Require a stronger correspondence check before interpreting an apparent pore as recovered detail.

Keep the [photographic brief](../../../proof/83-body/H3-IMAGE.md#photographic-brief) separate from casting. For a posed scan, bind the first picture to the adult subject’s complete likeness and body proportions. Give the second picture the camera, framing and pose. Preserve both attributes explicitly. Let the signed image describe the person. Omit a verbal description of the face, vague partial retention, lists of traits and off-camera anatomy. Specify only the required changes, coverage and capture conditions.

For skin capture, use flat neutral light. Describe symmetric diffuse sources, frontal fill above and below the lens, matte colour, no visible shine and the entire figure in focus. Keep the floor, exposure and background constant. Avoid film grain, defocus, cosmetic retouching and lists of quality tags. Cross-polarisation in a prompt describes an appearance. Generated RGB contains no measured diffuse/specular separation.

Check lighting in the [front comparison](../../../proof/83-body/H3-TURN.md#front-comparisons). Inspect the nose, brow, cheeks, hands and torso for clipping, directional shading and reflected light. Compare paired patches in linear light. A diffuse instruction can lose to an input photograph. The first six Orla fronts all exceeded the project's third-stop side screen. Keep a beautiful but uneven image for identity or proportion only.

Compare against the donor and the last result separately. Check at matched eye spacing first, then at native resolution. A believable photograph can still be the wrong person. If the change improves skin but shifts the eyes, mouth or silhouette, keep it as a lighting study. Never count newly drawn speckles as measured texture.

## Decide whether another image is worth it

Use `THRUM_OFFLINE=1 .venv/bin/python proof/83-body/h3_feet.py --check` and open [Orla’s camera study](http://127.0.0.1:5204/references/?orbit=5023ec80162c16d1d502b417185ce989f3331eda7f604ca1d2f92fea7dc69254) before buying more angles for this turn. Compare the score for the affected region on the same unused photographs. Inspect the corresponding native pixels and closed fit. Copy the marked link before changing inputs. For foot errors, [test the lens and toe crops](../../../proof/83-body/ORBIT.md#what-the-feet-reveal) before buying a new angle.

Use [five cameras](../../../proof/83-body/ORBIT.md#can-we-drop-one-profile) for a quick body estimate when the arms, hands and both hips are visible. Orla’s front, left front oblique, rear, left profile and right front oblique nearly matched six on unused outlines. Include the opposite profile to check asymmetry, depth and normals. Inspect the other four photographs for additional skin, crown and underside visibility before including them in the shape fit. An outline win does not prove a face or hand matches. The warm-skin classifier is specific to this subject.

Check the raw blue boundary and the fitted surface separately. A difference in limb depth across views can form a crease where the hollow front is smooth. Project native patches through the actual mesh and compare against a same-image round trip. If different angles lose correspondence, leave the fine pattern unverified. A clearer crop of the same pixels adds no independent evidence.

## Building a turn

Run `.venv/bin/python proof/83-body/h3_orbit.py --plan`. The [subject file](../../../proof/83-body/orla-orbit.json) pins the appearance source, design height, requested bearings, attempts and selected images. Add `--view left45` or `--attempt shot_orla_left45_guide` to see the actual source order before a submission. The [first oblique](../../../proof/83-body/ORBIT.md#reproduce-the-first-control) kept the face recognisable but turned only about 33°. Use **Prompts** to compare the submitted text. Keep a new attempt on its own receipt.

Check both nose and toes before trusting a filename. The [left request](../../../proof/83-body/ORBIT.md#establish-the-direction) produced a second right profile. Compare joint fit, bilateral spans and the point map. These share predictions and can fail together. Inspect the silhouette and ankle levels. A front or rear view is especially weak evidence for elevation. For a guided attempt compare the camera diagram, output, outline error and native face and fingers. Keep the diagram out of the sculpt inputs.

For a new body capture, check the [pose against every camera](../../../proof/83-body/POSE.md) before renting. Hold one rig pose through the whole turn. Inspect the profile waist, shoulder line, finger gaps and underside of the jaw. For Orla keep the Open hands joint locations. The [blank-faced shaded guide](../../../proof/83-body/POSE.md#when-the-pose-becomes-the-body) followed by the signed sheet transferred the generic torso and both eyes closed. Check for an explicit open gaze before asking for bare lid margins. Compare the returned silhouette against the guide and the signed clothing. A near-perfect outline match to a generic rig can mean the wrong physique.

When recovering a missed camera angle, test the camera condition first and the approved photograph second. Bind one role to each in the prompt. In the [elevated pair](../../../proof/83-body/ORBIT.md#camera-first) that change and explicit framing took the upper view from nearly level to a 33.8° joint estimate. For a plain pose guide, run `.venv/bin/python proof/83-body/h3_projection.py --standard high left`. This renders the unmodified MakeHuman body in grey. Keep the opaque coverage instruction in one place in the prompt. Verify the actual photograph. A template can leak its face, limb angles and proportions.

Compare the lateral spans of eyes and ears to shoulders, elbows and wrists relative to the original front. Reject a [head-only turn](../../../proof/83-body/ORBIT.md#a-turn-of-the-head). A high overlap after camera fitting can hide this failure. At steep angles compare elevation from joints with elevation from shape before trusting point-map distances. Local predictions can recover clearer facial features from the same pixels. Compare full and crop fields before using those details.

1. Keep rotation in the camera manifest. Describe a single still from that viewpoint. Omit the support, even the words “invisible turntable”. The [glass trial](http://127.0.0.1:5204/references/?person=orla&a=2c0824b1bd787393dc9a77e0d07d9c8ce07d3cc125845196ce40e733b432512f&b=2c0824b1bd787393dc9a77e0d07d9c8ce07d3cc125845196ce40e733b432512f&u=R+135&v=Low&region=Feet&free=1) drew glass and reflected feet while missing the elevation. For a low view ask to see both soles against continuous grey. Check which surfaces face the lens, whether the foot mask includes a reflection and whether the estimated elevation is plausible. This simpler wording is a proposal until tested.
2. Set the features that stay constant once. Put a change of proportions in the design review, then use that design in every camera. Asking one profile to change shape invalidates a strict rotation test.
3. Give coverage in one place. Name only landmarks relevant to this camera. For a rear view describe the location of the visible patch with a direction towards its lower boundary. Leave out front anatomy, facial expression and wardrobe terms. Keep opaque central coverage. Do not recast it in a second negative instruction.
4. Finish with the lighting, background and framing. Inspect the final text recorded in the graph. A new paragraph can undo an earlier constraint. Judge the photograph, camera measurements and geometry separately.

Measure the transition as well as the centre. In the [four rear photographs](../../../proof/83-body/DIRECT.md#useful-colour-after-the-fade), deleting both mentions of “seat” and simplifying the prompt produced the narrowest patch. The fade more than doubled. After a 1% margin, the gain over the original was only 0.37 percentage points. Measure the upper window separately. Keep the central pigment opaque. Each colour output needs its own predictions. **Edge samples** isolates the top of the lower patch. Include the whole boundary when checking for a defect, then check whether the jump coincides with a leg crease.

Read [the evidence and sources](../../../proof/83-body/H3-TURN.md) before choosing a recipe. Distinguish the **H3 Image** checkpoint from H3 video workflows even when the titles overlap. Use the [official still instructions](https://github.com/MiniMax-AI/MiniMax-H3-Image/tree/main/skills/h3-image-prompt-writing) first. Record the exact inputs, order, crops and submitted graph. Before adding a crop, check the native original and the model’s actual input sampling. A second crop of the same photograph cannot verify invented detail.

Try a single sheet for continuity and separate frames for detail. State the reading order in words. In a single-view edit use one fixed anchor for the entire orbit. Each successive re-edit can accumulate a new identity, new fingers and a new camera. Use image-left or image-right for the nose and toes, identify the visible ear, palm or back of hand and state which limb hides the other. Specify azimuth separately from height and elevation. A named bearing in a prompt is a target.

When a sheet repeats the front and back instead of providing obliques, keep it as a failure. Ask for one camera per file, with visible landmarks, the viewing direction and the stationary pose. Check the nose, ear, palms, heels, occluded limbs and joint residuals. Use an outline projection from the original observations as a second check. Only label a target as achieved after inspecting the result.

For flat colour coverage, request an opaque continuous colour change in the original image, with unbroken shading. Inspect at native size. Preserve the actual borders and all raw predictions. Test sensitivity to a flat extra mark on clear skin. A ridge induced by colour alone can corrupt geometry. Record what you exclude, keep the full silhouette and check the reloaded mesh against unused views. Never treat a filled gap as a measurement.

Use the [paired controls](../../../proof/83-body/DIRECT.md#separating-hue-and-brightness) to distinguish a visible seam in the generator from a colour response downstream. Repeat the original crop first, then compare a test spot, a neutral mark with matching luminance and a tint at constant luminance. Compare depth only after registering scale and offset on distant foreground. Grey can still induce false geometry. Keep edited inputs out of the texture bank.

For soft coverage keep an uninterrupted opaque core. Put the chest transition inside the outline. Keep the pelvic top low, with level corners. Let a side transition extend outside only as needed for full coverage. Inspect the back, underside and obliques separately. Reject a band, ring, fold or missing coverage. Check the [fixed-pixel test](../../../proof/83-body/DIRECT.md#edge-softness) and the original predicted fields. A colour threshold can lose the neutral part of a fade. Never infer texture beneath the covering from the softened RGB.

When judging a turn, check the feet and hands before the face. The [48 MP pilot](../../../proof/83-body/DIRECT.md#single-camera-pilot) produced a plausible oblique head with a body within a degree of frontal. A prompt or file name is insufficient evidence to count an angle.

For a single high-resolution source, record how many pixels of each feature reach the predictor. Compare the full result with [native windows of that same photograph](../../../proof/83-body/DIRECT.md#measurements-from-a-single-frame). Reproject both to the same pixel centres. A crop can change the inferred depth scale and add convincing surface structure. Test it against another angle before using it. Do not silently merge the fields.

When the brief changes partway through a rotation, keep the old prompt on its original receipts. Label new views by revision, use the same source independently and [measure the visible profiles](../../../proof/83-body/DIRECT.md#testing-two-changes-of-proportion). Compare angle, limb occlusion, posture and lighting before attributing a difference to shape. A revised candidate still needs sign-off.

## Choosing a sampler

For a high-resolution reference edit start with [the community workflow](https://huggingface.co/buckets/n8te0/diffusion/tree/Minimax-H3-Image-20MP/Minimax-H3-Image-20MP.json) as a control. Use BasicGuider, Simple at six steps and denoise 1, SamplerLCM with noise 1.10 to 0.90 and clipping 0. Save a lossless original. For comparison use Euler and keep the seed, dimensions, guides, weights and prompt identical.

Avoid chaining camera edits. If the source and edit share a seed and dimensions, inspect the backdrop and wrists at 1∶1. Try a separate edit seed before reducing resolution. [A paired test](../../../proof/83-body/DIRECT.md#checking-high-resolution-settings) substantially reduced speckle this way. The proximity of two seed numbers carries no promise of similar faces. For hairless capture describe both open eyes, iris, pupil, sclera and eyelid creases explicitly. Reject a missing feature even if the pose network reports keypoints.

Run a same-size comparison first. The pinned [community sampler](https://github.com/igorls/comfyui-h3-sampler/tree/b50253713a8ae0936f88083c59cb3cdaadf752b4) offers six spectral evaluations or eight with a late texture step. Both keep six distilled intervals. Its classic texture setting uses a different noise schedule. Record which was used. A 16 MP baseline is useful before a 48 MP trial. Compare within a canvas at one seed. Changing resolution, GPU or quantisation can change composition. A new realism LoRA adds another variable. Check that the adapter is for stills and loaded successfully, then inspect the same face and hand without it. Preserve raw frames and all failures.

## Running and reviewing

Use [Orla Studio](../../../notebooks/README.md) for user-directed experiments. Start at **Fast draft** (4.2 MP, unmeasured), use **Reference** (16.6 MP) for framing and reserve **Detail** (47.6 MP) for inspecting fine structure. Recheck the composition at each size. [Matched A40 runs](../../../proof/83-body/H3-TIMING.md) took 2.44–3.12× longer at Detail than at Reference. Record setup, transfer and render separately. Read saved timings before estimating a new take. Opening the notebook, running its cells and previewing changes are offline actions.

**Original recipes** in Studio reads the exact Nano Banana submissions for the four body and head views. **Edit in H3** carries over the portrait, seed and prompt. Treat the result as a new candidate. For freeform tests choose **Create image → Start blank**. Use text alone or add up to three ordered pictures. **Generate** submits once to an already prepared pod and collects inline. Pin the seed for comparisons. A completed identical request reopens locally. For an independent repeat, record a new seed. Use **Saved takes → Use as face** for a selected headshot. Inspect picture 3 at full size and compare the other inputs before rendering. The approved sheet stays intact. Only **Body capture** produces candidates for measurement. Reopening restores the last preview of each editor without resubmitting.

Before buying measurements, inspect **Photo rim** if offered. It uses only the saved RGB. [A dark rim](../../../proof/83-body/REVISED-FRONT.md#does-the-cover-reach-the-exported-surface) located a raised edge on Revised and missed another on Flush. Open the full photo and inspect every transition. After exporting, compare **Quality → Cover edges** at the same camera. Keep the source, masks and measured fields untouched.

On a covered Detail front, [choose measurements](../../../notebooks/README.md#inspect-a-first-hollow) before submitting. Extra regions and four depth offsets use the same picture. Check time left, collect both outputs and end the rental before rebuilding locally. Use [the front checks](../thrum-front-fields/SKILL.md) before treating a change in colour as a surface feature.

Use [the ComfyScript study](../../../proof/83-body/h3.py) and [operating notes](../../../proof/83-body/H3-IMAGE.md). Check [elapsed time and cost at 47.6 MP](../../../proof/83-body/POSE.md#which-gpu-fits-the-current-graph). A 48 GB A40 has run the pinned two-input graph. Budget setup, rendering and transfer before renting and respect the approved data transfer, region and stop time. Check current [licence and acceptable use](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/blob/main/LICENSE) and any applicable written waiver before reuse or publication.

Use [Thrum RunPod](../thrum-runpod/SKILL.md) to check existing work, budget elapsed time, verify a rolling two-hour stop and confirm deletion. Do not copy controller secrets to a GPU.

- Use the image DiT, image VAE, MiniMax Qwen3-VL encoder and `MiniMaxH3ImageConditioning`. Connect the VAE for image anchors. The pinned node takes `images.image_1`, `images.image_2` and so on. Its vision input uses a 1,024 px short edge and its VAE guide a 1,024–2,048 px short edge. Set both output dimensions explicitly on a 32 px grid.
- [ComfyUI's edit template](https://github.com/Comfy-Org/workflow_templates/blob/main/templates/image_minimax_h3_image_edit.json) uses six steps, CFG 1, Euler and simple. Treat LCM and larger canvases as experiments. Freeze the final prompt or store the exact expansion. Do not expand an already authored edit silently.
- Keep the same seed across tweaks. Pin guide order and hashes, crop rectangles, graph, weights, dimensions and sampler. A seed cannot lock identity when conditioning or the noise grid changes. Retain the lossless PNG and receipts for offline replay.
- Compare like angles at equal scale and inspect the native face, fingertips, boundaries and worst discrepancy in the shared viewer. Report returned versus requested resolution and cost. Mark unsupported details as inferred. A 48 MP file alone says nothing about whether freckles or pores repeat across views. Return the marked link with the evidence for the decision.
