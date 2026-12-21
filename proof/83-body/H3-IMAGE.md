# MiniMax H3 Image with ComfyScript

Follow-up study · [Photographic comparisons, camera control and RunPod leases](H3-TURN.md).

[Prompting skill](../../.agents/skills/minimax-h3-image/SKILL.md) · [Graph and exact prompts](h3.py) · [Weight manifest](h3-models.json) · [Model choice and licensing](open-weights.md)

## A controlled edit

Start with the approved Orla design. The user then supplied a new portrait and requested a closer resemblance to [Ciara](https://github.com/ryannel/media-lab/tree/e7d006f8693d1c4ff3f399f59c155e5f07781137/characters/ciara). This creates a proposed design change. Ciara's character notes and selected Krea recipes inform the brief. The supplied portrait takes precedence where they differ. No Ciara training data, video checkpoint or LoRA enters this edit.

The first input in both trials is the 765 × 1,312 front panel of the approved sheet. A single panel encourages one person in frame. Both prompts describe the desired changes to face, physique, hair, pose and opaque technical coverage. A uses those words for facial identity. B adds the user's portrait and only the sentences that assign its role. Exclude its hairstyle, jewellery, framing, lighting and head tilt. Use the same full-body canvas, sampler and seed. Both have an image guide. This tests the incremental cost and benefit of a second guide plus its binding text. It cannot isolate all image conditioning from text-only generation.

### Prompt choices

[MiniMax's prompt skill](https://github.com/MiniMax-AI/MiniMax-H3-Image/tree/main/skills/h3-image-prompt-writing) treats new compositions and edits differently. Its [editing reference](https://github.com/MiniMax-AI/MiniMax-H3-Image/blob/main/skills/h3-image-prompt-writing/references/edit-en.txt) assigns relationships to subjects rather than captioning every source in full. Place the result after the definitions. State which geometry changes. For a face transfer choose the identity as the donor while allowing the shot to turn or relight it. Preserve an object completely only when all of it stays put.

A [practitioner edit example](https://www.reddit.com/r/comfyui/comments/1xz07b3/h3_image_edit_model_is_wild_tips_on_usage_based/) uses a structured caption and several images. That is a useful alternative, not a requirement for JSON. This trial uses one authored paragraph, with no second model rewriting either prompt. The controls borrow the LCM schedule from the [linked high-resolution graph](https://huggingface.co/buckets/n8te0/diffusion/tree/Minimax-H3-Image-20MP/Minimax-H3-Image-20MP.json) and use only built-in nodes. Keep the distinction between that author's 20 MP graph, the [48 MP report](https://www.reddit.com/r/StableDiffusion/comments/1xw9oja/the_minimax_h3_image_is_a_beast_at_ultrahigh/) and [ComfyUI's default edit template](https://github.com/Comfy-Org/workflow_templates/blob/main/templates/image_minimax_h3_image_edit.json).

### Graph

[ComfyScript](https://github.com/Chaoses-Ib/ComfyScript/blob/main/docs/Runtime.md) runs in virtual client mode on the GPU pod. Build both graphs without queueing, inspect the flattened image slots, persist the exact API graph and submit each once. ComfyUI runs on loopback. The pinned encoder and image DiT use INT8, the image VAE uses FP16. The conditioning node receives both CLIP and VAE. Without the VAE the guides would reach only the vision encoder. The output is 5,632 × 8,448 px, 47.58 decimal megapixels. BasicGuider, six simple steps, LCM noise 1.1 → 0.9 and seed 12345 remain fixed. Save the original lossless PNG separately from its receipt.

### Cost and handling

The approved job is one Canadian GPU for two images, zero automatic retries and a combined US$3 ceiling. The operator confirmed a waiver. Keep the inputs and results private. The licence for an external release still needs checking against the actual written grant. No key belongs in a prompt, SSH payload, image metadata or tracked file.

Run from repository root. Store the supplied portrait as `.cache/body83/h3/portrait.png`. The host command below derives the front panel from the pinned sheet and prints the prompts without ordering inference.

```sh
.venv/bin/python proof/83-body/h3.py prepare
```

The following commands describe the paid path for a fresh approved allocation. Do not run these to reopen a result. The request lock intentionally prevents creating another pod in the same directory. Check the unique job name if a response is lost. A transient lookup error is insufficient evidence of deletion.

```sh
.venv/bin/python proof/83-body/h3_pod.py create --gpu a100
.venv/bin/python proof/83-body/h3_pod.py status
# Wait for direct SSH. Prepare only on the confirmed Canadian Secure GPU.
.venv/bin/python proof/83-body/h3_pod.py setup
.venv/bin/python proof/83-body/h3_pod.py logs
# Once the model hashes, CUDA and conditioning node are verified
.venv/bin/python proof/83-body/h3_pod.py render
.venv/bin/python proof/83-body/h3_pod.py logs
# After both receipts exist
.venv/bin/python proof/83-body/h3_pod.py fetch
.venv/bin/python proof/83-body/h3_pod.py terminate
```

On failure, retrieve any completed outputs and logs and terminate the exact pod. The server-side stop is a safety net. Temporary storage disappears on stop. Regional stock and price vary. Check the API readback including expiry before uploading any art. The base image marks system Python as externally managed. Use a pod-only virtual environment. Weights stay outside the Git repository.

## Orla results

21 December 2026 · [Both fronts](http://127.0.0.1:5204/references/?person=orla&a=d786710769e5f82e1cd1eb3889629683027de4ca13a5b25ebcc528b3923d8bdd&b=5dc434bc10d5018c358a141c825d9f2c06ad507a2d67daa260be5da413712ea8&region=Fit) · [Faces](http://127.0.0.1:5204/references/?person=orla&a=d786710769e5f82e1cd1eb3889629683027de4ca13a5b25ebcc528b3923d8bdd&b=5dc434bc10d5018c358a141c825d9f2c06ad507a2d67daa260be5da413712ea8&region=Face) · [Native detail](http://127.0.0.1:5204/references/?person=orla&a=d786710769e5f82e1cd1eb3889629683027de4ca13a5b25ebcc528b3923d8bdd&b=5dc434bc10d5018c358a141c825d9f2c06ad507a2d67daa260be5da413712ea8&region=Face&native=1) · [Hands](http://127.0.0.1:5204/references/?person=orla&a=d786710769e5f82e1cd1eb3889629683027de4ca13a5b25ebcc528b3923d8bdd&b=5dc434bc10d5018c358a141c825d9f2c06ad507a2d67daa260be5da413712ea8&region=Hand) · [Signed sheet vs B](http://127.0.0.1:5204/references/?person=orla&a=e1500060353774322cdf16159c74497290ba22641c4b762b8ea0773cd5b08303&b=5dc434bc10d5018c358a141c825d9f2c06ad507a2d67daa260be5da413712ea8&region=Fit)

**Keep B as the comparison for the next prompt. Neither front is approved.** With [A beside the portrait](http://127.0.0.1:5204/references/?person=orla&a=cf8c553178f5325d7050bc587848d1f06029c49db739c78d3497a173472dcc9f&b=d786710769e5f82e1cd1eb3889629683027de4ca13a5b25ebcc528b3923d8bdd&region=Face), the green irises and field of dark freckles are exaggerated. [B beside the portrait](http://127.0.0.1:5204/references/?person=orla&a=cf8c553178f5325d7050bc587848d1f06029c49db739c78d3497a173472dcc9f&b=5dc434bc10d5018c358a141c825d9f2c06ad507a2d67daa260be5da413712ea8&region=Face) has a closer iris colour and fewer conspicuous freckles. The sharply outlined brow arches, even lash lines, smooth cheeks and more symmetrical smile still look designed. The change to a level head and the different lighting also affect the comparison. I see no broad collapse of sharpness in B at the eyes or hands. This is one seed and a visual judgement. The original signed panel still contains another face. Neither run establishes faithful transfer of individual marks.

The front silhouettes are similar. The blue pelvic panel still reaches the outer hips. The rounded blue chest edges need a side view and corresponding depth and normal checks before any fit. A convincing face cannot settle that question. Neither run supplies a second angle or an independent measurement of pore layout.

| Returned original | Guides in order | Time to receipt |
| --- | --- | ---: |
| A · 5,632 × 8,448 | Signed front panel | 174.342 s |
| B · 5,632 × 8,448 | Same panel, supplied portrait | 177.357 s |

Two submissions, no generation retries. A included model loading, so the difference does not measure overhead per guide. One A100 in CA-MTL-3, 754.47 seconds from request to confirmed deletion at US$2.09/h plus a 160 GB temporary disk estimated at US$0.10/GB/month. **About US$0.44 combined**, including setup and download, before any billing adjustments. The pod was deleted after retrieval. The original allocation is closed.

### Offline replay

With the existing private review bank and signed design in place, keep `body.png`, `portrait.png` and both `description/` and `portrait/` directories under `.cache/body83/h3/`. Each output directory needs `image.png`, `graph.json` and `receipt.json`. The [publisher](h3_review.py) checks the [pinned files](h3-review.json), guide slots, graph, prompts and output sizes, then restores the viewer records without inference.

```sh
THRUM_OFFLINE=1 .venv/bin/python proof/83-body/h3_review.py
```

In the viewer use **Guide vs B** for likeness, **Faces** for matched framing and **1∶1 detail** for sampling. Eye positions and boxes are manual framing aids. Open **Inputs, measurements and limitations** below the images to read the prompts. Mark a spot and copy the link to share the source pixel and framing. The recipient needs the same private cache. These portraits and generated originals stay outside Git.

## Photographic brief

[Candidate C, one paragraph ready to copy](h3-photo.txt) is **unrendered**. Keep the two guides in B's order, seed 12345, 5,632 × 8,448, graph, weights and sampler unchanged. Change only the prompt. Leave the historical A and B strings in `h3.py` intact for replay. This compares two briefs as a whole. It will not identify the effect of any single word.

| Problem in B | Change for C | Reason to reject C |
| --- | --- | --- |
| “Photorealistic” and “3D modelling studio” suggest a style of illustration. | Describe a single unretouched photograph, camera height, floor contact and the paper sweep. | Cropped fingers, tilted camera, drifting proportions or foreground equipment. |
| The instructions assign the portrait, then prescribe bright eyes and arched brows again. | Give the portrait the whole face. Ask to retain its small left/right differences and iris colour. | Polished brows remain, or the mouth, lids or apparent age shift further from the portrait. |
| Even light and crisp focus leave skin response unspecified. | Describe broad daylight, a white bounce, a highlight along the nose and less reflective cheeks. Keep shadows shallow. | Waxy blur, a regular grain pattern, sharp halos, blocked shadows or invented age lines. |

[MiniMax’s edit guide](https://github.com/MiniMax-AI/MiniMax-H3-Image/blob/main/skills/h3-image-prompt-writing/references/edit-en.txt) explains how to assign each guide a role and describe the changes. [PixlStash’s comparison](https://pixlstash.dev/minimax-h3-image.html) reports a rendered look from the quality adjective and older-looking faces from stressing pores. In its [same-seed skin grid](https://pixlstash.dev/assets/minimax-h3-image/fig6_photo_look.jpg), the shape of the mouth and eyelids also varies across columns. The light examples change scenes and people, so they illustrate possibilities without isolating a camera effect. Camera settings in a prompt are suggestions, never calibrated intrinsics.

The same author found higher reference likeness with LCM in 16 paired sheet comparisons, with somewhat sharper fine marks from Euler. [Pixel AI Labs](https://pixelailabs.com/blog/minimax-h3-image-comfyui-realistic-photos) shows cases where changing from 4 to 16 MP improved face shape while skin still looked over-sharpened until the sampler changed. Our A and B already used six-step simple LCM with noise 1.10 to 0.90. Neither source establishes a best resolution for this 47.58 MP edit. Keep sampling fixed first. Skip artificial grain, blur and glamour lighting that could disguise defects or interfere with colour sampling.

If C still resembles A more than the portrait, a later comparison could remove the face from the first guide with a crop while keeping C's words fixed. That would also change framing. Assess the whole figure again. Repeating pigmentation at corresponding locations in independently posed views would be stronger evidence than a detailed single frame. Keep the signed sheet unchanged until the user chooses a revision.

## What to check on a new installation

The provisioner reported RUNNING for more than two minutes before direct SSH appeared. Wait for the mapped SSH endpoint. If the machine is still unpacking the container, watch the system log for changing layers. Do not send a second create request.

The first install encountered an externally managed Python. A virtual environment using system site packages fixed that. Pip then resolved PyTorch 2.16.0 with CUDA 13.2, torchvision 0.29.2 and transformers 5.27.1. The base image labels alone would suggest PyTorch 2.9.1. Pip warned that the unused system torchaudio 2.9.1 expects that earlier version. This is a still-image environment. Preserve the resolved list in `versions.txt`. ComfyScript 0.6.1 also warned about unrelated video bit-depth enums. Check the actual nodes used in the submitted graph before treating a warning as a render failure.
