# MiniMax H3 Image with ComfyScript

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

## What to check on a new installation

The provisioner reported RUNNING for more than two minutes before direct SSH appeared. Wait for the mapped SSH endpoint. If the machine is still unpacking the container, watch the system log for changing layers. Do not send a second create request.

The first install encountered an externally managed Python. A virtual environment using system site packages fixed that. Pip then resolved PyTorch 2.16.0 with CUDA 13.2, torchvision 0.29.2 and transformers 5.27.1. The base image labels alone would suggest PyTorch 2.9.1. Pip warned that the unused system torchaudio 2.9.1 expects that earlier version. This is a still-image environment. Preserve the resolved list in `versions.txt`. ComfyScript 0.6.1 also warned about unrelated video bit-depth enums. Check the actual nodes used in the submitted graph before treating a warning as a render failure.
