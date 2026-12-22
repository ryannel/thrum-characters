# Pose, likeness and image order

Use this for **MiniMax H3 Image** stills. Sources checked 22 December 2026.

## What the model understands

[MiniMax’s edit instructions](https://github.com/MiniMax-AI/MiniMax-H3-Image/blob/main/skills/h3-image-prompt-writing/references/edit-en.txt) explicitly allow a pose, composition or other transferable property to have a separate subject binding. Number pictures in the order actually sent. Keep the person and pose distinct. State the target, what stays and the one transfer. Only describe visible surfaces.

> The adult in the four views of `<Picture 1>` is `<Subject 1>`. The stance and viewpoint of the drawing in `<Picture 2>` are `<Subject 2>`. The target image is a single full-length photograph of `<Subject 1>` in the same outfit. Keep the likeness, expression and proportions. Use `<Subject 2>` for pose, camera and framing. Both feet are visible, with the fingertips apart. Even, diffuse light against a plain grey background.

Adjust the example for the actual picture. Keep one coverage sentence for a covered scan. Preserve open eyes explicitly in frontal hairless captures. Specify what a low or rear camera actually sees. A diagram already supplies the pose, so avoid a second detailed verbal pose or a description of a different face.

### Verify the interface

- [Hosted edits](https://platform.minimax.io/docs/api-reference/image-generation-h3-edits) take 1–16 pictures, with automatic enhancement. Save `data[].revised_prompt` if available. [Diffusers](https://huggingface.co/docs/diffusers/main/api/pipelines/minimax_h3_image) exposes text generation and image-conditioned generation. Neither interface documents a dedicated still pose weight.
- [Our ComfyUI revision](https://github.com/Comfy-Org/ComfyUI/blob/1d52500c4fc7e10521c0dca67363dacf8f90a913/comfy_extras/nodes_minimax_h3.py#L721-L775) sorts occupied slots numerically and uses the first frame in each. Supply each picture in its own slot. `image_1` is the edit base in our ComfyScript graph. Missing output dimensions follow that first image after scaling. Set both explicitly on the 32 px grid. A sheet and portrait have radically different aspect ratios.
- The vision encoder sees every reference at 1,024 px on the short side. With the VAE connected, **each** reference also supplies a latent at a short side clamped to 1,024–2,048 px. Both round to the grid. Disconnecting the VAE affects both pose and identity. The pinned node offers no per-picture pose strength or way to exclude the guide’s shape. A skeleton is a visual instruction. Verify the result.
- Orla’s 3,061 × 1,312 sheet reaches the two paths at 2,400 × 1,024 and 3,072 × 1,312. The front pupil separation of 49.9 px becomes about 39 and 50 px respectively before encoding. A 47.6 MP output still has no reference evidence for individual pores. The local [graph builder](../../../proof/83-body/h3.py) sends the authored prompt directly. Store any external expansion separately and inspect the submitted text.

## Which order to try

**Existing character with the base checkpoint.** Start with appearance first. Use a sparse drawing second if a shaded body may compete for likeness. Use neutral colours, directional facial landmarks, visible wrists and hands. Keep one pose across views. Verify the actual joints, fingers and paired left/right landmarks. A full silhouette is useful when the silhouette itself is approved.

**Missed angle.** If the character is stable but an elevation is ignored, a camera-first control is worth testing. [The elevated Orla pair](../../../proof/83-body/ORBIT.md#camera-first) improved the elevation estimate with this order and clearer framing. [A different camera-first trial](../../../proof/83-body/POSE.md#when-the-pose-becomes-the-body) copied the generic body with 98.28% silhouette overlap and lost both open eyes. Do not equate silhouette agreement with identity.

**Plan the comparison.** Record order, binding, guide representation, seed, sampler, model files, dimensions and cost. Change one factor for a causal comparison. If several factors change together, compare whole recipes and identify the confounds. Start with one covered front. Compare face and build to the signed source, limbs and framing to the pose and shading to the intended lighting. Reject failures before ordering predictions. Never pass the diagram to the sculpt solver as a measurement.

## Community evidence inspected, without running the graphs

1. [AI-KSK Dual Pose Director](https://civitai.red/models/3059760/minimax-h3-image-dual-pose-director-manual-vnccs-skeleton-posing-comfyui) uses the same three model filenames as our study. In the [pinned graph](https://huggingface.co/AI-KSK/ksk-video-333-pose-director/blob/cb77ec65d4597cd6d995107dd595e1efe138fd09/H3-Image-pose-director-manual.json) node 701 provides a normal image from Pose Studio. Branch 707 uses the pose alone to invent a character from words. Branch 708 takes the existing character from 808 first and the drawing second. It adds Qwen 3.5 expansion and uses six Euler steps, simple, CFG 1. The embedded pose capture is stripped. The author reports drift on extreme poses. Our 47.6 MP LCM pilot tests the idea separately.
2. [Kotajiro’s 1,728 × 2,304 trial](https://note.com/kotajiro0001/n/n41bed25e29b6) pairs the character with a grey pose second. [Kiko CharSheet](https://civitai.red/models/3064904/kiko-charsheet-v2-one-character-one-outfit-every-pose-you-pick-minimax-h3-image) separates appearance, costume and posed figure. Its [v2 graph](https://github.com/ComfyAssets/ComfyUI-KikoCharSheet/blob/9c1395c01dfe7c767e6df2ef1b4e464aaa4ac32f/example_workflows/kiko-charsheet-one-per-pose-v2.json) supplies the posed figure third with text. Keep a single signed likeness when face and outfit are approved together.
3. [Z4z3 v2](https://huggingface.co/Z4z3/Minimax-H3-Image-Pose-Transfer-Lora) is a separate **still** adapter. Its [pinned graph](https://huggingface.co/Z4z3/Minimax-H3-Image-Pose-Transfer-Lora/blob/fade0973a1a8532f2a46e35e1c04e534a9cff956/minimax-image_pose-transfer_workflow.json) expects **pose first, existing character second**. Model-only strength 1, six simple LCM steps, CFG 1, denoise 1. Float 1285 drives two 4 MP Lanczos scales. Switch 1327 sends the pose aspect to size node 1292. Follow the links into node 32 instead of reading stale canvas widgets. This uses a different NVFP4 AWQ encoder and p-h3-image INT8 VAE. Freeze its random seed, verify terms and compare adapter on/off on the same stack before drawing a conclusion. We have inspected the recipe only.

Check which model the example uses. [H3 Fun ControlNet](https://github.com/Comfy-Org/docs/blob/main/tutorials/video/minimax/minimax-h3-fun-controlnet.mdx) takes an explicit control video. [The swap preprocessor](https://huggingface.co/Alissonerdx/Minimax-H3-ComfyUI/blob/main/docs/character-swap-preprocessor-map.md) and [this earlier one-frame turnaround](https://civitai.red/models/2901167/minimax-h3-character-sheet-turnaround-pose-panels-comfyui) primarily describe video methods. They cannot establish still checkpoint behaviour.

## Trace the actual edit

Read the saved API graph. Follow links into `MiniMaxH3ImageConditioning`. Confirm picture counts and order, VAE connection, final prompt and actual dimensions. User interface labels can start at zero and show unused sockets. Follow every incoming link before trusting any widget value. Use the lossless output and receipt for replay. Shape or lighting leaked from a guide can look plausible in isolation.

For Orla run the [offline inspection](../../../proof/83-body/POSE.md#separating-pose-from-appearance) before asking for another capture. Record the observed result there. Never infer that a prompt or a high pixel count certifies camera, identity, pigment or geometric accuracy.


### Measured on Orla

[One direct comparison](../../../proof/83-body/POSE.md#signed-sheet-and-joint-drawing) supports using a sparse drawing for the next front. Ten fingertip probes still land while the body follows the stock outline less closely. Both eyes opened. The narrowest gap is only 2.95 px on the predictor grid. Reject this image for texture. Its cheek difference is 0.56 stops, the temple difference 1.64 and the lower patch reaches the navel. The change to a drawing coincided with reversing the image order and restoring open eyes. Do not assign success to any one change.

Inspect the input lighting before editing. Orla’s signed sheet already favours image left. Explicitly light both cheeks and the front of the neck. Compare side bias, under-chin shadow, clipped spots and native cheek texture separately. A clean face at 301 px between pupils can lose visible colouring present at 50 px in the source.


[Frontal fill](../../../proof/83-body/POSE.md#does-asking-for-frontal-fill-help) kept the same seed, two inputs and graph settings. The prose changed. The cheek bias stayed at 0.58 stops and the shading under the chin still exceeded a stop. The request to keep natural complexion did not retain the freckles and cheek colour. Check the original sheet at native scale and compare the broad colour and expression at matched eye spacing. A pixel count on the output alone cannot qualify an appearance.


[A third slot for the face](../../../proof/83-body/POSE.md#does-a-face-crop-help) gave the same 50 px of evidence about 200 px between pupils before encoding. The iris colour improved. Freckles and smile did not. The area of the face in conditioning matters, but additional output pixels and an enlarged input do not recover an unseen pattern. Use **Prompt & inputs** to inspect the exact order. For an A/B test click **Compare prompts** and **Copy prompt**. Keep the approved source unchanged. Read any new facial texture as proposed until it is approved and consistent across independent views.


### When a colour request changes the maps

Inspect the [same-camera controls](../../../proof/83-body/COVERS.md#inspect-cover-edges). Changing the opaque covers across two direct trials reduced the median turn across the top of the lower cover from 22.67° to 0.49° in the torso crop. A normal ring persisted above. A colour-only spot shifted estimated directions by 3.77° at its edge. Check each region independently. Preserve covered geometry as uncertain until another view supports it. Do not equate smooth lighting, precise prompt wording or a matched silhouette with a clean surface.
