# Orla · controlled H3 Image edits

[Current task](../../docs/roadmap.md#current-production-path) · [First comparison](H3-IMAGE.md) · [Agent skill](../../.agents/skills/minimax-h3-image/SKILL.md)

This is the requested Ciara-inspired experiment. The signed clothed Orla sheet remains intact. Every image here is a candidate. The model creates hidden shape, lighting, marks and details that were never observable in the portrait. The goal is to find which of those choices can be kept consistent.

## What to take from the guides

Start with [MiniMax’s official still-image instructions](https://github.com/MiniMax-AI/MiniMax-H3-Image/tree/main/skills/h3-image-prompt-writing) and the [model card](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image). Around 16 MP and six distilled intervals are the baseline. A named input may supply just one property. State who supplies the pose, proportions, face, background and viewpoint. One requested subject can use several sources. A reference image can still influence things beyond its assigned role.

| Source inspected on 21 December 2026 | Practical hypothesis | Limit |
| --- | --- | --- |
| [Civitai introduction](https://civitai.red/articles/38808/minimax-h3-image-4k-images-and-16-reference-edits) and [edit walkthrough](https://www.reddit.com/r/StableDiffusion/comments/1xx8as5/minimax_image_edit_my_early_thoughts/) | Name each input and identify the visible surfaces it should contribute. | A pose drawing can leak into the final image. |
| [Civitai realism workflow](https://civitai.red/models/3054818/minimax-h3-image-realism-edit-text-to-image-workflows-16-mp-comfyui) and its [current sampler source](https://github.com/igorls/comfyui-h3-sampler/tree/b50253713a8ae0936f88083c59cb3cdaadf752b4) | A dedicated face crop may improve likeness. Try keeping early structure deterministic and refreshing high frequencies later. | The published v1.1 recipe and the newer spectral modes differ. A smoother or sharper face need not be the same person. |
| [PixlStash skin tests](https://pixlstash.dev/minimax-h3-image.html) and a [Civitai realism example](https://civitai.red/articles/40383/minimax-image-realism-sample) | Describe light, materials and skin response explicitly. | Practitioners disagree on “photorealistic”. A good example containing the word cannot isolate its effect. |
| [Character Sheet Builder](https://civitai.red/models/3046576/h3-image-character-sheet-builder) | Compare a single sheet against independent frames with a fixed anchor. | Shared attention can reduce drift but does not guarantee identity, opposing profiles or exact angles. |
| [Pose Studio](https://civitai.red/models/3045966/h3-image-w-pose-studio-other-advanced-features-foxfuressence) and [the supplied 3D blocking study](https://crisalida.pictures/magazine/article.html?a=refs-3d) | Use a softly shaded monochrome stand-in with visible nose, arms, thumbs and feet as a separate composition input. Specify image left and right. | The film uses H3 video for the actors. Its motion, adapters, sampler and clip settings are outside this still experiment. The pose guide can impose its physique. |
| [Camera Prompt Adapter](https://github.com/ukr8b3g-cmyk/ComfyUI-H3-Camera-Prompt-Adapter) | Give a direction and occlusion cues alongside angles. | Its example uses a different H3 pipeline. A camera control converted to prose does not constrain a projection. |
| [Reference Fidelity](https://huggingface.co/banyenbkk/H3_Image_Reference_Fidelity) and [Realism Slider](https://civitai.red/models/3084711/h3-image-realism-slider) | If geometry or features drift, test one adapter with everything else fixed. The Fidelity author suggests epoch 10 at 1.0, without a trigger. | Neither card proves success at 48 MP on this subject. Afterlight adds stylised light and blur. A flattering grade is a poor control for skin capture. |
| [Quantisation and late detail](https://civitai.red/articles/40160/minimax-h3-image-in-comfyui-nvfp4-vs-w4a8-loraloaderbypassmodelonly-and-4mp-super-detail-guide) | A precision change can move the composition. | The author's exact-adaLN and 4 MP detail study does not justify changing our INT8 graph mid-comparison. |

## Rental and provenance

The [controller](h3_session.py) creates one Secure Canadian A40, 48 GB, in CA-MTL-1. The quote was US$0.59/h plus $0.025/h estimated for 180 GB of ephemeral disk. The previous A100 pair used about $0.44 of the $3 allocation. An A100 at $2.09/h could not retain a two-hour stop within the balance. No 5090 appeared in Canadian availability.

The provider owns the [stop timer](https://docs.runpod.io/pods/pod-lifecycle). The controller sends an absolute UTC expiry at creation and checks the returned region, price, hardware, unlocked state and deadline before transferring art. After ten minutes, a new submission, setup or geometry job refreshes the deadline to two hours from the current time. Use `renew` during extended active work, including long inference. Every update is read back and logged. Polling, fetching and an idle or crashed controller cannot keep the pod alive. Renewals are clipped to 225 minutes from the initial request, about $2.31 plus any provider lag. The timer only stops. Delete explicitly and confirm absence. No persistent disk, resume or automatic replacement.

Keep the private directory `.cache/body83/turn/` and the earlier `.cache/body83/h3/` on the controller. Never upload the controller key. The only initial art is the same signed front panel and supplied portrait. Only the pinned sampler's three reviewed files are enabled beyond built-in ComfyUI nodes. [Locks](h3-turn-models.json) include optional assets and are not a record of what actually ran. Inspect the captured graph and receipt. Preserve the locally saved originals. No model or image is pushed.

### Commands for an authorised rental

From the repository root, prefix each action with `.venv/bin/python proof/83-body/h3_session.py`. The current session directory is single-use. After an ambiguous create response, check `recover` by unique name. Never issue another create to check whether the first succeeded.

| Action | Meaning |
| --- | --- |
| `quote`, then `create` | Read live stock and price. Only create rents. |
| `setup`, `logs setup comfy` | Wait for direct SSH, install pinned still stack, wait for READY. |
| `weights`, `logs weights` | Retrieve verified surface models. Check for FIELDS READY. |
| `upload` | Verify exact source hashes before sending over SSH. |
| `submit photo48 photo16 texture16` | Three front trials, no retry. Inspect `logs submit_photo48 comfy`. |
| `preview photo16`, `fetch photo16` | Review a small copy, then verify the original PNG and submitted graph. |
| `geometry photo16`, `logs geometry_photo16`, `maps photo16` | Run on the GPU with the renderer idle, then retrieve raw maps. |
| `status`, `renew`, `terminate` | Inspect, explicitly renew for ongoing work or end the session. |

A shared GPU lock prevents simultaneous sampling and geometry. On errors read the worker log, retrieve completed images, correct the cause and budget before submitting a fresh named candidate. A submitted name cannot be redrawn. Always fetch before termination.
