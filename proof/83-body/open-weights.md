# A first RunPod comparison for Orla

Research and initial budget, 21 December 2026. The user chose the [H3 Image colour comparison](H3-IMAGE.md) in place of the proposed geometry-only rental. See the [archived failure](HANDOFF.md) and [roadmap](../../docs/roadmap.md#current-production-path). The larger geometry models below remain untested here.

## What 48 MP buys

[MiniMax-H3-Image](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image) is the still image and editing model. It has a 33.1B diffusion transformer, six sampling steps and a published operating point around 16 MP. [ComfyUI](https://docs.comfy.org/tutorials/image/minimax/minimax-h3-image) supports explicit dimensions, image editing and multiple guides. Use the image model and image VAE, separate from the H3 video workflow.

The [48–56 MP report](https://www.reddit.com/r/StableDiffusion/comments/1xw9oja/the_minimax_h3_image_is_a_beast_at_ultrahigh/) reports roughly 162 seconds on an RTX 5080. Its examples are **48 MP**. The author points to a [20 MP workflow](https://www.reddit.com/r/StableDiffusion/comments/1xt9ocv/minimax_h3_image_20mp_workflow/). The [linked graph](https://huggingface.co/buckets/n8te0/diffusion/tree/Minimax-H3-Image-20MP/Minimax-H3-Image-20MP.json) has a pruned INT8 transformer, INT8 Qwen3-VL, FP16 VAE, simple six-step schedule and LCM with noise 1.1 → 0.9. Its saved setting is 20 MP, the edit image is bypassed and it writes AVIF. It does not record every parameter behind the 48 MP examples. [Reports from editors](https://www.reddit.com/r/StableDiffusion/comments/1yosh2c/minimax_h3image_lacking_detail_when_zoomed_in_any/) also describe noise and diminishing returns. No controlled multiview optimum was established.

In [the ComfyUI conditioning node](https://github.com/Comfy-Org/ComfyUI/blob/master/comfy_extras/nodes_minimax_h3.py#L659-L709), the vision copy uses a 1,024 px short edge and the [VAE reference limits](https://github.com/Comfy-Org/ComfyUI/blob/master/comfy_extras/nodes_minimax_h3.py#L29-L39) are 1,024–2,048 px. Always wire the VAE for reference latents. A 3,061 × 1,312 sheet is within that VAE range before grid rounding. Changing the output canvas leaves the information in the input unchanged. Supply the sheet and a separate lossless native face crop taken from it, with fixed order, hashes and source rectangles. No generated face replaces the signed reference.

Projected samples at the same framing as the returned front. MP is decimal. Millimetres per pixel assume 1,710 mm height and orthographic projection. These are sampling intervals, not guaranteed resolved detail.

| Canvas | MP | Pupil spacing in pixels | Approx. mm/px |
| --- | ---: | ---: | ---: |
| 3,328 × 4,992 | 16.61 | 192 observed on Nano | 0.380 |
| 5,632 × 8,448 | 47.58 | 325 projected | 0.225 |
| 5,888 × 8,832 | 52.00 | 339 projected | 0.215 |
| 6,080 × 9,120 | 55.45 | 351 projected | 0.208 |

The 55.45 MP canvas adds about 8% linear sampling over 47.58 MP. Compare 16.61 and 47.58 first. Freeze the same approved guide bytes, crop, prompt, seed, sampler, steps, precision and model revisions. Record explicit dimensions and disable automatic prompt expansion. A changed canvas changes the noise tensor even at fixed seed. Save lossless pixels. Compare both native crops and the large result reduced to the smaller grid. A resize of the smaller result controls for display magnification.

Only try the larger size if there is repeatable extra information at the eyes, fingers or skin. Check against corresponding signed views, reject pose or coverage drift first, then compare across angles at matched scale. An attractive single frame cannot establish correspondences. Detail absent from all original observations, especially pores, is invented. A clean extra view can establish consistency of an invention. Keep that distinction in the viewer.

## Geometry models

| Candidate | Question it answers | Limitation |
| --- | --- | --- |
| [Sapiens2 normal 5B](https://huggingface.co/facebook/sapiens2-normal-5b) and [pointmap 5B](https://huggingface.co/facebook/sapiens2-pointmap-5b) | Do two human-specific predictions agree on the shape and the suspected rim? Keep raw camera-space XYZ and normals. | Shared model family, about 21.3 GB per full checkpoint. Load sequentially. The [Sapiens2 terms](https://github.com/facebookresearch/sapiens2/blob/main/LICENSE.md) restrict biometric processing, among other uses. Confine to permitted fictional surface work. |
| [DA3 Mono Large](https://huggingface.co/depth-anything/DA3MONO-LARGE) or [Metric Large](https://huggingface.co/depth-anything/DA3METRIC-LARGE) | Does an independent depth predictor see the same edge? | Apache 2.0 model cards. Prefer relative depth on synthetic long-lens views. Metric calibration needs credible camera intrinsics. |
| [DA3 Base](https://huggingface.co/depth-anything/DA3-BASE) | Do neighbouring views support a common pose and shape? | Apache 2.0. Estimate cameras jointly then compare reprojections with a withheld view. Inconsistent renders can still lead to a confident wrong fit. |
| [Microsoft DAViD](https://github.com/microsoft/DAViD/blob/main/model_cards/surface_normal_model.md) | Would a different human-specific normal model resolve a disagreement? | MIT model card, synthetic training. Compare with the corresponding pointmap in matching coordinates. |

[DA3 Giant](https://huggingface.co/depth-anything/DA3-GIANT) and [MoGe-2 normal](https://huggingface.co/Ruicheng/moge-2-vitl-normal) have non-commercial weights. Avoid assuming a code licence covers a checkpoint. [Qwen Image Edit 2511](https://huggingface.co/Qwen/Qwen-Image-Edit-2511) plus the [Multiple Angles adapter](https://huggingface.co/fal/Qwen-Image-Edit-2511-Multiple-Angles-LoRA) is a fallback for camera control. [FLUX.2 klein 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) is a smaller multi-reference alternative. Neither has demonstrated the proposed high-resolution identity transfer here.

Start geometry checks on the saved covered front, profile and rear where we know the profile is wrong. Register native masks with the field grids. Evaluate both the whole body and overlapping torso crops. Record the source-to-prediction transform, raw floating-point data, axis signs, foreground mask, seed, effective dimensions and model revision. Convert to the viewer convention only for display. Compare normal-angle changes and relative depth gradients across the blue boundary against nearby interior strips. A stronger edge with the same shape as the blue boundary deserves review. Do not erase the band and promote the smoothed region to evidence.

## Territorial use and release

Under the [10 November community licence](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/blob/main/LICENSE), South Africa and Canada are within the applicable territory. The excluded territories are the US, UK, EU and Republic of Korea. Check where the operator, GPU, reference storage and reviewers actually are. A country of origin alone does not establish place of use. Keep the private viewer and caches within permitted locations. No source artwork goes into Git.

Sections I.11–12, V.3–4 and VI.4 distinguish model derivatives, outputs, rights and permitted use. Deterministic fitting of editable geometry is different from training another AI model. The licence does not settle whether a separately made game mesh, a texture directly projected from the pixels, or a fresh render of that mesh is a restricted result. Deleting source files gives no express exception and would compromise offline replay. Direct texture transfer carries clearer dependence on the original output. Also review §IV for the annualised revenue and hosted-service conditions, UI attribution and Exhibit A for public disclosure.

[MiniMax staff](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/discussions/3) direct worldwide publishers to the [waiver form](https://platform.minimax.io/console/license) and describe a free waiver below $1M annual revenue. Check the actual written grant before relying on it.

### Draft enquiry for MiniMax · unsent

> We plan to run MiniMax-H3-Image privately in a permitted territory to create fictional character references. We fit an editable mesh with conventional geometry software. We do not train another AI model or redistribute your weights. Can we distribute the mesh and new game renders worldwide, including the four excluded territories? Does the answer change if we project source pixels into texture maps? Can we retain the references privately for offline replay? What attribution or disclosure is required for each use?

## RunPod

The [media-lab project](https://github.com/ryannel/media-lab) was inspected through selected files without a clone. Keep its useful separation of provider operations and rendering, durable receipts, readiness checks and cleanup. An ambiguous create response calls for looking up the exact job before trying again. An error on lookup does not prove a pod was deleted.

[RunPod MCP](https://docs.runpod.io/get-started/mcp-servers) supports hosted API access at `https://mcp.runpod.io/`. [Agent tooling](https://github.com/runpod/runpod-plugins-official) and [runpodctl](https://github.com/runpod/runpodctl/releases/tag/v3.2.0) help with discovery. Prefer [REST v2](https://docs.runpod.io/api-reference-v2/pods/create-a-pod) for a scripted rental. Keep `RUNPOD_API_KEY` in the ignored root `.env` on the controller. Use restricted [read](https://docs.runpod.io/api-reference-v2/pods/get-a-pod) and [write](https://docs.runpod.io/api-reference-v2/pods/terminate-a-pod) permissions. Never copy the environment file, provider credentials or the full repository to the pod.

1. Agree on the data, budget and country before renting. Requote the GPU and disk. Set a unique job name, one Secure GPU, a specific `dataCenterIds` preference, temporary disk and an absolute UTC [stopAt](https://docs.runpod.io/pods/pod-lifecycle) when creating the pod. No queued request or automatic lease extension.
2. Check the actual `dataCenterId`, stop time, price and device from the API before transferring art or fetching restricted weights. On mismatch terminate that pod. Use authenticated SSH, no public inference endpoint. Pin source revisions and weight digests. Verify CUDA, nodes and model load before starting the bounded workload.
3. Save requested and actual settings, seconds, peak memory, costs and hashes. Copy results back before stopping. Verify the files and terminate the exact pod. Confirm deletion, including any associated chargeable storage. A stop erases the temporary disk but can leave [billed volumes](https://docs.runpod.io/pods/pricing).

At the 21 December quote, an A100 PCIe 80 GB in CA-MTL-3 was listed at $2.09/h, low stock. With 160 GB temporary disk at $0.10/GB/month, a one-hour allowance is about $2.12 before tax. Rates and placement can change. One proposed job is three existing views through two Sapiens2 checkpoints plus an independent depth check, zero new RGB requests, zero automatic retries. If H3 use and the separate art transfer are approved, budget a separate bounded pair of 16.61 and 47.58 MP renders. The 48 MP memory requirement and cold download times are unmeasured. Stop on failure or a missing output and preserve the receipt. No automatic fallback rental.
