# One photograph per angle

22 December 2026 · [Revised front and current clay](http://127.0.0.1:5204/sculpt/?walk=877f57db9e531b0e5f691d948f8b06db09e548ffe9793190e1e7d079dd5e4203&run=joint&region=head&x=0.001776&y=-0.394886&z=6.5&mode=clay) · [Existing measurements](COVERS.md#test-the-first-hollow)

**Keep Sapiens2 5B for the first hollow.** Four registered depth estimates of the same photograph remove much of the pixel pattern. One full-body normal estimate still undersamples eyelids. Test additional normals on native crops of the very same exposure. Keep the original observations and scores. The current face and covers remain unapproved.

[Full-frame slopes](http://127.0.0.1:5204/references/?person=orla&geometry=c2097ea21ec3049af311aeebb36176b8d65bf655f4afb778aaabbe4e06aa95ce&a=ad400a4bdce6e7949a4e1cc63294481840e5c203ce6a5663fd3815422e503ff9&b=d5bcadb33b6cee4a51e71fc0550589aa3246a866abae42666c7327fe67607da0&region=Face&l=slope&r=slope) · [Face](http://127.0.0.1:5204/references/?person=orla&geometry=c2097ea21ec3049af311aeebb36176b8d65bf655f4afb778aaabbe4e06aa95ce&a=d5bcadb33b6cee4a51e71fc0550589aa3246a866abae42666c7327fe67607da0&b=d22b71a431ec21bf49ef5930c3bc6d8b15c6de38267ca548fe139140482b7ef3&region=Face&l=normal&r=normal) · [Fingers](http://127.0.0.1:5204/references/?person=orla&geometry=c2097ea21ec3049af311aeebb36176b8d65bf655f4afb778aaabbe4e06aa95ce&a=d5bcadb33b6cee4a51e71fc0550589aa3246a866abae42666c7327fe67607da0&b=d22b71a431ec21bf49ef5930c3bc6d8b15c6de38267ca548fe139140482b7ef3&region=Hand&l=normal&r=normal) · [Cover edges](http://127.0.0.1:5204/references/?person=orla&geometry=c2097ea21ec3049af311aeebb36176b8d65bf655f4afb778aaabbe4e06aa95ce&a=676fba74c41cf8e3a61a1b7f5e2063e01eea42b217b8362d41e2b234afed7aa5&b=d22b71a431ec21bf49ef5930c3bc6d8b15c6de38267ca548fe139140482b7ef3&region=Torso&l=normal&r=normal) · [Precision control](http://127.0.0.1:5204/references/?person=orla&geometry=c2097ea21ec3049af311aeebb36176b8d65bf655f4afb778aaabbe4e06aa95ce&a=d22b71a431ec21bf49ef5930c3bc6d8b15c6de38267ca548fe139140482b7ef3&b=9c6181cbd00fd3d477e945aab0543b97776a77f4395994973afb6cf53ef74ee2&region=Face&l=slope&r=slope)

URGT returned 47.58 MP float fields. It exchanges information between windows of one image and averages overlapping predictions internally. Its fine-looking details move with the windows and some of the fine contouring comes from half precision. The [controlled comparisons below](#one-fixed-photo) rule out using this output as the primary signal. HyDen is an untested alternative for a strictly whole-frame approach.

## What the public releases do

Dimensions are width × height. These are source and code checks. A file at the original size alone says little about resolved detail.

| Candidate | What reaches the model and what comes back | Release constraints |
| --- | --- | --- |
| [URGT](https://github.com/Dreamaker-MrC/Any-Resolution-Any-Geometry) | Joint residuals on two coarse priors. [Scene 1](https://dreamaker-mrc.github.io/Any-Resolution-Any-Geometry/) has 7,680 × 4,320 input and map previews in the pinned archive. The [paper](https://arxiv.org/abs/2603.03026) benchmarks UnrealStereo4K. Orla has 43% more pixels than the 8K demonstration. | [Checkpoint metadata](https://huggingface.co/api/models/Kingslanding/Any-Resolution-Any-Geometry) says MIT. Confirm the [VGGT starting weights](https://github.com/facebookresearch/vggt#license) and [Metric3D weights](https://huggingface.co/JUGGHM/Metric3D) before product use. [Depth Anything V2 Small](https://github.com/DepthAnything/Depth-Anything-V2#license) is Apache 2.0. The demo defaults to noncommercial Large. |
| [HyDen points](https://huggingface.co/facebook/hyden-mogev2-metric-point) and [normals](https://huggingface.co/facebook/hyden-mogev2-surface-normal) | Separate weights. [Figure 4](https://openreview.net/pdf/0ff89017386e25a71f75a09605e88cd37aaf4f46.pdf#page=8) shows 4,004². The [demo](https://github.com/facebookresearch/metadepth/blob/main/example_code/hyden_load_and_inference.py) resizes both inputs to 518². Keep full RGB for the CNN. Compare 518² with 420 × 630 for the transformer alone because its [aspect ratio sets the view coordinates](https://github.com/facebookresearch/metadepth/blob/main/mogev2/moge_v2.py#L474-L549). | Both require access approval. [FAIR](https://github.com/facebookresearch/metadepth/blob/main/LICENSE) restricts models and outputs to noncommercial research. |
| [Sapiens2 normals](https://huggingface.co/facebook/sapiens2-normal-5b) and [pointmap](https://huggingface.co/facebook/sapiens2-pointmap-5b) | Human-specific 768 × 1,024 heads. The [4K release](https://github.com/facebookresearch/sapiens2#-model-card) is a pretrained backbone. On [the earlier front](FRONT.md#what-does-one-whole-frame-prediction-preserve), increasing to 4,096 rows worsened raw slope disagreement. Offsetting the input two columns and averaging estimates at the same ray helped. | [Custom licence](https://github.com/facebookresearch/sapiens2/blob/main/LICENSE.md) prohibits biometric processing. |
| [DA3 Large 1.1 and Mono Large](https://github.com/ByteDance-Seed/Depth-Anything-3#%EF%B8%8F-model-cards) | Large estimates relative depth and camera pose. Mono gives relative depth. Neither supplies a surface normal head. [Default](https://github.com/ByteDance-Seed/Depth-Anything-3/blob/main/src/depth_anything_3/api.py#L133-L134) 336 × 504 here. The earlier 2,016-row test used **Mono**. | Large and Large 1.1 are CC BY-NC 4.0. Mono and Metric Large are Apache 2.0. |
| [Lotus-2](https://huggingface.co/jingheya/Lotus-2/tree/main) | Separate depth and normal adapters. [Inference](https://github.com/EnVision-Research/Lotus-2/blob/main/infer.py#L202-L234) sets a 1,024 px limit. [Rounding](https://github.com/EnVision-Research/Lotus-2/blob/main/utils/image_utils.py#L51-L94) gives 672 × 1,008. The [pipeline](https://github.com/EnVision-Research/Lotus-2/blob/main/pipeline.py#L182-L197) enlarges predictions again. | Apache adapters depend on [FLUX.1-dev](https://huggingface.co/black-forest-labs/FLUX.1-dev/blob/main/LICENSE.md). Its model licence limits production use and addresses outputs separately. |
| [MoGe-3](https://github.com/microsoft/MoGe) | One model predicts points, depth and normals. [Sparse refinement](https://github.com/microsoft/MoGe/blob/main/moge/model/v3.py#L112-L190) updates depth before resizing. Useful for overlapping limbs. The token budget limits spatial detail. | [Weights](https://huggingface.co/microsoft/moge-3-vitg) are CC BY-NC-SA 4.0. |

[InfiniDepth](https://github.com/zju3dv/InfiniDepth/blob/main/inference_depth.py#L40-L54) can query depth at arbitrary coordinates from a default 1,024 × 768 input. [Depth Pro 2](https://huggingface.co/apple/DepthPro2-H) reports native 4K video timings under research terms. Neither provides an independent predicted normal in that output. Differentiating depth and grading it against itself cannot settle compatibility.

## What changes on Orla

Use only [Revised](feather-evidence.json), `.cache/body83/realism/feather48/image.png`, SHA-256 `cab98380570fc4e2b96a481164346e77a50deb68ae6db98db2aec7c31c751e45`. Verified RGB, 5,632 × 8,448, no EXIF rotation. This remains an unapproved control. The earlier 28 px example in [FRONT](FRONT.md#is-the-source-good-enough) belongs to a different photograph.

At x = 2,675 the green minima in rows [835, 858) and [864, 879) are at 847 and 870. At x = 2,976 they are at 845 and 869. These zero-based colour landmarks are 23 and 24 pixels apart. The first interval occupies about 1.4 samples at DA3 defaults, 2.7 in Lotus, 2.8 in Sapiens2, 11.3 in baseline URGT and 23 on the dense grid. These counts describe the input. Check whether **two distinct turns** survive in normals, depth slopes and reloaded clay.

The [pinned setup](h3_urgt_setup.py) uses the zero-shot `ckpt_promask_best.pth`. Check the [load log](https://github.com/Dreamaker-MrC/Any-Resolution-Any-Geometry/blob/7f1dd80eed4a6d856d89cdce735feb66890aa5de/src/models/URGT.py#L56-L64) for missing keys in both heads and the aggregator. Depth Anything V2 Small sees 518 × 784. Metric3D Small sees 410 × 616 plus 327 columns of padding on each side. The [worker](h3_urgt_worker.py) converts priors to FP16 before refinement. Inspect quantisation even in the final FP32 arrays.

| Grid | Source window → network | Actual columns × rows | Pixels covered more than once | Global tokens | FP32 features, all 24 / required 4 |
| --- | --- | ---: | ---: | ---: | ---: |
| Baseline | 704 × 1,056 → 518² | 11 × 11 | 60.94% | 166,254 | 30.44 / 5.07 GiB |
| Dense portrait | 518² → 518² | 12 × 18 | 19.66% | 296,784 | 54.34 / 9.06 GiB |

These are calculated feature sizes, excluding weights, attention and work buffers. [Global positions](https://github.com/Dreamaker-MrC/Any-Resolution-Any-Geometry/blob/7f1dd80eed4a6d856d89cdce735feb66890aa5de/src/external/vggt/models/aggregator_joint.py#L186-L243) assume a square grid upstream. Each window contributes 37² image tokens and five special tokens. Both [decoders](https://github.com/Dreamaker-MrC/Any-Resolution-Any-Geometry/blob/7f1dd80eed4a6d856d89cdce735feb66890aa5de/src/external/vggt/heads/dpt_head.py#L52) read blocks 4, 11, 17 and 23. Preserve these and use fused attention. The custom portrait grid supplies real row and column counts. Repeated pixels still receive different positions.

The [upstream overlap](https://github.com/Dreamaker-MrC/Any-Resolution-Any-Geometry/blob/7f1dd80eed4a6d856d89cdce735feb66890aa5de/src/models/URGT.py#L145-L241) is about 30% per axis. The code replaces Gaussian weights with ones. A baseline window ends just before column 2,676, beside the left pupil. Another starts at 2,958 by the right eye. Dense overlaps are 51–54 px. Compare the same folds after moving interior starts 16 px. Record discontinuities at boundaries and in neighbouring strips. Changing grids also changes context and overlap. To isolate source detail, degrade RGB sampling alone at fixed grid and priors.

**Axes and scale.** Keep the additive XYZ prediction before the [demo's swap](https://github.com/Dreamaker-MrC/Any-Resolution-Any-Geometry/blob/7f1dd80eed4a6d856d89cdce735feb66890aa5de/tools/infer.py#L355-L410). The coarse preview reverses channels for OpenCV. The refined NPY also gets reversed. Start by testing `(X, −Y, −Z)` on unswapped output for Thrum's right, up, toward-eye frame. Confirm signs on the nose and both hands against withheld [Revised observations](h3_capture_samples.py). Check front-facing Z and a known convex bend. Calibrate signed relative depth once on separate blocks. Preserve held errors and all missing rays.

Prefer finer detail only if it survives the shifted grid, leaves finger gaps open and avoids ridges at freckles, cover edges and seams. Compare all four triangle orientations and the [original 1 mm and 5° checks](COVERS.md#test-the-first-hollow) after export. Agreement between heads on one photo measures consistency. Hidden anatomy and absolute physical accuracy remain unresolved.


## One fixed photo

Use **Method** in the [shared geometry viewer](http://127.0.0.1:5204/references/?person=orla&geometry=c2097ea21ec3049af311aeebb36176b8d65bf655f4afb778aaabbe4e06aa95ce&a=d5bcadb33b6cee4a51e71fc0550589aa3246a866abae42666c7327fe67607da0&b=d22b71a431ec21bf49ef5930c3bc6d8b15c6de38267ca548fe139140482b7ef3&region=Face&l=normal&r=normal) to check the network and image dimensions. Select maps independently. **Depth slopes** shows the normal implied by the stored depth. The source normal prediction can disagree. **Mark a spot** and **Copy link** preserve both choices, location and zoom. The viewer shows contrast-stretched depth previews. Measurements use the floating-point arrays or the two original 8-bit Nano panels.

The camera and colour image stay fixed across seven predictions plus one numerical control. The open weights use the original PNG. The [combined Nano request](NANO-PAIR.md) used the same frame at its full resolution with JPEG encoding. This is a practical comparison. The encodings, training objectives and scales differ. The URGT controller used the small depth prior, an explicit portrait grid in the dense runs and the same small normal prior in all runs.

### Same visible samples

Project to the same 682 × 1,023 sensor by area, using unit vectors for the angle. Signed depth axes follow the [calibration above](#what-changes-on-orla). The Nano calibration remains 448 levels per metre as in its earlier check. All frequencies are in the camera of this one 1.71 m design. Remove the cover areas and silhouette margin, then require a valid neighbourhood for every method. Of 124,453 candidate pixels, 117,600 remain. The viewer also reports each method on its own complete support. The counts below show what is lost to each method before taking the intersection.

| Method | Missing | Median angle at ±1 px | Adjacent triangle | Wider chord, about 16 mm |
| --- | ---: | ---: | ---: | ---: |
| Sapiens2 original | 4,844 | 24.60° | 35.69° | 3.23° |
| Sapiens2 four offsets | 5,368 | **2.74°** | **2.84°** | **2.80°** |
| Resized starting maps | 0 | 7.72° | 7.68° | 7.47° |
| URGT default grid | 0 | 10.86° | 10.89° | 11.07° |
| URGT dense | 0 | 9.76° | 9.83° | 9.40° |
| URGT shifted | 0 | 9.85° | 10.01° | 9.55° |
| URGT dense, restored prior | 0 | 9.75° | 9.78° | 9.40° |
| Nano pair | 3,465 | 15.88° | 18.10° | 12.73° |

A zero in Missing means the method predicts the entire image, background included. This confers no evidence about the outline. The four offsets move only the padding and undo it before averaging each ray. They do not measure extra views. A coarser pair can agree while missing real detail. Sapiens2's original depth looks more credible over the long chord because short steps see grid noise. Keep the short and long scores.

### Which details move?

[Shift the windows](http://127.0.0.1:5204/references/?person=orla&geometry=c2097ea21ec3049af311aeebb36176b8d65bf655f4afb778aaabbe4e06aa95ce&a=d22b71a431ec21bf49ef5930c3bc6d8b15c6de38267ca548fe139140482b7ef3&b=0db9aa516bc89814f56a42de992f2fb3cdc1e8726ff3de2092ae7bf471a0488b&region=Face&l=slope&r=slope). On 67,005 matched steps across dense-window boundaries, depth jumps 0.858 mm and direction changes 1.544° at the median. Eight pixels to either side the paired medians are 0.022 mm and 0.170°. Moving the interior windows by 16 px changes the median at the *same* boundaries to 0.020 mm and 0.171°. At the 67,414 shifted boundaries the shift run jumps 0.841 mm against the original's 0.019 mm. The mark follows the computation. On a regular four-pixel subsample of clear areas the predictions also differ away from these exact joins. Median absolute depth change is 0.652 mm, p95 2.285 mm. Normal differences are 0.81° and 2.95°. These are relative, calibrated estimates.

[Inspect precision](http://127.0.0.1:5204/references/?person=orla&geometry=c2097ea21ec3049af311aeebb36176b8d65bf655f4afb778aaabbe4e06aa95ce&a=d22b71a431ec21bf49ef5930c3bc6d8b15c6de38267ca548fe139140482b7ef3&b=9c6181cbd00fd3d477e945aab0543b97776a77f4395994973afb6cf53ef74ee2&region=Face&l=slope&r=slope). The [upstream invocation](https://github.com/Dreamaker-MrC/Any-Resolution-Any-Geometry/blob/7f1dd80eed4a6d856d89cdce735feb66890aa5de/tools/infer.py#L373-L394) halves the full-size prior before [adding a residual](https://github.com/Dreamaker-MrC/Any-Resolution-Any-Geometry/blob/7f1dd80eed4a6d856d89cdce735feb66890aa5de/src/models/URGT.py#L69-L103). At 518² input and 518² output, add the difference between the saved FP32 prior and its FP16 copy to each returned depth. Hold scale, residual and normals fixed. The correction at a single pixel has a median magnitude of 0.069 mm. On 486,768 samples the median adjacent triangle error falls from 23.86° to 9.36°. Subtracting the same difference raises it to 40.09°. The independently shifted grid gives 24.16°, 9.61° and 40.40°. No spatial smoothing. This is an additive control. It cannot change the prior the network already saw or correct the window joins. A full FP32 network was never tested.

### Eyelids and fingers

Reserve a second, 25% wider crop of the same photo at each of the head, hands and feet. Compare raw predictions and then permit one global rotation from that wider Sapiens2 estimate into the whole-frame Sapiens2 camera. Fit the rotation on alternating 96 px blocks only. Keep the same masks and other blocks for all methods. This checks repeatability within one model and favours its own camera. It is not independent anatomy or a second exposure.

Across the held head blocks, the original Sapiens2 normal has a 9.10° raw median and 2.19° after rotating the wide control about 9.7°. The native URGT prediction has 20.83° and 16.31°, Nano 10.20° and 10.00°. The cosine of normal changes over 12 crop pixels is 0.86 for the four-offset pairing, 0.33 for dense URGT and 0.83 for Nano. Higher means the directions change together. At the four fixed eye landmarks the full-body Sapiens2 estimate changes much less than the crop. Neither a sharp printed lid nor closely agreeing noise counts as observed pore relief. Check both palms and individual fingertips before accepting a new workflow.

### Cost and replay

One Canadian H100 80 GB rental with 180 GB temporary disk. A startup failed on an unused ConvNeXt import before any prediction. Loading only the required ViT avoided that dependency. Three successful predictions used one covered image. Peak GPU allocations were 16.73 GiB for standard and 26.24 GiB for each dense grid. Their worker times were 32.695, 81.123 and 45.143 s. The first includes the two priors. The second and third reuse them. These wall times do not isolate inference speed. Setup, waiting, CPU work, transfers and shutdown are included in the 17.29-minute rental. The provider confirmed deletion. Estimated $1.273 at $4.415/h including disk, cumulative $8.166 of the $10 Orla allowance. The Nano call is separate.

Retain the private `.cache/body83/geometry/{standard,dense,repeat,priors}` folders and original source, fields, matching samples and Nano receipt. Replay checks all output hashes, code and environment pins. The controller now constrains future installations to the observed PyTorch, TorchVision and Triton releases. The original template also exposed a mismatched, unused TorchAudio. No audio code ran. A future install with the added constraints has not been tested on another GPU.

```sh
THRUM_OFFLINE=1 .venv/bin/python proof/83-body/h3_nano_pair_maps.py --check
THRUM_OFFLINE=1 .venv/bin/python proof/83-body/h3_urgt.py check dense
THRUM_OFFLINE=1 .venv/bin/python proof/83-body/h3_urgt_review.py --check
THRUM_OFFLINE=1 .venv/bin/python proof/83-body/h3_urgt_audit.py --check
THRUM_OFFLINE=1 .venv/bin/python proof/83-body/pod_spend.py --closed
```

[Review identifiers and exact links](urgt-evidence.json) · [Measurements, including motion of the grid, masks and eye positions](urgt-audit.json). No inference, GPU reservation or provider credentials are required to rebuild the viewer from these private inputs.
