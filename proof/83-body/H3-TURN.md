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

**Both Canadian rentals were deleted and checked on 21 December 2026.** The A100 in CA-MTL-3 ran for 12.6 minutes at about $2.1122/h including disk ($0.443). The A40 in CA-MTL-1 ran for 232.5 minutes at $0.615/h ($2.383). The API confirmed the A40 was gone at 20:54:40 UTC, before its 20:57:10 UTC stop. Elapsed time including storage gives **$2.826 of $3**, subject to provider billing. Run `THRUM_OFFLINE=1 .venv/bin/python proof/83-body/pod_spend.py --closed` for local receipt validation. Keep the one-use ledger intact.

The [timing ledger](h3-evidence.json) separates worker time from rental time. Ten separate PNGs took 2,585.53 s and their prediction passes took 220.47 s, about $0.479 at the A40 rate. Adding one extra high request and three rear alternatives gives 14 images, 13 prediction sets and $0.671 of worker time. These figures exclude model setup, idle time, transfers, fitting and the earlier controls. Billing was by time. No automatic retries. The optional prediction pass for Single could not start with the requested three minutes of margin. Its original and graph were retrieved and verified before deletion.

The [controller](h3_session.py) creates one Secure Canadian A40, 48 GB, in CA-MTL-1. The quote was US$0.59/h plus $0.025/h estimated for 180 GB of ephemeral disk. The previous A100 pair used about $0.44 of the $3 allocation. An A100 at $2.09/h could not retain a two-hour stop within the balance. No 5090 appeared in Canadian availability.

The provider owns the [stop timer](https://docs.runpod.io/pods/pod-lifecycle). The controller sends an absolute UTC expiry at creation and checks the returned region, price, hardware, unlocked state and deadline before transferring art. After ten minutes, a new submission, setup or geometry job refreshes the deadline to two hours from the current time. Use `renew` during extended active work, including long inference. Every update is read back and logged. Polling, fetching and an idle or crashed controller cannot keep the pod alive. The matched rear comparison extended the original 225-minute limit to 235 minutes from the initial request. Renewals are clipped to the earlier of that time or the $3 allocation after previous spend, disk and a $0.14 reserve. Before starting a batch leave at least eight minutes on the lease. A single measured 47.6 MP camera job requires 400 seconds, a single prediction set 180 seconds and a CPU fit with retrieval four minutes. These are minimum launch margins. Forecast actual time for each batch separately. The timer only stops. Delete explicitly and confirm absence. No persistent disk, resume or automatic replacement.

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

## Front comparisons

These six fronts all use seed 12345, the [pinned base checkpoint](h3-models.json) and six distilled intervals. The “texture” branch uses two additional evaluations of the same model. The adapter file was fetched. No adapter was loaded. The [replay check](h3_publish.py) rejects graphs with a LoRA node. The same 48 MP prompt can look different from a 16 MP shot because changing the canvas changes the noise grid.

| Comparison | Seconds on A40 | Face, right minus left in stops | Normal turn at upper edge / nearby | Lower edge / nearby |
| --- | ---: | ---: | ---: | ---: |
| LCM with revised photo brief, 16.61 MP | 102 | −0.77 | 18.1° / 3.5° | 14.7° / 3.0° |
| [Same LCM brief at 47.58 MP](http://127.0.0.1:5204/references/?person=orla&a=c47f171daa4a8443ffbea39b55319611c3c4b4159c061aa8679ba56fcaafe2fc&b=1017d514aaee1832f42b3edfaafb4c2327577ba9f418f99b4cdbd4fc814eb857&region=Face) | 250 | −0.71 | 20.6° / 3.9° | 21.9° / 2.5° |
| [Spectral + texture at 16.61 MP](http://127.0.0.1:5204/references/?person=orla&a=c47f171daa4a8443ffbea39b55319611c3c4b4159c061aa8679ba56fcaafe2fc&b=8cc10de978bf010d7d14d72045291230a05e3d22eb012fb3b89f291ad33be18b&region=Face) | 84 | −0.61 | 17.1° / 4.6° | 19.2° / 3.4° |
| [Change lighting paragraph](http://127.0.0.1:5204/references/?person=orla&a=8cc10de978bf010d7d14d72045291230a05e3d22eb012fb3b89f291ad33be18b&b=894dd361cccba4df93072a314ab6a0480c863c0ef8cd5c9046a4ee12285e7109&region=Face) | 105 | −0.52 | 19.4° / 3.1° | 18.2° / 3.3° |
| [Crop both guides](http://127.0.0.1:5204/references/?person=orla&a=894dd361cccba4df93072a314ab6a0480c863c0ef8cd5c9046a4ee12285e7109&b=3251235c1b8dcecb4b3b58d550ce5b8b24f6f73b6b8c6b7a37433dae3d911d0e&region=Face) | 96 | −0.67 | 26.0° / 3.8° | 22.5° / 3.9° |
| [Change panels to transfers](http://127.0.0.1:5204/references/?person=orla&a=3251235c1b8dcecb4b3b58d550ce5b8b24f6f73b6b8c6b7a37433dae3d911d0e&b=a2a0d97efdb82f7b474dda8957af54b10712482908efee7f9e219e646b91d984&region=Torso&l=nearNormal&r=nearNormal) | 96 | −0.60 | 6.5° / 3.5° | 14.2° / 2.9° |

Use the full face and the native crops. More pixels gave a wider eye span, about 315 versus 195. The larger frame still has shine, smooth cheeks and a high waistband. The spectral sampler added local variation and also darkened the brow. Changing the lighting brief tempered the bias, yet all six exceeded a third of a stop. The face screen uses paired patches in linear sRGB at the forehead, temple and cheek relative to the pupil axis. A pose or pigmentation difference can contribute. A highlight tail cannot diagnose specular reflectance on its own. None is a diffuse texture plate.

The [surface worker](h3_fields.py) runs [Sapiens2](https://huggingface.co/docs/transformers/model_doc/sapiens2) pose, normal and pointmap estimates on the GPU. Keep the 682 × 1,023 whole and 768 × 1,024 torso predictions separate. The latter uses more samples per centimetre. The estimated blue mask is conservative and may miss a dark edge. A four-pixel chord crosses a boundary. Compare the median normal turn with two equal chords centred eight pixels either side, away from the external contour. A coincident natural crease can give a large ratio. The depth ratio uses absolute pointmap Z differences, with no claim to scale.

On copies, a [known flat blue spot](http://127.0.0.1:5204/references/?person=orla&a=a2a0d97efdb82f7b474dda8957af54b10712482908efee7f9e219e646b91d984&b=a2a0d97efdb82f7b474dda8957af54b10712482908efee7f9e219e646b91d984&region=Waist&r=control) changed the estimated normal at its perimeter by a median 3.0–3.9° on these six fronts. The colour-transfer frame changes by 3.73° at the spot and 0.18° on distant foreground. After an affine alignment on the distant region, the corresponding Z changes are 1.07% and 0.23% of the central 98% depth span. This measures predictor sensitivity. Subtracting these numbers from a real seam does not measure pressure.

## Geometry and colour

[Compare a label to the mesh normals](http://127.0.0.1:5204/references/?person=orla&a=855d6d66bc03490b2449895068027e45edce22f56fa81b93705a832bc7c2c695&b=855d6d66bc03490b2449895068027e45edce22f56fa81b93705a832bc7c2c695&region=Torso&l=labels&r=normal). Change the label or angle. The [Phase 1 surface](../../pipeline/sculpt/surface.py) exports and reloads a 53,514-vertex unrigged GLB. The ten cameras are prescribed orthographic projections of one smooth, opaque HM08-based artist’s dummy. Every field comes from visibility on that mesh. [Colour assignments](form_review.py) use object coordinates after rasterisation. No branch reads a clothing contour to change the normals on the mannequin. All ten silhouettes, raw normal vectors and float depths matched a separate re-render after applying both colour variants. This is a pipeline invariant. It cannot certify the shape of the person.

The [first fit](form_fit.py) used the original 765 px front and left-facing profile panels, a fixed 171 cm scale, a pose correction and broad stations at the chest, waist and hips. Smooth interpolation, cross-sections, hands, head and hidden volume are explicit design assumptions. The hand spread and lowered arms in the validation pose approximate the original stance. The guide pose opens the arms. The mesh remains schematic, especially through shoulders, feet and the transition from chest to abdomen.

| Visible outline overlap, below the hair and above the floor | Initial | Adjusted |
| --- | ---: | ---: |
| Front, fit | 84.7% | 90.2% |
| [Profile, fit](http://127.0.0.1:5204/references/?person=orla&a=3f9a7c22ead66d7a5373b3e21adfa6dd3b6729f18786d7550dbc126741d6a1ba&b=3f9a7c22ead66d7a5373b3e21adfa6dd3b6729f18786d7550dbc126741d6a1ba&u=Left&v=Left&l=design) | 74.6% | 88.8% |
| [Oblique, withheld](http://127.0.0.1:5204/references/?person=orla&a=7f8b4c20e2d59c995474b7227b251b6f46002fc51b97f638ab5e604a4ee2ab23&b=3f9a7c22ead66d7a5373b3e21adfa6dd3b6729f18786d7550dbc126741d6a1ba&u=L+45&v=L+45&l=difference&r=difference) | 84.9% | 86.9% |
| Rear, withheld | 83.9% | 90.0% |

The median shortfall at the front of the tank in profile fell from 48 to 11 sheet pixels. The two withheld panels were absent from the fitting file. They belong to the same design sheet. The aggregate includes arms and clothing and cannot establish the concealed anatomy. A marked mismatch remains on the oblique’s far shoulder, torso and heel. Preserve this result before further adjustment.

### First H3 edit using the form

The [grey pose guide and Ciara portrait](http://127.0.0.1:5204/references/?person=orla&a=fe5170898f185cd4f3671736da5e9a802ffb6a138a0fc1d4b0407d2a934c97bb&b=fe5170898f185cd4f3671736da5e9a802ffb6a138a0fc1d4b0407d2a934c97bb&l=guide) took 120 s at 16.61 MP after unloading the renderer. The guide defines the projection and opaque colour positions. The portrait owns expression and identity. Compared with [the first transfer attempt](http://127.0.0.1:5204/references/?person=orla&a=a2a0d97efdb82f7b474dda8957af54b10712482908efee7f9e219e646b91d984&b=fe5170898f185cd4f3671736da5e9a802ffb6a138a0fc1d4b0407d2a934c97bb&region=Torso&l=nearNormal&r=nearNormal), the waistband pressure is substantially lower. Measured normal turns are 3.68° upper and 3.27° lower with 2.65° and 2.29° on nearby strips. Thin contours remain. The light reading is −0.39 stops. The [jaw and expression](http://127.0.0.1:5204/references/?person=orla&a=cf8c553178f5325d7050bc587848d1f06029c49db739c78d3497a173472dcc9f&b=fe5170898f185cd4f3671736da5e9a802ffb6a138a0fc1d4b0407d2a934c97bb&region=Face) borrow from the mannequin. Both the text and conditioning changed, so the pair alone cannot establish cause.

## Camera and skin checks

The [same 16.61 MP front and seed](http://127.0.0.1:5204/references/?person=orla&a=8b04b78000b90c657968b6320e27e3e473c1a06ab3b575e401e7c9e79d57ddce&b=b4620dde6baf8c0228b3491c7369a0abf3e72b542c25899a8583054e39b04fcb&u=High&v=High) were used in two edits. Both describe the shot in degrees, direction of travel and visible surfaces. The second also names the mannequin as the source of camera, pose and coverage. Their closest [outline matches](camera_review.py) were 44° / 23° and 45° / 35° for a target of 45° / 35°. The search centres each silhouette and normalises its height. Blue overlap breaks near ties with a weight of 0.035. The reported overlap is silhouette only. A coarse search over all directions with local refinement cannot rule out every plausible pose.

In the first [three-view check](http://127.0.0.1:5204/references/?person=orla&a=bc8a3361c989ce543782d30935661e0685028e6c0a214851e4331c5a6f61d003&b=bc8a3361c989ce543782d30935661e0685028e6c0a214851e4331c5a6f61d003&u=High&v=High&region=Torso&l=nearNormal&r=meshNormal) a separate fit to estimated joints finds 43.9° / 33.0°. It assumes that front and profile are perpendicular, with both halves of each pair at the same depth in front. Wrist exclusion changes yaw by 0.4°. The profile has an extra visible far hand and its outline suggests 88° / 9°. Do not treat either method as a calibration target. The original upper colour boundary turns 9.37° versus 2.45° nearby on the elevated view. Retain the raw crop, the guide and the inferred mesh fields separately.

The [texture reviewer](h3_detail.py) reprojects a 64 × 64 native square with 16 px padding. It requires valid rays in both images, outside the label and foreground margins, facing both cameras, within two target pixels of the visible mesh depth. The location nearest each declared site is chosen before looking at texture. Seven sites qualified on the front and high pair. The forearm lacked a complete window. The [fine band](http://127.0.0.1:5204/references/?person=orla&a=242f26be73cade3d0b5708f6fee1b4435581a96531b7962a90880570a0717e29&b=242f26be73cade3d0b5708f6fee1b4435581a96531b7962a90880570a0717e29&u=Cheek&v=Cheek&l=fine&r=obliqueFine) correlates from −0.038 to 0.024. A shift picked only on the broad band does not restore fine agreement. [Sending the original through the exact same cameras and back](http://127.0.0.1:5204/references/?person=orla&a=242f26be73cade3d0b5708f6fee1b4435581a96531b7962a90880570a0717e29&b=242f26be73cade3d0b5708f6fee1b4435581a96531b7962a90880570a0717e29&u=Cheek&v=Cheek&l=fine&r=returnFine) yields 0.915–0.964. Halving the original yields 0.677–0.842 and moving it a single pixel gives 0.356–0.569. The controlled resampling loss alone cannot explain this mismatch. Light, anatomical drift and invented texture all remain plausible. Never average those pore positions into a measured texture.

## Offline review

Keep the two original H3 directories, the pinned job directories under `.cache/body83/turn/` and the private `form/` bundle. Run from the repository root with the shared server open. No provider key, running pod or model weights are needed.

```sh
export THRUM_OFFLINE=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python proof/83-body/h3_review.py
.venv/bin/python proof/83-body/form_review.py --publish
.venv/bin/python proof/83-body/h3_publish.py
.venv/bin/python proof/83-body/h3_detail.py pores --pair cast16 guided_cast16_high
```

The [index](h3-turns.json) pins captures, exact graphs, guides where present and verified raw arrays. Retain the private files. A clean checkout has no portrait. Use `collect NAME` and `maps NAME` only during an authorised rental, followed by `h3_publish.py --pin NAME` for newly verified files. The [form source](form_source.py) packs the two panels and public rest mesh. `form prepare` transfers this restricted package and runs the fit on the Canadian pod. Rendering the saved cage in the reviewer is deterministic. The gallery’s download is the reloaded, untextured block-in, not an accepted sculpt.
