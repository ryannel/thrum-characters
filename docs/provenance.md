# Source and licence register

Original review on 15 December 2026. Fourth character added 16 December 2026. Preserve the source receipts and a record of the subscription in effect when each Studio job was submitted. This register documents the origin of the assets. It does not certify exclusivity, copyrightability or clearance of likenesses and third-party rights.

## Software and reusable assets

| Component | Origin and licence | How it is used |
| --- | --- | --- |
| Thrum | [MIT](../LICENSE) | Original orchestrator, template fitting and material code, viewer, tests, scripts, shaders and native projection code |
| HM08 template data | [MPFB2, pinned revision, licence section C](https://github.com/makehumancommunity/mpfb2/blob/0bf1118c5918b60c6f86c7ad7f05fa3cf1012613/LICENSE.md), [CC0 1.0 text](../templates/LICENSE.ASSETS.md) | Base geometry, macro targets, template rig, weights, helper data and attachment points. The MakeHuman files named `rig.mixamo.json` and `weights.mixamo.json` describe a compatible bone layout. No downloaded Adobe character or animation is included |
| Face deformation data | [MakeHuman faceunits01 asset pack](https://static.makehumancommunity.org/assets/assetpacks/faceunits01.html), [asset pack licences](https://static.makehumancommunity.org/assets/assetpacks.html) | CC0 face unit deltas by Mika Suominen, retained under `templates/targets/faceunits`. The 52 input names follow the ARKit convention |
| System assets | [MakeHuman system assets](https://static.makehumancommunity.org/assets/assetpacks/makehuman_system_assets.html), [licence explanation](https://static.makehumancommunity.org/about/license.html) | CC0 attachments for the source cage and body studies, including mouth geometry, hands and garments. The two fitted dental arches and irises use local procedural geometry and generated study images |
| Three.js | [MIT](https://github.com/mrdoob/three.js/blob/r184/LICENSE) | Runtime renderer, glTF loading, orbit and decoding helpers. The browser build carries the distribution notice |
| Vite and validator | [Vite MIT](https://github.com/vitejs/vite/blob/main/LICENSE.md), [Khronos validator Apache 2.0](https://github.com/KhronosGroup/glTF-Validator/blob/main/LICENSE) | Development server, bundling and offline format checks. Exact package versions and integrity records are in `package-lock.json` |

The MPFB add-on code and its interface are separate from the CC0 asset data. This project imports the data directly. The editable master is reconstructed from that data by `pipeline/blender_master.py`. The reusable master asset is provided under [CC0 1.0](../templates/LICENSE.ASSETS.md). The licences of Blender, authoring dependencies and service implementations remain with their respective projects.

The downloaded MakeHuman archive SHA-256 digests are recorded below. Only the required asset subset is retained in the templates directory.

| Archive | SHA-256 |
| --- | --- |
| MakeHuman system assets | `b542127a8e25547c7c29c19f2d1d2adb9a664c80396ecd694095dbc8028a0107` |
| faceunits01 | `d113107bd7eb59f3af4df6fc0ec29bfcc593f496d0b336aec14f086a80ce7146` |

## Generated artwork

The [Phase 2 reference study](../proof/82-references/README.md) conditions Google Nano Banana 3 on authorised fictional adult hairless tiles, then on the generated sheets. One subscription comparison uses the same text through Antigravity without an input image. Its underlying image model version was not reported. The [local bank](../proof/82-references/sources.json) records source digests. The control figures use the existing template and clothing locally. Keep all generated captures and pixel derivatives private. Check the [service terms](https://aistudio.google.com/docs/terms#use-generated) and provenance of a finished editable character before approving distribution.

The [Phase 1 rough sculpts](../proof/81-sculpt/README.md#input-decisions) use original text descriptions for three Nano Banana 3 sheets and six predicted fields conditioned on those sheets. The earlier Orla sheet was used locally for a separate silhouette check. The [request log](../proof/81-sculpt/attempts.json) identifies the retained images by digest. Keep images, review exports and private receipts local. No open licence is claimed for them. The [procedural reel generator](../proof/81-sculpt/reel.py) is original project code under the repository MIT licence and requires no generated artwork.

The 18 December 2026 review in the repository's `docs/provider-terms.md` covers the five characters and the separate replay archives. Open release remains pending. In particular, check [Tripo §3.2](https://www.tripo3d.ai/terms) alongside the paid licence for restrictions on third-party use and AI identifiers.

Arun's imported portrait matches the original OpenAI image in `proof/61-beard/arun.png` by SHA-256. His saved inputs include 34 Gemini images and Studio exports for the head, retexture and hair volume. The files identify the sources without establishing account entitlements.

Orla's selected fictional portrait was created from text with OpenAI ImageGen and imported as the original concept. The text-only comparison sheet and a separate guided 30° study are outside the build. Her 34 Nano Banana outputs include 13 foundation images, one portrait hair mask, six colour views, five normal fields and nine isolated hair studies. Tripo Studio supplied the head, retexture and hair volume. The UV projection, pigment transfer, growth area and groom are local computations. Her motion estimates use the aggregate of neutral-relative observations from Ivar, Mara and Ren. A replay includes the aggregate in `templates/motion-prior.json`. No additional identities, scalp images or expression photographs are implied by that file.

For Ivar, Mara and Ren, Nano Banana 3 produced an isolated 4K hair sheet and eight dense images per subject. Four tiles from each sheet supplied a separate Tripo Studio reconstruction. A further two 4K outputs per subject estimate the growth boundary. The first uses a locally rendered four-camera sheet and the original concept to infer a close cut. The second segments that generated sheet. The editable strands, texture atlas, card levels, root shading and wind animation are built locally. Check each replay archive for the required hair images and sanitized Studio evidence. Earlier archives predate the hair volumes. The viewer receives derived accessories, downsampled review sheets and public stage metadata. Keep the original observations, private job identifiers, transfer URLs and credentials out of the viewer. For subsequent characters the optional RGB route uses the turnaround directly and omits the eight generated dense images. Hair curves and animation remain local in both routes.

The first three fictional briefs are in `pipeline/banana.py`. Their concept images and related captures were produced with Nano Banana 3 through the configured Gemini API. The [Gemini API additional terms, Use of Generated Content](https://ai.google.dev/gemini-api/terms#use-generated) explain Google's position on generated content and the user's responsibilities. Outputs can be similar across users. A project's use of a private image or likeness requires permission for the chosen service and the resulting work.

The three original multiview heads and their three detailed retextures were produced through the connected personal Tripo Studio account. The account holder confirmed an active paid Studio plan. [Tripo terms, section 5.2.2](https://www.tripo3d.ai/terms) grant paid content commercial use rights subject to the applicable terms and third-party rights. The generating account and the status of each job at creation matter. A later upgrade does not automatically change the status of an earlier free output. The account confirmation is the evidence available here. The project did not independently audit billing.

The MIT and CC0 notices do not relicense individual character images, captures, Tripo sculpts, baked portraits or performances assembled with that artwork. Keep those under the account holder's applicable rights. The source and face packages are separated for that reason. The local receipts for each image record inputs, prompts, model IDs and digests. Studio receipts in the workspace retain task and export history. Portable replay packages omit account references.

## Open character releases

The goal is to distribute finished characters and editable source with permission to use, modify, sell and redistribute the assets themselves. Creating or regenerating the character may require paid subscriptions, commercial software, GPU rental or per-image fees. The open licence must let recipients reuse and redistribute the delivered assets, including modified versions, without buying a generation service. This section describes a proposed release process. The existing showcase remains under the terms recorded above.

| What ships | Proposed treatment |
| --- | --- |
| Thrum code | Keep the [MIT notice](../LICENSE). Retain third-party notices for bundled dependencies. |
| Original character assets | Prefer [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) for rights the author can dedicate. Where attribution is wanted, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) is an open alternative. Use MIT for assets only with an explicit grant covering those files and compatible upstream terms. |
| Third-party content | Preserve applicable grants and attribution. Replace components that prevent the intended distribution or keep the affected build outside the open collection. |
| Tools, model weights and services | Check permitted use, distribution of weights and any output conditions separately. Record the exact checkpoint or service terms. A tool licence alone does not determine the character's licence. |

### Before labelling a character open

1. List the actual files and their sources, including packed Blender resources, mesh and rig, morphs, skin, eyes, teeth, hair, clothes, animations, thumbnails and any shared motion data. Trace derived content to its inputs. Keep private receipts out of public packages.
2. Record creator, source, digest, applicable terms at acquisition, rights to the underlying references and any likeness permissions. Check whether each contribution can be shared in editable form and reused in another character, including commercially. Do not infer this from permission to sell a game.
3. Check provider terms for each generated contribution. [Gemini's generated content terms](https://ai.google.dev/gemini-api/terms#use-generated) address ownership and attribution. [Tripo's terms](https://www.tripo3d.ai/terms) address licensing paid content in section 5.2.2 and impose other conditions on use and distribution. Retain the version applicable to the job. A provider declining ownership does not establish copyright or clear third-party rights.
4. Package a per-file licence manifest, applicable licence texts, notices, the runtime asset and editable source. Confirm the recipient can open, modify and re-export the character without the original subscription or account. Record separately whether regenerating the character from scratch requires external services.
5. If rights are unresolved, keep the open designation pending. An open release can be prepared from different inputs without changing the status of earlier builds.

### Geometry model selection

Evaluate each candidate in two steps. First verify that the creator may use the specific service plan or checkpoint for the proposed work. Then check whether its terms allow the intended open grant for the delivered files, including standalone assets and derivatives. Distinguish an intermediate depth estimate from a texture shipped directly in the GLB. Record the version and terms for both. Keep provider credentials and model weights outside character downloads.

Paid Nano Banana captures and Tripo Studio jobs remain candidates. Compare them with [Sapiens 2](https://github.com/facebookresearch/sapiens2/blob/main/LICENSE.md), [Marigold Normals](https://huggingface.co/prs-eth/marigold-normals-v1-1) and [Depth Anything 3 Base](https://huggingface.co/depth-anything/DA3-BASE) where the intended use and output rights are clear. [MoGe-2 ViT-L Normal](https://huggingface.co/microsoft/moge-2-vitl-normal) lists non-commercial weights, so obtain appropriate permission before commercial use. Rank eligible options by reconstruction quality, consistency and cost per accepted character. No candidate is cleared solely by inclusion here.

## Build-only tools

* The landmark pass uses the [MediaPipe Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker) to measure reference points. [Project maintainer clarification on the model licence](https://github.com/google-ai-edge/mediapipe-samples/issues/407) covers the Google-hosted task weights. `pipeline/landmarks.py` verifies the model digest. The exported character and playback code contain no detector weights.
* [Blender](https://www.blender.org/about/license/) is used through its separately installed Python distribution for mesh work, editable files, BVH checks and Cycles previews. The glTF writer and web runtime are standalone. No Blender executable is shipped in the kits.
* The Python packages in `requirements.txt`, local C++ toolchain, Chrome and optional FFmpeg installation are build or review tools. Their binaries are excluded from the downloadable kits. No non-commercial research checkpoint, MetaHuman rig, restricted base mesh or proprietary engine runtime was used.

Use the [runtime notices](../web/public/THIRD_PARTY.txt) when distributing the viewer. Keep the implementation licence in source distributions. Check the terms applicable to each new input and service account before commercial release.
