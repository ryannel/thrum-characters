# Orla • recover Ciara and test the front

The [O 606 camera test](KREA-SEED.md) and [raw latent experiment](KREA-LATENT.md) start from text alone. They use the supplied portrait only for offline comparison.

23 December 2026 · [A8 and the closest portrait](http://127.0.0.1:5204/references/?person=orla&a=0e3479fd4bb1a2f19fd21a8ef0a46dec1f34f0d9beff3a5f5d9f5a7aa7af0476&b=e56bbeba6ec6b85633a8d00529bfb177d0ea0741a9dcce0a9a16caa543b8fa67&region=Face) · [Ciara and the bare head](http://127.0.0.1:5204/references/?person=orla&a=0e3479fd4bb1a2f19fd21a8ef0a46dec1f34f0d9beff3a5f5d9f5a7aa7af0476&b=9735b8e28f8a1972fc781fbdf032a8cfaaa6c6eb44bd396db559b5cfe3b3b1ce&region=Face) · [H3 and Krea](http://127.0.0.1:5204/references/?person=orla&a=818ab96f1711749f65d02f5de444c135acdb0b169a4fb27524f0ed9cd3a3f308&b=9735b8e28f8a1972fc781fbdf032a8cfaaa6c6eb44bd396db559b5cfe3b3b1ce&region=Face) · [Skin colour](http://127.0.0.1:5204/references/?person=orla&a=a68f54e1cdedadce0718628f3ba3ac990cdf3c19e9ea43a5689214b6fb48ba1e&b=865880de252ff9cbf23ed86137dc1b729ba43255672d0b1e2fccfc9d32dddd42&region=Face) · [Rendered normals](http://127.0.0.1:5204/references/?person=orla&a=d94cfd61e704f03a5f936cc8b2f7c36dfdfb3d086f8cee361f0582048792bbbb&b=a8412067f8479cb0717b36853c314cc843e2c3deea00eff305d805de3b000a6c&region=Face)

**Use the supplied A8 portrait as the likeness reference.** The current front is a private sculpting experiment. It leaves the signed designs, their approval and the sculpt unchanged. The portrait arrived independently of the earlier pose studies. None of the four earlier body references enter this workflow. The new whole-body inputs show adult figures in opaque racing swimsuits.

## Which image and which seed

The [v6 manifest](https://github.com/ryannel/media-lab/blob/d82a5db825b8a37c7b0fec1d92a510b990502dbb/characters/ciara/dataset/v6/manifest.json) names `A8_H_front_soft_s707.png`. The [cell recipe](https://github.com/ryannel/media-lab/blob/d82a5db825b8a37c7b0fec1d92a510b990502dbb/characters/ciara/recipes/v6_cells.py#L124-L153) and [workflow](https://github.com/ryannel/media-lab/blob/d82a5db825b8a37c7b0fec1d92a510b990502dbb/workflows/templates/krea-txt2img.api.json) fix the original run at 1,024 × 1,280, seed **707**, 12 Euler steps, simple schedule, CFG 1, Qwen3-VL 4B BF16 text, Wan 2.1 decode and zero character weight. The template's default model is stock Turbo. The cell overrides it with `fineporn_v4_int8`. Only vanilla Krea 2 Turbo FP8 was used here. The inactive character node was removed entirely.

The Git history distinguishes the earlier dark-bob [seed search](https://github.com/ryannel/media-lab/commit/e5139f2f2700fda4bb81247ac8a9fd10e8514dd4) from this portrait. [The lab's comparison](https://github.com/ryannel/media-lab/commit/6d58ea2c9c) also records a change of likeness when switching checkpoints. Seed 42204 belongs to the earlier search. The six other stock Turbo candidates test different face shapes. Copying any of their prompts would change the target.

The clipboard file has no prompt metadata. The [archived measurements](https://github.com/ryannel/media-lab/blob/d82a5db825b8a37c7b0fec1d92a510b990502dbb/characters/ciara/triage/dataset-v6-likeness.csv) give a stronger check than a description of a smile and earrings. [Remeasurement](krea_provenance.py) reproduced all four geometric columns of the finished A8 entry. The outer eye corners span 337 px, yaw proxy is 0.15, the 48-point normalised alignment residual is 0.0226 and its standardised score is −0.79. The last two metrics are related. Exactly one of 35 source and 35 finished records matched all four. Before [the documented neck cleanup](https://github.com/ryannel/media-lab/blob/d82a5db825b8a37c7b0fec1d92a510b990502dbb/characters/ciara/recipes/v6_assemble.py) the residual was 0.0225. Strong provenance evidence, subject to detector rounding. Git contains the recipe and numbers, with no source PNG available there for byte comparison. See [pinned provenance](krea-source.json).

## Which portraits actually used Turbo

The [first shot list](https://github.com/ryannel/media-lab/blob/2c2dabfd0726570fc5cc8db4fbb17d800aab9044/characters/ciara/recipes/dataset-v1-plan.json) and the [first training set](https://github.com/ryannel/media-lab/blob/2c2dabfd0726570fc5cc8db4fbb17d800aab9044/characters/ciara/dataset/v1/CAPTIONS.md) have similar names. The shot list uses seed 71658 for the dark bob with smoky eyes and 707 for the barefaced hero. The first training set instead draws its thirty core images from dataset-v2-plan and twenty-four more from clothed-02. The 249-word head recipe is H_front, seed 707.

The [loader](https://github.com/ryannel/media-lab/blob/2c2dabfd0726570fc5cc8db4fbb17d800aab9044/scripts/bodysweep.py#L26-L78) loads a template named for Turbo, then replaces node 4 with the per-variant selection, the plan selection, or its own fineporn_v4_int8 default. The [audit](krea_roots.py) checked each selected identifier against its caption filename, including three replacements in the first pool, C24, the higher-resolution corrections and the eight added left views. All three early staging commits use the same loader and template blobs. The following counts are planned renders. [Generated images and per-request records were excluded from Git](https://github.com/ryannel/media-lab/blob/master/.gitignore#L1-L10). An unrecorded setting on a worker cannot be resolved from these files.

| Historical source | Total | Stock Turbo | Trained character weight |
|---|---:|---:|---:|
| [Early two-model comparison](https://github.com/ryannel/media-lab/blob/2c2dabfd0726570fc5cc8db4fbb17d800aab9044/characters/ciara/recipes/hs-front-07.json) | 24 | 12 | 0 |
| Initial shot list, before the extra hero | 30 | 0 | 0 |
| Training sets [v1](https://github.com/ryannel/media-lab/commit/2c2dabfd0726570fc5cc8db4fbb17d800aab9044), [v2](https://github.com/ryannel/media-lab/commit/0718b54dcd9abd88351e13db67b10d7ed19e6a8f), [v3](https://github.com/ryannel/media-lab/commit/ad8c93972b107320e9e6d138974ca40136e34cf7) | 54 + 62 + 62 | 0 | 0 |
| [Stage A v1](https://github.com/ryannel/media-lab/blob/d82a5db825b8a37c7b0fec1d92a510b990502dbb/characters/ciara/runs/krea2-v1/eval-A.json), [v2](https://github.com/ryannel/media-lab/blob/d82a5db825b8a37c7b0fec1d92a510b990502dbb/characters/ciara/runs/krea2-v2/eval-A.json), [v3](https://github.com/ryannel/media-lab/blob/d82a5db825b8a37c7b0fec1d92a510b990502dbb/characters/ciara/runs/krea2-v3/eval-A.json) | 144 | 144 | 1 each |

The later [v4](https://github.com/ryannel/media-lab/tree/d82a5db825b8a37c7b0fec1d92a510b990502dbb/characters/ciara/dataset/v4), [v5](https://github.com/ryannel/media-lab/tree/d82a5db825b8a37c7b0fec1d92a510b990502dbb/characters/ciara/dataset/v5) and [v6](https://github.com/ryannel/media-lab/tree/d82a5db825b8a37c7b0fec1d92a510b990502dbb/characters/ciara/dataset/v6) sets declare the same alternate checkpoint. A1 retains the dark bob in each set. A8 has long hair and pearl studs. Its colour changes from dark brown through chestnut to auburn. The selected seed stays 707.

The [archived coordinates](https://github.com/ryannel/media-lab/blob/e7d006f8693d1c4ff3f399f59c155e5f07781137/characters/ciara/triage/likeness-707.json) record original renders from [hair-var-01](https://github.com/ryannel/media-lab/blob/5cd0508d41db12aac30c141c24de0a04018b73d0/characters/ciara/recipes/hair-var-01.json). At identical text, seed, size and schedule on vanilla Turbo, median displacement across 48 points was 17.61 pixels for the dark bob, 17.03 for the red bob and 75.01 for the copper waves. In the last case the eye span fell from 330.72 to 290.65 pixels. These numbers include pose and scale. The [separate aligned comparison](krea_historical.py) removes translation, scale and rotation before comparing form.

## Portrait tests

The face gap below is a separate measure. It is the mean distance between 25 corresponding landmarks after aligning the pupils, divided by the distance between pupils. Only compare matching frontal poses. A smaller gap measures closer geometry in that image plane. It does not certify identity or depth.

| Vanilla Turbo input | Width × height | Face gap |
|---|---:|---:|
| [A8 text at original settings](http://127.0.0.1:5204/references/?person=orla&a=0e3479fd4bb1a2f19fd21a8ef0a46dec1f34f0d9beff3a5f5d9f5a7aa7af0476&b=a9c778cf367edd18cc9b1b808169e6dc4f123ae3455f4f2caafb1a6417888610&region=Face) | 1,024 × 1,280 | 0.0506 |
| [Same, 8 steps](http://127.0.0.1:5204/references/?person=orla&a=0e3479fd4bb1a2f19fd21a8ef0a46dec1f34f0d9beff3a5f5d9f5a7aa7af0476&b=91e623664e833d7f5ebe0859cb6cfe315ab90d8dca2b39aeebd473f135218af9&region=Face) | 1,024 × 1,280 | 0.0555 |
| [A8 text](http://127.0.0.1:5204/references/?person=orla&a=0e3479fd4bb1a2f19fd21a8ef0a46dec1f34f0d9beff3a5f5d9f5a7aa7af0476&b=dba76b6724e73b53edef932a0d421f359bc329c16b2d82def4d84419867f5530&region=Face) | 1,536 × 1,920 | 0.0722 |
| [A8 text with the supplied image at 0.25 denoise](http://127.0.0.1:5204/references/?person=orla&a=0e3479fd4bb1a2f19fd21a8ef0a46dec1f34f0d9beff3a5f5d9f5a7aa7af0476&b=d0fced995cda6c221f22c3c18c2d8a83c49389ea6efa959b493c61923489cd6f&region=Face) | 1,536 × 1,920 | 0.0165 |
| [Same at 0.46](http://127.0.0.1:5204/references/?person=orla&a=0e3479fd4bb1a2f19fd21a8ef0a46dec1f34f0d9beff3a5f5d9f5a7aa7af0476&b=042cef171929fab851122c44771cfa8ea8961f1d253ff43befebf10db9705a93&region=Face) | 1,536 × 1,920 | 0.0224 |
| [Simpler portrait wording, 6 steps at 0.155](http://127.0.0.1:5204/references/?person=orla&a=0e3479fd4bb1a2f19fd21a8ef0a46dec1f34f0d9beff3a5f5d9f5a7aa7af0476&b=e56bbeba6ec6b85633a8d00529bfb177d0ea0741a9dcce0a9a16caa543b8fa67&region=Face) | 1,536 × 1,920 | 0.0138 |
| [Same at 0.23](http://127.0.0.1:5204/references/?person=orla&a=0e3479fd4bb1a2f19fd21a8ef0a46dec1f34f0d9beff3a5f5d9f5a7aa7af0476&b=ac56bc8dcc11435255ec2b22d6d1a33a863fe9aaddb1842b4fd653fe9d182c93&region=Face) | 1,536 × 1,920 | 0.0190 |
| [A8 text with FP8 text encoder](http://127.0.0.1:5204/references/?person=orla&a=0e3479fd4bb1a2f19fd21a8ef0a46dec1f34f0d9beff3a5f5d9f5a7aa7af0476&b=d57817cfb8cdea6b1ac9fcc395a893726bf6615977f9618d266ad28a32f22def&region=Face) | 2,048 × 2,560 | 0.0683 |

The exact text calls for one-sided window light, long lashes, arched brows, film grain and freckles. It is a useful identity study. It conflicts with technical capture in every one of those respects. At the same display scale, foreground texture contrast on a fixed cheek patch rose from 4.18 grey levels on the source to 6.76 with A8 image conditioning. The gentle pass brought it down to 5.63. Added grain and enlarged freckles can look like detail. The most faithful trial retains considerable information from the supplied image.

## Native resolution and text-only casting

The [historical pair test](krea_bob.py) runs 22 dark hair and auburn pairs. Changing just the hair language moved the face by a median 0.0248 eye spacings. The median distance to the supplied portrait went from 0.0728 to 0.0672. The stock checkpoint's strongest auburn combination still measured 0.0529. The original seed and the hair change alone were insufficient.

The [native study](krea_optics.py) keeps unaltered Krea PNGs and separates the text-only and reference paths inside `Ciara-Krea-native.zip`. A8 with the BF16 text encoder and no input image measured 0.0546 at 1,600 × 2,000 and [0.0644 at 2,048 × 2,560](http://127.0.0.1:5204/references/?person=orla&a=0e3479fd4bb1a2f19fd21a8ef0a46dec1f34f0d9beff3a5f5d9f5a7aa7af0476&b=8db634cc0d14158e0a07380991ad26d972aeb7baaa2df762c7a67d50c23866a1&region=Face). The one-sided light at the latter size measured 1.015 stops in the face test. Sampling at a larger size changes the face even with the same seed.

The reference-conditioned [2,048 × 2,560 photograph](http://127.0.0.1:5204/references/?person=orla&a=0e3479fd4bb1a2f19fd21a8ef0a46dec1f34f0d9beff3a5f5d9f5a7aa7af0476&b=f8a1f77fbaec25c9e0838b4939fcb81d9a8555f1a1f9f5d256e132051e4fe6b3&region=Face) scored 0.0127. With [only the seed changed from 707 to 708](http://127.0.0.1:5204/references/?person=orla&a=0e3479fd4bb1a2f19fd21a8ef0a46dec1f34f0d9beff3a5f5d9f5a7aa7af0476&b=c9143f0b0a3ebf00aeb07f0de8e3e3d8e2dffd35e18d3e3d78a7a629c0975947&region=Face) the distance was 0.0090. The [2,560 × 3,200 photograph](http://127.0.0.1:5204/references/?person=orla&a=0e3479fd4bb1a2f19fd21a8ef0a46dec1f34f0d9beff3a5f5d9f5a7aa7af0476&b=9dbbd448bde10ab73cfe4f1e2f931cb08fdc2f8ac1b1f070316bb26c166ed3d9&region=Face) measured 0.0153. All three have about 0.8 stops of side shading. At 2,048 pixels wide, subtracting a round trip through the original 1,024 width leaves a fine signal whose correlation between seeds is 0.0006 on the near cheek, 0.0211 on the far cheek and 0.0074 on the forehead. Even with a guide, do not interpret this newly sampled texture as measured relief.

## Fast casting from text

The [nine candidate viewer](http://127.0.0.1:5204/references/?person=orla&a=0e3479fd4bb1a2f19fd21a8ef0a46dec1f34f0d9beff3a5f5d9f5a7aa7af0476&b=91c8dbc48120c9325397bf9f939709927d0eddfef6745372efe4ef14ad9be2ab&u=Front&v=O+606&free=1&region=Face) holds the original still on the left. The other side contains independent photographs from noise. Choose a thumbnail or select its prompt letter and seed. [All 63 likeness tests](http://127.0.0.1:5204/references/?person=orla&a=0e3479fd4bb1a2f19fd21a8ef0a46dec1f34f0d9beff3a5f5d9f5a7aa7af0476&b=5f10adbb576a7b45970c25aaf6f5423867dbd1dc425282d7c434aa83b4a2137e&u=Front&v=A+606&free=1&region=Face) and [15 attempts at hair removal](http://127.0.0.1:5204/references/?person=orla&a=0e3479fd4bb1a2f19fd21a8ef0a46dec1f34f0d9beff3a5f5d9f5a7aa7af0476&b=35a593e16492282ae0595510d6df0a03c4648a69b13dce7f39d1a2244dbddf38&u=Front&v=AA+707&free=1&region=Face) are also available. The [recipes](krea_casting.py) use vanilla Krea 2 Turbo FP8 scaled, BF16 Qwen3-VL, Wan 2.1 decode, 768 × 960, eight Euler steps, simple schedule, CFG 1, denoise 1 and zeroed negative conditioning. The [offline audit](krea_cast_review.py) checks every graph against these exact settings, prompt and seed. It verifies all 78 sampler executions, distinct IDs and file hashes. No adapter or image node was present. Median execution time was 8.41 seconds. The GPU executed these requests in 678 seconds altogether, about $0.116 at the quoted rate including disk. The lease ledger already includes this time.

| Candidate | 2D face gap | Eye-line roll | Selection |
|---|---:|---:|---|
| Supplied Ciara | 0 | +9.85° | Likeness reference |
| O · 606 | 0.0540 | −0.69° | Full cheeks, convincing freckles and colour. Heavier shadow on the opposite side. |
| U · 707 | 0.0582 | +15.49° | Close to the composition. Shorter nose-to-chin distance. |
| N · 707 | 0.1060 | −13.94° | Closest eye opening and a dimple. Face turns away. |
| A plain · 707 | 0.0287 | +24.64° | Strong landmark agreement. Too much roll and soft skin. |
| A · 707 | 0.0341 | +24.31° | Same settings with “beautiful” added. Slightly narrower nose. |

O · 606 is the casting suggestion. This is a new interpretation. Use the actual A8 concept as the comparison anchor. The exact O text follows.

> Unretouched, grainy film portrait of a beautiful freckled redhead from Belfast aged twenty-two. Hundreds of freckles on pale warm skin. Fresh flushed cheeks and a small straight nose. A curvy fit young woman with a soft round face, full cheeks, defined jawline, large light green eyes with long eyelashes, dark brown arched eyebrows, full pink lips and small pearl studs. Her natural auburn hair is wavy and a bit messy. The camera is at her eye level. Her face is nearly square to the camera. Soft direct eye contact, her lips together in an affectionate lopsided smile, one cheek dimpling. Head and shoulders portrait, plain cream wall, soft window light, natural colour, visible skin texture, no makeup. 85mm lens, Kodak Portra 400.

The comparison strips in `Orla-Turbo-text.zip` use the original camera and a second whole-image alignment by eye spacing. The archive includes the 78 originals, node graphs, prompts and measurement data. Repacking the archive from the receipts reproduced SHA-256 `dbce2118663562102694cd27d36698e59abc6e68647a6f88433d1d65da9ea2fb`. The unassisted trials with total alopecia, shaved eyebrows, repeated baldness or shorter instructions all retained hair, brows and lashes. They cannot start technical capture as they stand.

## The hairless front

The [registered face](krea_register.py) uses the eye line of the single original. A masked Krea pass with the [public identity adapter](https://huggingface.co/conradlocke/krea2-identity-edit) recovers the skull and ears. [Margin masks](krea_margins.py), [skin and eyelid reconstruction](krea_face.py), a mild 1,280 × 1,600 pass and a 1,536 × 1,280 eye crop separate the aperture from the lashes. The edited lids open less than the source. Keep all synthetic skin and reconstructed edges out of independent shape validation. No Media Lab LoRA was used.

The full frame uses the [Open hands pose](POSE.md), a public [depth adapter](https://huggingface.co/Patil/Krea-2-depth-controlnet), a 1,408 × 2,112 base and 19 separately sampled 1,536 × 1,536 overlapping windows. [Assembly](krea_full.py) retains the broad silhouette and rejects large local displacements. The 5,632 × 8,448 result is assembled. Its dimensions alone say little about the detail available for normals.

| Front | Pixels between pupils | Face gap | Neck relative to cheek, stops |
|---|---:|---:|---:|
| Earlier Krea refinement | 111 | 0.0768 | −1.152 |
| H3 portrait48 | 295 | 0.0639 | −3.455 |
| Krea shape input | 302 | 0.0338 | −0.153 |
| Krea soft preview | 298 | 0.0337 | −0.068 |
| Colour estimate | 300 | 0.0343 | −0.009 |

The colour preview keeps dark openings visible and is unsuitable for a direct texture bake. Use the alpha of `samples.png` for sampling experiments only. It retains 6,060,762 pixels and excludes eye openings, nostrils, lips, ears, hard crease boundaries, nails and garment edges. The allocation of detail between colour and shape remains uncertain.

## Why the normals stay provisional

Sapiens 2 predicted camera-space normals and point maps at 682 × 1,023 for the body and 768 × 1,024 for the face, two controls, both hands and both feet. The [normal comparison](http://127.0.0.1:5204/references/?person=orla&a=e6fe54db6997da940c81134f06033622ef83f81bd8e0d5e60ad58398e6326420&b=027174a6b36741cc740ba1476adf48653008ba7d199b7c680a3fe0727ae4ba32&region=Face) uses identical camera pixels. In the first face estimate, 202 of 215 detected forehead pigment spots acquired a concave normal signal. The median signed bend was −1.632°. Removing the broad illumination before inference made it worse at −3.130°. [Conservative filtering](krea_surface.py) brought the median absolute response to 0.043° and left the protected eyes, nose and lips untouched. It also removes some genuine fine structure. An independent set of 143 cheek positions moved from 0.990° to 0.044° median absolute bend.

Rejecting grazing normals opens holes in seven of the eight observations. The strict outline inspection also reports offsets. Preserve the unmodified fields, the proposal and the masks separately. No normal or mesh has been approved. See [pinned front measurements](krea-front.json).

## Offline replay

The archive lives in `.cache/krea83`. Preserve the exact input, PNGs, graph JSON, sent hashes, execution histories and returned hashes. Keep private image archives and controller credentials outside Git. Historical text was read from the GitHub API by file and commit without cloning. The legacy Face Mesh calculation needs the separate cached Python 3.12 environment with MediaPipe 0.10.21. The recorded 0.10.14 wheel was unavailable. The substitutions and hashes are in the provenance record.

```sh
export THRUM_OFFLINE=1
.cache/krea83/geometry/bin/python proof/83-body/krea_provenance.py
.cache/krea83/geometry/bin/python proof/83-body/krea_historical.py
.venv/bin/python proof/83-body/krea_roots.py
.venv/bin/python proof/83-body/krea_bob.py --review
.venv/bin/python proof/83-body/krea_optics.py
.venv/bin/python proof/83-body/krea_cast_review.py
.venv/bin/python proof/83-body/krea_a8.py
.venv/bin/python proof/83-body/krea_deliver.py
.venv/bin/python proof/83-body/krea_surface.py
.venv/bin/python proof/83-body/krea_front.py
.venv/bin/python proof/83-body/krea_spend.py
```

This uses the saved GPU observations and strict inspection. Rebuilding the front reproduced the recorded evidence and the complete ZIP byte for byte. `Ciara-A8-Turbo.zip` contains the comparison portraits, actual workflows and original prompt. `Orla-Krea-front.zip` contains all three front images, the measurement arrays, the original and limited normals, the sample masks and the failure report.
