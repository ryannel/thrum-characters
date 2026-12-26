# Orla • from a raw prompt to ten small cameras

23 December 2026 · [History and casting](KREA-FRONT.md) · [Earlier ten-camera measurements](KREA-TURN.md) · [Open hands](POSE.md)

The starting portrait O 606 was made from [text alone](krea_casting.py). No earlier body picture, supplied portrait, LoRA or image embedding enters its graph. The original Ciara is used only in local comparisons for this branch. The current character design remains unsigned.

## Tests

Use Krea 2 Turbo FP8 scaled, BF16 Qwen3-VL text and Wan 2.1 decode. The portrait exposures are 768 × 960 at eight Euler steps with the simple schedule. The [timing experiment](krea_switch.py) changes the words after the first one, three or five steps of O 606. [ComfyUI's advanced sampler](https://github.com/Comfy-Org/ComfyUI/blob/1d52500c4fc7e10521c0dca67363dacf8f90a913/nodes.py) retains the intermediate noisy latent. The second sampler continues at exactly the same boundary with fresh noise disabled. Both the unsplit and same-prompt split controls use seed 606. Record any cached prefix separately from the required fresh final stage. U 707 is a second prompt and seed. The direct bald prompts also test stronger negative conditioning against hair and hard shadows.

The [projection experiment](krea_seed_guide.py) is a separate conditioned test. It uses only O 606 as the source for Orla. I traced the visible eye openings, masked the hair and brows, and kept most low-frequency light out of the guide. The posed guide supplies assumed depth. The hidden scalp uses a weak texture field sampled from a small region of O 606's forehead. The second adult character uses the independently generated control front from the earlier Krea depth study. Each has a different torso, waist and hip outline on the same underlying open-hand skeleton. Nothing from either character supplies the other character's appearance.

The [pilot graphs](krea_seed_plan.py) distinguish ordinary image-to-image generation, camera conditioning with the projected frontal view, and camera conditioning with the original O 606 photo. The last two use a community Anygles adapter. No Media Lab character weights are present. All 768 × 1,152 figure tests use an opaque blue swimsuit.

## What survives a prompt change

The [O 606 control](http://127.0.0.1:5204/references/?person=orla&a=0e3479fd4bb1a2f19fd21a8ef0a46dec1f34f0d9beff3a5f5d9f5a7aa7af0476&b=c393c000267ef91857a5821222d02bfec025c026aeaa5032d0eb9892db8c486d&u=Front&v=equal&region=Face&free=1) reproduced the earlier unconditioned PNG on a new worker. Pausing and resuming the same prompt changed only 26 pixels by more than 8/255 in any RGB channel. That small change matters when comparing different wordings.

| From noise at 768 × 960 | 25-point gap to Ciara in pupil spacings | Side difference in stops |
|---|---:|---:|
| O · 606 | 0.0540 | −0.987 |
| [O with flash from the start](http://127.0.0.1:5204/references/?person=orla&a=0e3479fd4bb1a2f19fd21a8ef0a46dec1f34f0d9beff3a5f5d9f5a7aa7af0476&b=c393c000267ef91857a5821222d02bfec025c026aeaa5032d0eb9892db8c486d&u=Front&v=textf&region=Face&free=1) | 0.0538 | −0.091 |
| [Northern Irish wording after step one](http://127.0.0.1:5204/references/?person=orla&a=0e3479fd4bb1a2f19fd21a8ef0a46dec1f34f0d9beff3a5f5d9f5a7aa7af0476&b=c393c000267ef91857a5821222d02bfec025c026aeaa5032d0eb9892db8c486d&u=Front&v=firsti&region=Face&free=1) | 0.0344 | −0.207 |
| [Colour 606](http://127.0.0.1:5204/references/?person=orla&a=0e3479fd4bb1a2f19fd21a8ef0a46dec1f34f0d9beff3a5f5d9f5a7aa7af0476&b=a401e3f9e7f1f9c6cf90e8f040f7546d22c78c212896e3916a498beee1aff9c4&u=Front&v=purecolour&region=Face&free=1) | 0.0560 | −0.046 |
| [Mannequin for three steps, then the bald portrait](http://127.0.0.1:5204/references/?person=orla&a=0e3479fd4bb1a2f19fd21a8ef0a46dec1f34f0d9beff3a5f5d9f5a7aa7af0476&b=a401e3f9e7f1f9c6cf90e8f040f7546d22c78c212896e3916a498beee1aff9c4&u=Front&v=outlinedummy3&region=Face&free=1) | 0.0662 | −0.018 |

The signed difference is the median of three paired readings, including skin pigmentation. Colour 606's cheeks and forehead both measured −0.046 stops. Its temples were −0.497 apart. The eye openings at a common spacing measured 33.33 and 32.77 against 32.30 and 31.72 on the target. Widths across mouth, nose and jaw were within 1.4% on the same scale. The freckles, smile, jaw contour and age impression still differ. The low 25-point gap of [the one-step change](http://127.0.0.1:5204/references/?person=orla&a=0e3479fd4bb1a2f19fd21a8ef0a46dec1f34f0d9beff3a5f5d9f5a7aa7af0476&b=a401e3f9e7f1f9c6cf90e8f040f7546d22c78c212896e3916a498beee1aff9c4&u=Front&v=irisi1&region=Face&free=1) does not yield the same face either. The [direct baldness trials](http://127.0.0.1:5204/references/?person=orla&a=0e3479fd4bb1a2f19fd21a8ef0a46dec1f34f0d9beff3a5f5d9f5a7aa7af0476&b=039337c289b6b1e2b19fc2dccb1c4722e6f1f0758330d036d276213fc853b7fa&u=Front&v=cueb1&region=Face&free=1) kept hair. Starting with the mannequin achieved a bald crown while retaining eyebrows and lashes.

## What repeats

The two bodies used the same calibrated Open hands pose, six level cameras, two cameras underneath at −55° and two above at +55°. Both figure sequences used denoise 0.475 and projection strength 0.86. Each separate portrait used strength 1 with denoise 0.285 for Orla and 0.47 for the control. Adapters were allowed to remain in memory. All pairs had separate execution IDs, identical recorded inputs and recipes apart from filenames, and fresh final samples. These are repeated exposures on one A40. A change of hardware, seed, model or pose can change the outcome.

| Unmodified photos | Exact files on repeat | Mean silhouette overlap with own body guide | With the other guide |
|---|---:|---:|---:|
| [A body](http://127.0.0.1:5204/references/?person=orla&a=ab17f858ae6478db2b890166dad36490db4d9d93fae2da639a98ce27c17195ad&b=f3440702bb1d4332b0430b5d1273056a78822456785784999055eb0f7cd5da62&region=Fit&u=Front&v=Front) | 9/10 | 93.98% | 90.79% |
| [B body](http://127.0.0.1:5204/references/?person=orla&a=4130263344b6e8807068ff29ac5920b7f49acac844fd347a5a17d5d6aeaacf2e&b=c2da2bbc835a9bcae3052b85aa4892edc60b6630ad2a0e3dbbd183aad7c49bbd&region=Fit&u=Front&v=Front) | 10/10 | 94.98% | 92.67% |
| [A head](http://127.0.0.1:5204/references/?person=orla&a=f1f9482c477b070c18ec88f4c58a883d3998e65b3adbad59092b388eee7ec5c5&b=3a69d8463b5c048b814333a244678c29017c6cd3d94edf331ceeff1cf235474f&region=Fit&u=Front&v=Front) | 10/10 | | |
| [B head](http://127.0.0.1:5204/references/?person=orla&a=8e3fa875c76f8b79848e5d9b2bc3ef6243e6ef0dc0e3cda1c4d60deb25164c23&b=ed824ce3e803287b2b0e7ee964bd239212e6d2783e29612608e500b651946d06&region=Fit&u=Front&v=Front) | 10/10 | | |

The first body front differed by a mean absolute 0.179/255. The largest change was 28 in one channel at the neckline. 159 pixels differed by more than 8. This first graph loaded the adapter while the repeat reused the loaded adapter. The test did not isolate the cause.

[Every one of 40 body photos](http://127.0.0.1:5204/references/?person=orla&a=ab17f858ae6478db2b890166dad36490db4d9d93fae2da639a98ce27c17195ad&b=4130263344b6e8807068ff29ac5920b7f49acac844fd347a5a17d5d6aeaacf2e&region=Fit&u=Front&v=Front) was closer in silhouette to its own guide at channel spread thresholds 9, 14 and 20. At the middle threshold the intended differences between the front widths at the upper torso, waist and hips were 18, 4 and 34 px. The [unregistered measurements](krea_seed_geometry.py) were 16, 2 and 38 px on both runs. Two closely related rigs and one shared pose limit the strength of the conclusion.

Agreement between cameras is a different test. Projecting the joint ten-view silhouette hull into each view left 2.657% unsupported on A and 2.145% on B, against 0.004% for either guide. With two extra pixels of tolerance those numbers fell to 1.506% and 1.087%. A pose proxy fixes the hidden shape by construction. The correct turn is not proof of recovered anatomy.

## Why these are pose studies

The [low-denoise front](http://127.0.0.1:5204/references/?person=orla&a=0e3479fd4bb1a2f19fd21a8ef0a46dec1f34f0d9beff3a5f5d9f5a7aa7af0476&b=f8b492fe53834b6897f8eda7a46c5b674469eecc0bfb71d0236518676002d5d5&u=Front&v=faintfront&region=Face&free=1) loses local modelling around the eyes and ears. The [photographic reference test](http://127.0.0.1:5204/references/?person=orla&a=0e3479fd4bb1a2f19fd21a8ef0a46dec1f34f0d9beff3a5f5d9f5a7aa7af0476&b=f8b492fe53834b6897f8eda7a46c5b674469eecc0bfb71d0236518676002d5d5&u=Front&v=facefront&region=Face&free=1) brings back lashes and eyebrows. Even the [lower setting from below](http://127.0.0.1:5204/references/?person=orla&a=f1f9482c477b070c18ec88f4c58a883d3998e65b3adbad59092b388eee7ec5c5&b=3a69d8463b5c048b814333a244678c29017c6cd3d94edf331ceeff1cf235474f&region=Fit&u=Low+L&v=Low+L) leaves lashes on the right, and the [whole-body frame and fixed head crop](http://127.0.0.1:5204/references/?person=orla&a=ab17f858ae6478db2b890166dad36490db4d9d93fae2da639a98ce27c17195ad&b=0d01a1755e2e312f0d1d3384707a170ed633238cff75f28df3fde5a07a0784f3&region=Face&u=Front&v=Front) disagree at the mouth.

The [manual check](krea_seed_checks.py) uses the visible pupil, two canthi, nostril and mouth corner on the near side in each underside view. Blue-green marks were placed before triangulating from level images. Orange marks show predictions. Median distances were [7.88 px on the left](http://127.0.0.1:5204/references/?person=orla&a=bc56bf389f94996e714b121101f288fe67d59e2caaaff43e6eab352bfceef107&b=8d1d3adb58e25253e2acc81e47bd18840147452d01e11e337f9acd71d67d44c1&region=Fit&u=Low+L&v=Low+L) and [4.25 px on the right](http://127.0.0.1:5204/references/?person=orla&a=bc56bf389f94996e714b121101f288fe67d59e2caaaff43e6eab352bfceef107&b=8d1d3adb58e25253e2acc81e47bd18840147452d01e11e337f9acd71d67d44c1&region=Fit&u=Low+R&v=Low+R), with a maximum of 17.44 px. The inner corner is partially occluded. The 24-point automatic check on A saw errors of 1.73, 3.87 and 2.75 px at level, failed to detect the low left and missed by 15.8 px on the low right. The same side failed on the initial guide. On B the camera on the low left also failed detection. See the [control character](http://127.0.0.1:5204/references/?person=orla&a=f1f9482c477b070c18ec88f4c58a883d3998e65b3adbad59092b388eee7ec5c5&b=8e3fa875c76f8b79848e5d9b2bc3ef6243e6ef0dc0e3cda1c4d60deb25164c23&region=Fit&u=Front&v=Front).

Across the ten Orla photos, the 5th to 95th percentile span across [selected 64-pixel skin blocks](http://127.0.0.1:5204/references/?person=orla&a=bc56bf389f94996e714b121101f288fe67d59e2caaaff43e6eab352bfceef107&b=6d961fd4d4dd316bb737b3bf6793c1f501cfd81ec66e3eba566c7a51868a6715&region=Fit&u=Front&v=Front) ranged from 0.204 to 0.332 stops. These masks exclude openings and dark edges. A bright nose, mouth creases and reflected light remain. Scalp contrast after subtracting a two-pixel blur in the green channel was 1.52×, 1.99× and 1.83× the guide on the front and diagonals. The corresponding correlations were 0.041, 0.027 and 0.003. The irregular dots cannot be used as evidence for pores or surface normals.

## Cost and replay

The fifth A40 returned 44 text-only trials, 21 camera pilots and 80 repeated exposures. The provider confirmed deletion. The combined estimate through this run is $3.29434 including ephemeral disk. The [two-path study](KREA-LATENT.md) has a separate receipt. Provider billing is authoritative.

The [evidence pin](krea-seed.json) includes the four private archives under `.cache/krea83`. Preserve the exact images, plans, projection masks and histories. The following replay does not request generation or alter the approved viewer sets.

```sh
export THRUM_OFFLINE=1
.venv/bin/python proof/83-body/krea_rawpod.py closed
.venv/bin/python proof/83-body/krea_seed_export.py --focus
.venv/bin/python proof/83-body/krea_seed_proof.py --pilots
.venv/bin/python proof/83-body/krea_seed_proof.py --geometry
.venv/bin/python proof/83-body/krea_seed_checks.py
.venv/bin/python proof/83-body/krea_seed_proof.py
.venv/bin/python proof/83-body/krea_seed_pin.py
```
