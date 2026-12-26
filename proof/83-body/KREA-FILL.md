# Orla • freckles and exposure compensation

23 December 2026 · [Text-only seed 707](KREA-LATENT.md) · [Body and camera controls](KREA-SEED.md)

**Start with [the six text-only portraits](../../.cache/krea83/Orla-Turbo-shortlist.zip) and [the new 707 against Ciara](http://127.0.0.1:5204/references/?person=orla&a=0e3479fd4bb1a2f19fd21a8ef0a46dec1f34f0d9beff3a5f5d9f5a7aa7af0476&b=a510415314676e407e04f2e0a5a041156e9ef1847df25dbfe3f5646194ca1801&u=Front&v=direct5b&region=Face&free=1).** For camera review open [the earlier unclipped jaw](http://127.0.0.1:5204/references/?person=orla&a=ab17f858ae6478db2b890166dad36490db4d9d93fae2da639a98ce27c17195ad&b=0621036b9979f62fac6ef44fd275a2e25de9d4904810f68cc234d306bd22b7f7&region=Fit&u=Front&v=Front) or [the view from below](http://127.0.0.1:5204/references/?person=orla&a=ab17f858ae6478db2b890166dad36490db4d9d93fae2da639a98ce27c17195ad&b=0621036b9979f62fac6ef44fd275a2e25de9d4904810f68cc234d306bd22b7f7&region=Fit&u=Low+L&v=Low+L). [The small pack](../../.cache/krea83/Orla-707-small.zip) keeps the 606 control head, the separate body and the rejected lighting change in different folders. The new 707 portrait has never been rotated in these tests. No camera set is ready for baking or approval.

## Plan before sampling

The first 707 turn reproduced a collapsed nostril and a dark rim. Test one separate, short 768 × 960 calibration on stock Turbo under the existing $15 authorization. The six closed rentals total an estimated $3.82028. At $0.590 per hour plus $0.025 for disk, a 30-minute hard stop adds at most $0.3075 including setup and transfer. Maximum combined estimate $4.12778. Zero retries. All local replay stays offline.

- Repeat the text-only 707 casting portrait on a fresh worker. Use 24 more exposures to test a final description change after step 3, 5 or 6. Four endings at two guidance settings. No images or adapter.
- Use eight settings for four camera views each. Match gain at two strengths, then vary the lighting instruction. Every guide keeps the more stable 606 nose and the 707 mouth and iris centres. Narrow the mouth region on the guide by about 5%. The background is outside the denoising mask to discourage loose hair. The three gain levels are 0, 0.65 and 1.20 times a smoothed inverse exposure field. This field comes only from the previous 606 control. All images used to construct the guides came from raw Krea text graphs.
- If the pilots warrant a turn, freeze a single setting and generate independent runs over ten cameras. Count these 20 frames separately. Those four camera angles in the pilots also occur in the repeat test. Record any small-setting failure and all cache use. Reject the pair if a sampler was cached.

All views remain private. The reference photograph is for review only. The signed character does not change.

## What changed after the first four camera settings

The initial guide kept the denoiser strictly inside the pose. This eliminated the long hairs outside the nape, but preserved a pale line and the polygon edges of the guide. On the front, the median green-channel difference 4–6 px inside the outline against a point 16 px further inward was +24 levels in the uncorrected 0.595 pilot and +45 with 65% compensation. This contrasts with −2 on the earlier 606 turn. The low-right view was flatter at denoise 0.47. On the four pilots through this check, its shared block range fell from 0.93 to 0.42 stops without compensation.

For the planned 20 exposures, keep the chosen pilot settings and change only the edge of the sampling mask. [The exterior taper](krea_fill.py) keeps the eye, lip and nostril controls, allows 6 px of full sampling outside the surface, and stops 19 px beyond it. The comparison with the pilot measures a mask change. The two ten-view passes measure repeatability. Keep the 77-image limit, zero retries, the same hard stop and the same spend ceiling.

## Casting result

[Compare the supplied Ciara with the selected 707 portrait](http://127.0.0.1:5204/references/?person=orla&a=0e3479fd4bb1a2f19fd21a8ef0a46dec1f34f0d9beff3a5f5d9f5a7aa7af0476&b=a510415314676e407e04f2e0a5a041156e9ef1847df25dbfe3f5646194ca1801&u=Front&v=direct5b&region=Face&free=1). Same 768 × 960 schedule, eight Euler steps, simple, Krea 2 Turbo scaled FP8, Qwen3-VL 4B BF16 and Wan 2.1 decode. The complete [graph builder](krea_fill_plan.py) uses a single noise draw and no reference, edit, pose adapter or character LoRA.

1. Use the Northern Irish prompt for step 1 with seed 707 and guidance 1. This establishes the framing and tilt.
2. Use [the exact archived Ciara A8 text](https://github.com/ryannel/media-lab/blob/d82a5db825b8a37c7b0fec1d92a510b990502dbb/characters/ciara/dataset/v6/manifest.json) for steps 2 to 5 with guidance 1. Resume the same noisy latent.
3. Start the final text with the freckles, then describe the face. Use guidance 1.45 with the negative prompt on steps 6 to 8. Leave added noise off. Decode once. The adjacent `direct5b.txt` supplies all three text blocks and the exact negative in order.

[The previous 707 prompt](http://127.0.0.1:5204/references/?person=orla&a=0e3479fd4bb1a2f19fd21a8ef0a46dec1f34f0d9beff3a5f5d9f5a7aa7af0476&b=a510415314676e407e04f2e0a5a041156e9ef1847df25dbfe3f5646194ca1801&u=Front&v=repeatportrait&region=Face&free=1) reproduced the same PNG on the fresh A40, SHA-256 `ce334add2018a9f329ef3655bc58ec52817f4fb0d26a4e55b2ad12e02e8e8746`. The chosen later version is a separate single exposure. Comfy reused the first step on 24 of the 25 requests and the middle segment on 21. Every final sampler ran. Keep the two claims separate.

| Portrait | Roll | 25-point gap | Dark peaks at thresholds 3 / 5 / 7 |
|---|---:|---:|---:|
| Supplied Ciara | 9.85° | 0 | 78 / 34 / 11 |
| Earlier 707 on the new worker | 10.22° | 0.0316 | 23 / 1 / 0 |
| [Freckles mentioned last after step 3](http://127.0.0.1:5204/references/?person=orla&a=0e3479fd4bb1a2f19fd21a8ef0a46dec1f34f0d9beff3a5f5d9f5a7aa7af0476&b=a510415314676e407e04f2e0a5a041156e9ef1847df25dbfe3f5646194ca1801&u=Front&v=camera3a&region=Face&free=1) | 9.87° | 0.0366 | 48 / 7 / 0 |
| [Same words, freckles first after step 3](http://127.0.0.1:5204/references/?person=orla&a=0e3479fd4bb1a2f19fd21a8ef0a46dec1f34f0d9beff3a5f5d9f5a7aa7af0476&b=a510415314676e407e04f2e0a5a041156e9ef1847df25dbfe3f5646194ca1801&u=Front&v=direct3a&region=Face&free=1) | 9.40° | 0.0306 | 71 / 42 / 11 |
| [Freckles first after step 5](http://127.0.0.1:5204/references/?person=orla&a=0e3479fd4bb1a2f19fd21a8ef0a46dec1f34f0d9beff3a5f5d9f5a7aa7af0476&b=a510415314676e407e04f2e0a5a041156e9ef1847df25dbfe3f5646194ca1801&u=Front&v=direct5a&region=Face&free=1) | 9.91° | 0.0240 | 63 / 24 / 7 |
| **Freckles first after step 5, stronger guidance** | **9.94°** | **0.0238** | **74 / 32 / 6** |
| [Freckles first after step 6, stronger guidance](http://127.0.0.1:5204/references/?person=orla&a=0e3479fd4bb1a2f19fd21a8ef0a46dec1f34f0d9beff3a5f5d9f5a7aa7af0476&b=a510415314676e407e04f2e0a5a041156e9ef1847df25dbfe3f5646194ca1801&u=Front&v=direct6b&region=Face&free=1) | 10.14° | 0.0258 | 58 / 17 / 2 |

The gap is the mean distance between 25 facial landmarks in pupil spacings, after levelling and aligning the pupils. It measures projected geometry. The [peak check](krea_fill_audit.py) matches the pupil distance to 144 px and counts isolated dark points on 6,226 pixels of forehead and cheeks. It compares two green-channel blurs with standard deviations 0.95 and 3.6 px. Local peaks exceed the indicated code-value threshold within a 5 × 5 neighbourhood. Grain and pores also count. No two freckles are assumed to correspond.

I prefer the fifth-step switch because the cheek dimple survives without the stronger smile lines of the earlier switch. The roll and speckle contrast are close. Relative to Ciara, the eyes are less green, mouth is 6.7% wider and nose is 4.9% wider after matching pupil spacing. Lighting remains directional. Keep `direct5b` as a casting candidate only. [All 25 exact photographs and workflows](../../.cache/krea83/Orla-Krea-707-text.zip) are private.

## What the camera trials tested

The face used in these trials predates the new wording. It combines the earlier 707 smile and iris centres with the bare 606 portrait, retaining the 606 nose. The cameras use an estimated shape in the [Open hands pose](POSE.md), the public [Anygles adapter](https://huggingface.co/yijunwang2/krea2-anygles), a rendered starting image and an orientation and depth guide. The camera seed is 606, with eight Euler steps, simple scheduling and guidance 1. The source encoder takes at most 512 px along the longer edge. The output is 768 × 960 per camera. No part of the turn verifies that the final freckled likeness will survive a camera move.

| Pilot, four photos each | Denoise | Gain | Front | Low L | Low R | Right |
|---|---:|---:|---:|---:|---:|---:|
| Initial | 0.595 | 0 | 0.98 | 0.91 | 0.93 | 0.68 |
| Moderate | 0.595 | 0.65 | 0.93 | 0.67 | 0.56 | 0.59 |
| Strong | 0.595 | 1.20 | 0.77 | 0.90 | 0.57 | 0.50 |
| **Lower denoise** | **0.470** | **0** | **0.76** | **0.63** | **0.42** | **0.40** |
| Moderate | 0.470 | 0.65 | 0.52 | 0.97 | 0.85 | 0.38 |
| Strong | 0.470 | 1.20 | 0.49 | 1.18 | 1.03 | 0.60 |
| White sphere prompt | 0.470 | 0.65 | 0.51 | 0.97 | 0.83 | 0.36 |
| White sphere prompt | 0.535 | 0 | 0.94 | 0.78 | 0.58 | 0.62 |

Each cell gives the 5th to 95th percentile span in stops across 64 px blocks of interior skin on the same camera. The sampling mask is shared by the eight pilots and two earlier controls for that angle. Pigment and light both contribute. The strongest setting lightens the edges of the forehead and jaw too much. The selected pilot has the smallest span on both steep views. Only the mask taper changes between that pilot and the final runs.

## Repeated camera results

The [two runs](http://127.0.0.1:5204/references/?person=orla&a=5351fbda1edd64ed461035dc04ed7fd061ad3f8834d2e382d3630f5891125591&b=bd95e2e2b673a69fe1f1c8a4c5aa1bbdb88579c1b31813cb625ee64c96d435b3&region=Fit&u=Front&v=Front) matched exactly across the ten angles. All 20 final samplers ran separately with identical per-view graphs except for the file names. The [left quarter](http://127.0.0.1:5204/references/?person=orla&a=0621036b9979f62fac6ef44fd275a2e25de9d4904810f68cc234d306bd22b7f7&b=5351fbda1edd64ed461035dc04ed7fd061ad3f8834d2e382d3630f5891125591&region=Fit&u=L+45&v=L+45) is a failure on both. The jaw disappears into the neck, there is a dark patch below the ear and broad bands cross the temple. The [crown](http://127.0.0.1:5204/references/?person=orla&a=94dc2d6ea369b3cdcd9ee090ec349733918807b9d8b877b2ac2e7448aacdba82&b=5351fbda1edd64ed461035dc04ed7fd061ad3f8834d2e382d3630f5891125591&region=Fit&u=Front&v=Front) shows a hard transition to blank skin. The [rear](http://127.0.0.1:5204/references/?person=orla&a=5351fbda1edd64ed461035dc04ed7fd061ad3f8834d2e382d3630f5891125591&b=bd95e2e2b673a69fe1f1c8a4c5aa1bbdb88579c1b31813cb625ee64c96d435b3&region=Fit&u=Rear&v=Rear) has a cut-off brown patch at the nape. The [profile](http://127.0.0.1:5204/references/?person=orla&a=0621036b9979f62fac6ef44fd275a2e25de9d4904810f68cc234d306bd22b7f7&b=5351fbda1edd64ed461035dc04ed7fd061ad3f8834d2e382d3630f5891125591&region=Fit&u=Right&v=Right) loses the most obvious loose hairs, but remains shaded. Examine the eye margins at native size. Clean lids on the front cannot establish complete removal everywhere.

| Same blocks across three turns | Bare 606 | Earlier 707 mix | Lower denoise | Fine contrast retained vs 606 |
|---|---:|---:|---:|---:|
| Front | 1.06 | 0.97 | 0.78 | 93% |
| Left quarter | 1.32 | 1.30 | 0.26 | 78% |
| Right quarter | 1.21 | 1.21 | 0.47 | 92% |
| Low L | 0.95 | 0.96 | 0.62 | 81% |
| Low R | 0.87 | 0.86 | 0.41 | 72% |
| Rear | 0.77 | 0.77 | 0.29 | 64% |

This second comparison uses a different intersection of valid pixels from the pilot table. The first three measurements are brightness spans in stops. The final column compares the standard deviation of the green channel after subtracting a two-pixel Gaussian blur. It includes grain and false edges. The worst jaw has the smallest brightness span. Choosing on brightness alone would reward lost information.

The five near-side points measured by hand on [low L](http://127.0.0.1:5204/references/?person=orla&a=5351fbda1edd64ed461035dc04ed7fd061ad3f8834d2e382d3630f5891125591&b=fe2e7aa161952b5f4d76b7e1d7b8e76780c1016f1339576981dbed143315792a&region=Fit&u=Low+L&v=Low+L) and [low R](http://127.0.0.1:5204/references/?person=orla&a=5351fbda1edd64ed461035dc04ed7fd061ad3f8834d2e382d3630f5891125591&b=fe2e7aa161952b5f4d76b7e1d7b8e76780c1016f1339576981dbed143315792a&region=Fit&u=Low+R&v=Low+R) were a median 1.94 and 2.22 px from predictions obtained using the level cameras. Near nostril errors were 1.53 and 1.95 px, down from 20.65 and 17.51 on the earlier 707 turn. The left mouth corner differed by 9.24 px. The nose also shows a second crease. Projected agreement does not authenticate the structure. Automatic detection failed on both steep cameras and returned median errors of 5.36–6.98 px on the three level views. The [cleaner bare 606 control](http://127.0.0.1:5204/references/?person=orla&a=ab17f858ae6478db2b890166dad36490db4d9d93fae2da639a98ce27c17195ad&b=0621036b9979f62fac6ef44fd275a2e25de9d4904810f68cc234d306bd22b7f7&region=Fit&u=Front&v=Front) remains preferable for pose inspection only.

### Does the same small mark stay on the head?

[Reprojection check](krea_turn_detail.py) · [Per-region readings](../../.cache/krea83/fill/turn-detail.json). The same 3D guide and original camera transforms carry a sample from one image into the next. Both cameras must see the surface, and both must have a valid skin sample on all three turns. The depth tolerance is 0.006 pose units. The normal must face both cameras with dot product above 0.48. Discard an eight-pixel boundary. Use regions with at least 600 remaining samples. Of 13 camera pairs, 11 contribute a total of 38 regions. The front to low pairs have insufficient support, so both low views use the corresponding quarter view.

The fine measurement correlates green-channel differences between Gaussian blurs with standard deviations 0.95 and 2.85 px. The coarse check uses 2 and 6 px. The translated column allows a single displacement within ±4 px on either axis for the entire region and takes the best of 81 attempts. This gives an optimistic check for small alignment errors. These are medians over the 38 regions, with equal weight per region.

| Turn | Guide, fine | Krea, fine | Krea, translated fine | Krea, coarse |
|---|---:|---:|---:|---:|
| Bare 606 | 0.821 | 0.005 | 0.070 | 0.015 |
| Earlier 707 mix | 0.808 | 0.006 | 0.071 | 0.015 |
| Lower denoise | 0.793 | 0.005 | 0.070 | 0.029 |

On the bare 606 forehead, each front-to-quarter comparison retains 20,692 pixels. The two guide correlations are 0.979 and 0.979. The two photographs return 0.006 and −0.024, or 0.087 and 0.050 after searching translations. The crown between high views gives −0.020 over 67,370 pixels. The low jaw checks give −0.031 and 0.048. Pose error, local shape, shadows, grain and new marks can all reduce agreement. This test cannot separate those causes. It rules out treating the observed fine pattern as a reliable surface signal under the tested calibration. See [the full-scale evidence](KREA-TURN.md#high-resolution-and-colour) for the separate higher-resolution experiment.

## Comparing the raw prompts

[The offline comparison](krea_cast_compare.py) covers four small text-only studies with 78, 44, 93 and 25 exposures. All 240 have separate request IDs and 237 have unique PNGs. The [CSV](../../.cache/krea83/fill/text-comparison.csv) includes measurements of the supplied Ciara portrait in the first row. The [shortlist](../../.cache/krea83/Orla-Turbo-shortlist.zip) includes the six full-size originals, their text and API graphs, the CSV and measurement notes.

| Candidate | 25-point gap | Green minus red | Dark peaks above 5 | Mouth width | Nose width |
|---|---:|---:|---:|---:|---:|
| Ciara | 0 | +10 | 34 | 203.18 | 123.66 |
| 01 · 5B 707 | 0.0238 | −9 | 32 | 216.83 | 129.69 |
| 02 · Copper 707 | 0.0467 | +7 | 2 | 203.66 | 126.07 |
| 03 · U Open 707 | 0.0440 | +3 | 11 | 195.81 | 124.58 |
| 04 · Late N 606 | 0.0524 | +3 | 27 | 204.77 | 127.31 |
| 05 · Earlier 707 | 0.0316 | +4 | 1 | 217.91 | 131.17 |
| 06 · O 606 | 0.0540 | −1 | 32 | 203.13 | 123.27 |

Compare eye colour in the actual PNGs. The table gives the median displayed green channel minus red in two rings at radii 5–10 px with pupil spacing 144 px. Restrict samples to within five rows of the eye line. The CSV also records inner and outer rings, each side and green minus blue. Light, eyelids and reflections can affect the measurements. The sign of green minus red for 5B and Ciara held across all three ring widths. Mouth and nose widths use a separate pupil spacing of 240 px. U Open uses a single prompt. Copper has greener eyes but smoother skin. Keep 5B for the smile and freckles.

## Offline replay and cost

The seventh A40 returned 25 text-only portraits, 32 pilots and both ten-angle runs. All 77 original PNGs matched the local hashes and a second copy within the two ZIP files before deletion was confirmed at 14:37:11 UTC. Elapsed time was 1,301.87 s at $0.615/h including disk, about $0.2224. Seven closed Krea rentals total an estimated **$4.04268 of $15** including setup and transfer. The invoice is authoritative. There are no scheduled runs or new image requests in replay.

Keep the private cache with the earlier experiments. [The receipt](krea-fill.json) binds the three archives for this run, including [camera inputs, controls and measurements](../../.cache/krea83/Orla-Krea-707-cameras.zip). The separate six-portrait shortlist has SHA-256 `a1ae4c027939b9c548f1cd8f64c121521086e0ba892ae3c7035afcd79c4a5ee3`. All four archives reproduced byte for byte. Run from the repository root.

```sh
export THRUM_OFFLINE=1
.venv/bin/python proof/83-body/krea_fill_run.py closed
.venv/bin/python proof/83-body/krea_fill.py
.venv/bin/python proof/83-body/krea_fill_pack.py
.venv/bin/python proof/83-body/krea_fill_pin.py
.venv/bin/python proof/83-body/krea_cast_compare.py
.venv/bin/python proof/83-body/krea_turn_detail.py
.venv/bin/python -m unittest tests/test_krea_body.py tests/test_reference_study.py
```
