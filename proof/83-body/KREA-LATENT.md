# Orla • two text prompts at a shared seed

23 December 2026 · [Two builds and ten cameras](KREA-SEED.md) · [Earlier likeness search](KREA-FRONT.md)

The three-step shop mannequin test produced a bald scalp from text. The 606 flash portrait gave better skin and expression. Can the two paths meet before Krea has finished generating the image?

## Plan

The [small graphs](krea_latent.py) use the same vanilla Turbo model, 768 × 960 pixels, 8 Euler steps and the simple schedule. A close-up and a second text description of the silhouette both start from noise. At steps three through seven, a box aligned to the eyes and mouth brings the first trajectory into the second. The feathered mask is procedural. Both branches keep their leftover noise. The last steps draw the image once without injecting fresh noise. No photograph, adapter, image embedding or VAE encoder enters the raw study. [LatentCut](https://github.com/Comfy-Org/ComfyUI/blob/1d52500c4fc7e10521c0dca67363dacf8f90a913/comfy_extras/nodes_latent.py) selects the horizontal and vertical axes by name. Krea's Wan21 tensor includes a time axis, so ordinary four-dimensional crops address the wrong axes. [Mask composition](https://github.com/Comfy-Org/ComfyUI/blob/1d52500c4fc7e10521c0dca67363dacf8f90a913/comfy_extras/nodes_mask.py) works on the last two axes.

The [bounded controller](krea_latent_run.py) verifies all five earlier closures before permission to start. Estimate through those deletions is $3.29434. One Canadian A40 with a 55-minute fixed stop at $0.59/h plus $0.025/h disk adds at most about $0.564, within the original $15. The first 45 requests cover 15 direct portraits, 10 silhouette changes, 10 spatial combinations, 6 alignment controls and 4 negative prompt controls. At most 32 more raw controls, 36 camera pilots and 20 camera checks can follow if the images warrant it. No paid retries or automatic renewal. The charged time includes setup and transfers. Release the worker as soon as the last checked originals are local.

The first low cameras showed a hard edge around the cheek and a white shape behind the neck. Before committing to the two turns, add one diagnostic of the cleaner lid test. Use 16 new exposures at four strengths on the same worker, no retries. This adds around four minutes or $0.041 including transfer. The fixed stop and $3.858 overall ceiling through that stop stay unchanged. These additional guides taper the source into a continuous field of synthetic grain fixed to the pose in three dimensions. There are no repeated patches. No synthetic grain is evidence of pores.

After matching pupil spacing, the closest 707 and 606 candidates still differed around the nose and smile. The last text control tests moving the A8 wording into the second or third part of those two prompts. Limit this to 16 new 768 × 960 generations without any input images, about $0.035 including transfer, zero retries, the same hard stop and overall budget. This control is separate from the camera runs.

The eye-only turns missed the manually located near nostrils by roughly 20 px on both low views and exposed a new cheek seam. Test one further controlled change. Carry broad colour across the head and separately limit new noise over the lips and nose. Use four matched eye-only controls and two ten-view runs, a maximum of 24 new views at about $0.055 including transfer. No retries, no new rental, no extension. The four control starts, projection masks and orientation guides must be byte-identical to their counterparts.

The A8 wording test identified a stronger candidate from seed 707. Register the new candidate independently using only its generated pixels, with measured iris openings. Compare 12 camera pilots at 768 × 960 using the photo or its projection, then two runs of ten views on one fixed setting. Limit to 32 new requests, no retries, around $0.08 including transfer within the unchanged stop. No generation follows this batch.

## Result at 768 × 960

For likeness I would start with [707 after the first step](http://127.0.0.1:5204/references/?person=orla&a=0e3479fd4bb1a2f19fd21a8ef0a46dec1f34f0d9beff3a5f5d9f5a7aa7af0476&b=22deec4c3825dc9aa98ab2932e9cc5f4ba5887a2853c60ea340ac3f6fe280e62&u=Front&v=focusoriginal707s1&region=Face&free=1). The [portrait export](krea_latent_pick.py) writes the original PNG, ComfyUI API graph and both prompts in sampling order to `.cache/krea83/Ciara-707-Orla.zip`. Start at seed 707 with the new Northern Irish description. Change to [Ciara v6 A8](https://github.com/ryannel/media-lab/blob/d82a5db825b8a37c7b0fec1d92a510b990502dbb/characters/ciara/dataset/v6/manifest.json) after one step and finish the other seven with no fresh noise. No image, image encoder or LoRA enters this portrait. This is a new recipe on stock Turbo. The supplied photo was used for comparison only throughout this experiment.

| Prompt schedule from noise | Mean 25-point gap in pupil spacings | Roll | Mouth width | Nose width |
|---|---:|---:|---:|---:|
| Supplied Ciara | 0 | 9.85° | 203.18 | 123.66 |
| 707, new description for one step then A8 | 0.0316 | 10.22° | 217.91 | 131.17 |
| 707, new description for three steps then A8 | 0.0468 | 15.67° | 207.44 | 121.63 |
| [707, dimple prompt for the middle four steps](http://127.0.0.1:5204/references/?person=orla&a=0e3479fd4bb1a2f19fd21a8ef0a46dec1f34f0d9beff3a5f5d9f5a7aa7af0476&b=22deec4c3825dc9aa98ab2932e9cc5f4ba5887a2853c60ea340ac3f6fe280e62&u=Front&v=focusblend707s5&region=Face&free=1) | 0.0365 | 17.61° | 203.28 | 123.75 |
| [606, tilt prompt for steps 2 and 3](http://127.0.0.1:5204/references/?person=orla&a=0e3479fd4bb1a2f19fd21a8ef0a46dec1f34f0d9beff3a5f5d9f5a7aa7af0476&b=22deec4c3825dc9aa98ab2932e9cc5f4ba5887a2853c60ea340ac3f6fe280e62&u=Front&v=focusblend606s3&region=Face&free=1) | 0.0357 | 4.54° | 201.38 | 124.48 |

All widths use a common pupil separation of 240. The gap measures screen geometry at matched pupils. The first 707 preserves the tilt, smile and cheek dimple. The mouth, nose and eyelid openings are wider and the freckles are much fainter. At 144 px between pupils, the source forehead and cheek samples have 3.61, 4.82 and 4.55 levels of fine intensity variation versus 1.95, 2.87 and 2.54 on 707. This includes grain. A similar portrait is insufficient to identify matching skin or physical depth.

### Posed photographs

Use [Open hands](POSE.md) with six level cameras and two each at −55° and +55°. These separate tests condition on Krea-generated sources, a projected start, an orientation and depth guide and the [community Anygles adapter](https://huggingface.co/yijunwang2/krea2-anygles). They use Qwen Image for encoding and Wan 2.1 for decoding. A camera seed of 606 and denoise 0.595 are fixed on the three pairs below. The 707 camera pilots use seed 707. No custom character weights or supplied photo enter these graphs.

The first useful bald text source, `lid63b`, takes the central eyelid region from a second prompt before the last two steps. The [first turn](http://127.0.0.1:5204/references/?person=orla&a=ad28b48fd8adfb3a9b494b5b34b6205510cbed6324d1101e5937b6939e2090bc&b=0621036b9979f62fac6ef44fd275a2e25de9d4904810f68cc234d306bd22b7f7&region=Fit&u=L+45&v=L+45) left a visible seam near the temple. Broad continuous colour on the guide improved this. A [mouth and nose mask](http://127.0.0.1:5204/references/?person=orla&a=e3f90ee9c87237e38fe6fff5e8e6f7ed1bc5f17c59631ed1779a1c1b1a2cdb81&b=0621036b9979f62fac6ef44fd275a2e25de9d4904810f68cc234d306bd22b7f7&region=Fit&u=Low+R&v=Low+R) held the main features on the 606 turn. Passing the new long-haired 707 photo straight to camera conditioning brought back hair and jewellery. Its [projection alone](http://127.0.0.1:5204/references/?person=orla&a=5a804a8c5abb580c93619b158f27c5a5c870ee7d684222d6e72f4c17d2ba1435&b=94dc2d6ea369b3cdcd9ee090ec349733918807b9d8b877b2ac2e7448aacdba82&region=Fit&u=Low+L&v=Low+L) gave waxy skin. For the [combined turn](http://127.0.0.1:5204/references/?person=orla&a=0e3479fd4bb1a2f19fd21a8ef0a46dec1f34f0d9beff3a5f5d9f5a7aa7af0476&b=94dc2d6ea369b3cdcd9ee090ec349733918807b9d8b877b2ac2e7448aacdba82&u=Front&v=Front&region=Face&free=1) the source is the bare 606 portrait. A calibrated projection takes the cheek, nose, smile and iris centres from 707. The nose also receives more noise than on the 606 control. Those two changes are confounded.

| Ten matched original PNGs per test | Exact repeats | Median low L / R error in px | Near nostril error in px | Brightness span across views in stops |
|---|---:|---:|---:|---:|
| [606, eye protection](http://127.0.0.1:5204/references/?person=orla&a=ad28b48fd8adfb3a9b494b5b34b6205510cbed6324d1101e5937b6939e2090bc&b=4f1d5b7111a6e12c6bbf3585629c473564a3777d86f7d1d50871f49075ff1ebf&region=Fit&u=Low+L&v=Low+L) | 10/10 | 4.08 / 3.13 | 20.50 / 19.52 | 0.52–1.25 |
| [606, added facial protection](http://127.0.0.1:5204/references/?person=orla&a=0621036b9979f62fac6ef44fd275a2e25de9d4904810f68cc234d306bd22b7f7&b=364d25664b8bfa44fd6b02faa89778a288f7ff033d39034eb82f975607e38a99&region=Fit&u=Low+L&v=Low+L) | 10/10 | 1.22 / 2.58 | 1.22 / 2.88 | 0.64–1.34 |
| [707 features and 606 bare lids](http://127.0.0.1:5204/references/?person=orla&a=94dc2d6ea369b3cdcd9ee090ec349733918807b9d8b877b2ac2e7448aacdba82&b=87547b9b974258d29edc27389e260cfdc96c1a76653cfec8b9e29836b888c9d5&region=Fit&u=Low+R&v=Low+R) | 10/10 | 2.12 / 2.59 | 20.65 / 17.51 | 0.66–1.29 |

For the [left](http://127.0.0.1:5204/references/?person=orla&a=94dc2d6ea369b3cdcd9ee090ec349733918807b9d8b877b2ac2e7448aacdba82&b=b782b55d750bcbe3156f5592212e9854350ba444d98a4e0156c4052416fa07a6&region=Fit&u=Low+L&v=Low+L) and [right](http://127.0.0.1:5204/references/?person=orla&a=94dc2d6ea369b3cdcd9ee090ec349733918807b9d8b877b2ac2e7448aacdba82&b=b782b55d750bcbe3156f5592212e9854350ba444d98a4e0156c4052416fa07a6&region=Fit&u=Low+R&v=Low+R) underside checks, cyan marks are hand-read and orange marks are projections from the level views. The five points per angle are the nearer pupil, both corners of that eye, the nostril centre and the mouth corner. The front nostrils on the 707 turn are particularly hard to place. The automatic 24-point check on this turn missed by 19.02 px at the median on low R and failed to locate low L. It also missed by 10.79 px on the initial low R guide. [Identical repeats](http://127.0.0.1:5204/references/?person=orla&a=94dc2d6ea369b3cdcd9ee090ec349733918807b9d8b877b2ac2e7448aacdba82&b=87547b9b974258d29edc27389e260cfdc96c1a76653cfec8b9e29836b888c9d5&region=Fit&u=Front&v=Front) demonstrate deterministic sampling at fixed controls. They repeat anatomical errors too.

The [light diagnostic](http://127.0.0.1:5204/references/?person=orla&a=94dc2d6ea369b3cdcd9ee090ec349733918807b9d8b877b2ac2e7448aacdba82&b=10f11686e9fcb51d99741bd3e75f11e8ce8c7b43d8879b48c9b1618d8bc855b0&region=Fit&u=Front&v=Front) combines pigmentation and illumination. Each span uses the 5th to 95th percentiles over eligible 64-pixel blocks within a photo. [Equalizing just these samples](http://127.0.0.1:5204/references/?person=orla&a=94dc2d6ea369b3cdcd9ee090ec349733918807b9d8b877b2ac2e7448aacdba82&b=524e6575ac97b32df2517c5740683f3dc29fcb64b4dc87d7b33052ef4019b68c&region=Fit&u=Front&v=Front) brings the 707 range down to 0.043–0.110 stops by construction. 227 eligible pixels across those ten views had a channel above display white before clipping. These maps withhold openings and borders, and cannot separate actual skin colour from cast shadow. The raw front still shows light falloff and a weak nostril. Stray hairs remain at the nape in profile. Do not bake the photos or use the dots as measured normals.

## Receipts and offline replay

The sixth A40 returned 93 text-only photographs, 68 camera pilots and 60 repeated views in 3 pairs of ten. All 221 final samplers executed. The early branch of 28 text graphs was cached. A separate 606 flash control matched the earlier worker byte for byte. The rental was confirmed deleted at 14:04:57 UTC, after 3,078.65 seconds. Estimated $0.52594 for this worker including setup, disk and transfers. Six rentals through this point total $3.82028 of $15. The provider invoice is authoritative.

The [evidence pin](krea-latent.json) binds all four exports in `.cache/krea83/`. Keep the separate image graphs, histories and guides in `trajectory/` with the earlier private archives. The portrait export is under 1 MiB. `Orla-Krea-text-latents.zip` contains 93 raw trials, `Orla-Krea-camera-latents.zip` contains all 128 posed frames and inputs, and `Orla-Krea-skin-samples.zip` contains measured fields, marks and diagnostic pixels. The 16-bit field stores zero for unknown. For other values subtract 32768 and divide by 8192 for stops relative to −1.152 log2 linear sRGB luminance.

```sh
export THRUM_OFFLINE=1
.venv/bin/python proof/83-body/krea_latent_run.py closed
.venv/bin/python proof/83-body/krea_latent_review.py --pack
.venv/bin/python proof/83-body/krea_latent_pick.py
.venv/bin/python proof/83-body/krea_flash_proof.py --guides
.venv/bin/python proof/83-body/krea_flash_checks.py
.venv/bin/python proof/83-body/krea_latent_pin.py
```

All four ZIP checksums matched on local replay. These are private studies. The signed character, production inputs and holdouts are unchanged.
