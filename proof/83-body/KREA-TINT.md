# Orla • refining 5B at seed 707

23 December 2026 · [Original 5B and selection](KREA-FILL.md). The user selected this face for redder hair, greener eyes and slightly fuller lips. Work on the low-resolution casting portrait only. No signed asset changes.

[Latest comparison · A, A1 and A2](#selected-a-without-the-dimple)

## Plan before sampling

One new Canadian A40 with a 30-minute server stop, no renewal and zero generation retries. At most $0.3075 including setup and transfer, at the same $0.590 hourly price and $0.025/h disk estimate. The seven prior receipts total $4.04268. The overall estimate through the new stop is at most $4.35018 under $15. Verify each local PNG against its receipt and another copy in the archive, then close the worker promptly.

Start with 17 independent 768 × 960 graphs. Repeat 5B, then isolate and combine the three requests. Preserve the seed, first step, camera, smile, freckles, pose, model and decoder. If needed, use up to 32 further comparisons on the same worker to separate attributes by sampling step or position within the noisy latent. Every path starts from noise and text. Upload only the scripts, graphs and weight manifest. No user photographs, decoded images, custom nodes, adapters or LoRAs enter this study.

Compare hair and eye colour, central lip height, mouth width and the original face layout alongside visible likeness and texture. Avoid interpreting warm light as red hair or lip width as fullness. Keep the raw PNGs and ComfyUI API graphs. Replay local evidence offline.

## Early results and second comparison

The fresh control reproduced the original 5B PNG byte for byte. The hair-only ginger description increased the mean hair red reading from 9.55 to 14.76. The eye-only emerald prompt increased green minus red from −9 to +39, far past the supplied Ciara portrait at +10. Replacing the spring-green language had little effect. The lip-only change lowered the estimated thickness from 39.17 to 35.37 at the same scale. The full description moved several attributes at once.

The second comparison uses 12 text-only samples at the same resolution and seed. Test four combinations of hair and iris descriptions with three lip shapes each. Keep the same timing and guidance. Allow around 140 seconds including transfer, an estimated $0.024 on the same worker. These use 12 of the planned 32 optional places. No retries.

The softly rounded wording in `moss2` increased estimated lip height to 40.66, but the eyes stayed hazel. One emerald mention on its own gave values near zero. The next 12 tests use four variations of that phrase with different companions, with and without a negative instruction about brown eyes. The final four try more explicit upper lip prompts. Allow another 140 seconds and $0.024 within the same lease and stop. All start with the unchanged 5B first step.

The last eight places compare two new prompt sequences and six regional variants. The earlier `camera3a` text produced a taller mouth than 5B at seed 707. Test the same sequence locally within the noisy sample and a second description of the upper lip. Adjust the join by one latent cell and vary the timing and strength. No prior image or image embedding is used. Allow 100 seconds and $0.018 on the existing worker. This brings the plan to 49 requests including the control. No retries.

## Follow-up during review

The user selected the eyes in the third crop (`fern0`, labelled “Emerald once”), the copper hair in `leaf0` and `leaf1`, and requested more pronounced lips. Compare 12 further samples on the same rental, allowing up to 8 extra adjustments if the contours need work. Estimate 180 seconds and $0.031 for 20 including transfer, still inside the original 30 minutes and $0.3075. No renewal or generation retries. Compare the three text schedules alone with three increasing amounts of lip height in the noisy features before the last steps. The sizes of the native output and the initial noise remain 768 × 960. No pixel edits or input photographs.

The first trials recovered much of the original lip shape and changed skin near the nose. Use the eight remaining comparisons to restrict the area to 192 × 96 around the lips. Apply four controls just before step 8 and four between step 8 and the decoder. Inspect for deformation and loss of detail. Label pre-decode geometric changes separately from the wording tests.

## What the colour tests established

[Compare 5B to Ruby](http://127.0.0.1:5204/references/?person=orla&a=a510415314676e407e04f2e0a5a041156e9ef1847df25dbfe3f5646194ca1801&b=66c4eca56bcbd8e4043bcd31ba6989beef869c82690b3735195923cf65136066&u=direct5b&v=ruby&region=Face&free=1) · [Copper prompt alone](http://127.0.0.1:5204/references/?person=orla&a=a510415314676e407e04f2e0a5a041156e9ef1847df25dbfe3f5646194ca1801&b=66c4eca56bcbd8e4043bcd31ba6989beef869c82690b3735195923cf65136066&u=direct5b&v=tulip0&region=Face&free=1) · [Selected eye wording](http://127.0.0.1:5204/references/?person=orla&a=a510415314676e407e04f2e0a5a041156e9ef1847df25dbfe3f5646194ca1801&b=66c4eca56bcbd8e4043bcd31ba6989beef869c82690b3735195923cf65136066&u=direct5b&v=fern0&region=Face&free=1) · [Lily](http://127.0.0.1:5204/references/?person=orla&a=a510415314676e407e04f2e0a5a041156e9ef1847df25dbfe3f5646194ca1801&b=66c4eca56bcbd8e4043bcd31ba6989beef869c82690b3735195923cf65136066&u=direct5b&v=lily&region=Face&free=1) · [Originals, text and graphs](../../.cache/krea83/Orla-707-colour.zip)

The combined wording is “clear emerald-green irises”, “natural light green eyes” and “tousled vivid copper-red hair” in the final text. The first and last of these come from different trials. The selected `fern0` crop used one emerald mention in each of two successive texts. All 69 requests ran the final sampler. The original 5B repeated exactly. Ruby uses a narrower, taller patch of the latent after sampling, before decoding. It improved lip height from 39.17 to 42.27, but the left end of the mouth softened. Stronger versions developed an extra crease. The prompt-only `tulip0` measured 39.72. No decoded photograph was edited.

The eighth worker closed after 1,326.25 seconds on 23 December at 16:55:19 UTC. [The receipt](krea-tint.json) pins both ZIP files, including [all 69 outputs](../../.cache/krea83/Orla-707-colour-tests.zip). Both reproduced byte for byte with the network disabled. Estimated cost for this worker was $0.22657, or $4.26925 cumulative.

| 707 trial | Lip height | Upper lip | Mouth width | Green minus red | Hair a* |
|---|---:|---:|---:|---:|---:|
| 5B | 39.17 | 16.23 | 130.10 | −9 | 9.55 |
| Selected eyes · fern0 | 38.90 | 16.25 | 129.45 | +2 | 13.32 |
| Copper and emerald · tulip0 | 39.72 | 16.47 | 130.46 | +3 | 15.94 |
| Lily · before step eight | 40.96 | 17.04 | 124.44 | 0 | 15.80 |
| Ruby · before decode | 42.27 | 17.58 | 122.64 | +2 | 15.91 |

The [lip check](krea_tint_review.py) measures the outer and inner borders at three locations around the centre and excludes any gap. Match the pupil spacing to 144 pixels. The two iris readings are medians from narrow strips of a ring at radii 5–10 pixels, following [the original measurement](KREA-FILL.md#comparing-the-raw-prompts). Hair redness is the mean of three median CIELAB a* readings in the crown and two waves. Changes in framing can move those patches. Use these numbers to guide inspection. They do not measure identity or physical pigment.

To recheck the first archive from the repository root with the private cache available, run the following. Checks compare the original bytes with the request and execution records. They never rent a worker.

```sh
export THRUM_OFFLINE=1
.venv/bin/python proof/83-body/krea_tint_run.py closed
.venv/bin/python proof/83-body/krea_tint_review.py
PYTHONPATH=proof/83-body .venv/bin/python -c 'from krea_tint_pack import backup; backup()'
.venv/bin/python proof/83-body/krea_tint_pin.py
```

## First-step text control

The stronger changes above required a local shape adjustment. The user wants natural fullness with copper hair and the selected emerald wording. Test whether describing the mouth at the first step produces the same impression from text alone. The older T 707 sample measured 46.09 and used a softer smile. Change only the first step in 24 trials after one fresh `tulip0` control. Preserve the same final text, A8-derived middle text, 707 seed and 768 × 960 size in this batch. If needed, allow 24 further text comparisons. No image input, character training, local resampling, regional transfers, new seed or generation retry. One additional A40 at CA-MTL-1 with a 30-minute stop and no renewal. Up to $0.3075 including transfer and setup, for $4.57675 cumulative under $15. Collect and hash the outputs, verify the second copy and close immediately.

The first 12 wording changes moved lip height by less than one pixel. In 16 of the reserved comparisons keep the positive descriptions fixed. For the negative text, use a copy of the same subject description with thin lips or a wide, tight smile. Compare guidance on steps 2 to 5, 1 to 5, 6 to 8, and throughout. Reserve around 200 seconds including retrieval, or $0.0342 within the existing stop.

The strongest middle settings thinned the lips. The best full sequence gave about 41.6 but changed the face around the mouth. The last eight of the original 49 slots compare the complete H and T descriptions from the earlier seed 707 casting tests. Four preserve the 5B first step, four change it as well. Keep the final three steps identical to the copper control. Allow 120 seconds or $0.0205 within the current stop. All eight use plain text and one continuous schedule.

The user found that the lips barely changed. On the same worker allow a further 20 tests with five explicit, deliberately exaggerated mouth descriptions. Lead the final prompt with the mouth shape, reduce the smile to the corners and vary whether that cue also appears in the first two texts. Retain the exact selected iris and copper phrases. Include a deliberately exaggerated cosmetic description as a stress test. Allow 300 seconds, about $0.0513 within the same hard stop. No generation retries, timing extension, local shape control, adapter or image input.

The first four strong endings alone changed lip colour more than height. For the last 12, remove the smile for two or three text stages and test the extreme cues over a longer interval. Include a single-description control. Anticipate up to 190 seconds ($0.0325) on the same worker. These expression tests may shift the face or only mimic more volume. No retries or extension.

## Lips and expression

[Full portraits](../../.cache/krea83/follow/orla-707-mouths.png) · [Aligned with Ciara](../../.cache/krea83/follow/orla-707-aligned.png) · [Originals and prompts](../../.cache/krea83/Orla-707-smile.zip) · [All 81 trials](../../.cache/krea83/Orla-707-smile-tests.zip) · [Measurements](../../.cache/krea83/smile/shape.csv)

The strongest adjectives on their own made almost no practical difference at portrait size. Keep the 5B wording on step one. Lead steps 2–5 and 6–8 with “Exceptionally large, prominent natural lips with a deep Cupid's bow. Her thick upper lip has a sharply defined raised contour and rests on her equally thick bottom lip. She has a relaxed neutral expression.” Remove the smile from those steps. At 1, 1 and 1.55 guidance this gives B. A leaves a hint of a smile at the corners and is closer to Ciara in expression. C tested an exaggerated cosmetic description and changed her cheeks and chin. Using just the final wording for the full run changed the person and framing.

| 707 trial | Upper | Lower | Total | Width | Height / width |
|---|---:|---:|---:|---:|---:|
| Original 5B | 16.23 | 22.94 | 39.17 | 130.10 | 0.301 |
| [Copper control](http://127.0.0.1:5204/references/?person=orla&a=a510415314676e407e04f2e0a5a041156e9ef1847df25dbfe3f5646194ca1801&b=1fa16bed579b7187ecc3ec491abfefebca75d42a9d39385a4f0f00b7bc030733&u=direct5b&v=control&region=Face&free=1) | 16.47 | 23.25 | 39.72 | 130.46 | 0.305 |
| [A · softer smile, firstbold5](http://127.0.0.1:5204/references/?person=orla&a=a510415314676e407e04f2e0a5a041156e9ef1847df25dbfe3f5646194ca1801&b=1fa16bed579b7187ecc3ec491abfefebca75d42a9d39385a4f0f00b7bc030733&u=direct5b&v=firstbold5&region=Face&free=1) | 17.22 | 23.56 | 40.78 | 122.30 | 0.333 |
| [B · relaxed, fixedlip4](http://127.0.0.1:5204/references/?person=orla&a=a510415314676e407e04f2e0a5a041156e9ef1847df25dbfe3f5646194ca1801&b=1fa16bed579b7187ecc3ec491abfefebca75d42a9d39385a4f0f00b7bc030733&u=direct5b&v=fixedlip4&region=Face&free=1) | 18.93 | 24.09 | 43.02 | 111.18 | 0.387 |
| [C · strongest, fixedlip2](http://127.0.0.1:5204/references/?person=orla&a=a510415314676e407e04f2e0a5a041156e9ef1847df25dbfe3f5646194ca1801&b=1fa16bed579b7187ecc3ec491abfefebca75d42a9d39385a4f0f00b7bc030733&u=direct5b&v=fixedlip2&region=Face&free=1) | 19.37 | 24.43 | 43.79 | 111.00 | 0.395 |
| [Second smile, bothbold5](http://127.0.0.1:5204/references/?person=orla&a=a510415314676e407e04f2e0a5a041156e9ef1847df25dbfe3f5646194ca1801&b=1fa16bed579b7187ecc3ec491abfefebca75d42a9d39385a4f0f00b7bc030733&u=direct5b&v=bothbold5&region=Face&free=1) | 17.34 | 23.53 | 40.87 | 120.43 | 0.339 |

B’s central upper lip was 17% higher than 5B's at matched pupil spacing. Total height was up 10%, mouth width down 15%. A change of expression can change all three. This does not isolate a difference in anatomy. The five viewer comparisons loaded in the local browser. All 81 final samplers ran, without image input, geometric controls or LoRAs. The control reproduced the copper sample exactly. The two ZIPs reproduced byte for byte offline. [Worker nine](krea-smile.json) was deleted at 17:25:41 UTC after 1,562.48 seconds at an estimated $0.26692, cumulative $4.53617. All pairs are for low-resolution casting review. Leave the signed design, cameras and maps alone.

```sh
export THRUM_OFFLINE=1
.venv/bin/python proof/83-body/krea_smile.py closed
.venv/bin/python proof/83-body/krea_smile_review.py --measure
.venv/bin/python proof/83-body/krea_smile_review.py --backup
.venv/bin/python proof/83-body/krea_smile_review.py
.venv/bin/python -m unittest tests/test_krea_body.py tests/test_reference_study.py
```

## Varying the noise near the mouth

The smiling variants still show little change. Test the same text and seed with small changes to the first noisy sample. Change a 144 × 80 window centred at (376, 528) using 24 other locations in the same 707 field after step one. Run steps 2–8 on the complete frame. Use a fresh A control and 24 comparisons. Depending on these results, allow one B control with the same 24 changes and up to 16 checks of mask size or strength. Only standard nodes, one decode and no reference inputs. This is a separate sampling test. Identify it as such when showing results. Check upper and lower height separately, smile, expression, width, the rest of the face, copper and iris colour, and visible discontinuities.

One Canadian A40 for up to 30 minutes at $0.59/h plus $0.025/h disk, including all setup and transfer. Estimated ceiling $0.3075 for worker ten and $4.84367 overall. Limit 66 requests. No retries or extension. Verify both copies offline and close promptly.

**Superseded before submission.** The user selected A in the above comparison and asked for very slightly brighter eyes. No mouth variations submitted. Keep the offline draft separate. Use the same single rental to run only A and 12 minimal changes to the iris phrase in the final prompt. Allow at most 8 refinements if needed. No new spend allowance, worker or retry. Keep seed 707, the first five steps, negative prompt, camera, expression, hair, lip and skin wording fixed. Inspect the rest of the face at matched scale. Check relative iris brightness against changes in overall exposure.

Before the first submission, the user noted the deep cheek dimple on A. Replace the iris-only draft with 13 requests. Repeat A, remove just “Her left cheek dimples.”, test one eye-only change, test two cheek alternatives and try eight options for slightly brighter eyes without the dimple sentence. These edits are all on steps 6–8. Leave the eight further tests available for interactions. No increase to the plan or price.

## Selected A without the dimple

[Native face crops](../../.cache/krea83/follow/a-eye-cheek.png) · [Full portraits](../../.cache/krea83/follow/a-eye-cheek-full.png) · [Exact PNGs, prompt text and ComfyUI graphs](../../.cache/krea83/Orla-707-variation.zip) · [Measurements](../../.cache/krea83/variation/features.csv) · [All 13 originals](../../.cache/krea83/Orla-707-variation-tests.zip)

The user chose the softer smile A, `firstbold5`, from the previous test. The requested correction preserves the smile and removes the dimple wording. Keep the two variations separate for review.

- [A1 against A](http://127.0.0.1:5204/references/?person=orla&a=1fa16bed579b7187ecc3ec491abfefebca75d42a9d39385a4f0f00b7bc030733&b=0bd52eec4d4b1c9255b446a30707cb584b1847ae9d21723ae89beeb015fb4c8c&u=firstbold5&v=plain&region=Face&free=1) is `plain`. Only “Her left cheek dimples.” was removed. The deep outer groove on the viewer's left disappears and the natural crease beside the mouth remains.
- [A2 against A](http://127.0.0.1:5204/references/?person=orla&a=1fa16bed579b7187ecc3ec491abfefebca75d42a9d39385a4f0f00b7bc030733&b=0bd52eec4d4b1c9255b446a30707cb584b1847ae9d21723ae89beeb015fb4c8c&u=firstbold5&v=light03&region=Face&free=1) is `light03`. In addition to the A1 change, append “catching the light” after “fine radial fibres” in the iris description. This is the choice for slightly brighter eyes. The wording leaves the copper hair and emerald colour cues in place.
- [Eyes alone](http://127.0.0.1:5204/references/?person=orla&a=1fa16bed579b7187ecc3ec491abfefebca75d42a9d39385a4f0f00b7bc030733&b=0bd52eec4d4b1c9255b446a30707cb584b1847ae9d21723ae89beeb015fb4c8c&u=firstbold5&v=gleam&region=Face&free=1) and [the stronger green](http://127.0.0.1:5204/references/?person=orla&a=1fa16bed579b7187ecc3ec491abfefebca75d42a9d39385a4f0f00b7bc030733&b=0bd52eec4d4b1c9255b446a30707cb584b1847ae9d21723ae89beeb015fb4c8c&u=firstbold5&v=light01&region=Face&free=1) replace “clear” by “bright” in A and A1. The first retains the groove. Both push the green further than requested.

All 13 used vanilla Krea 2 Turbo scaled FP8, 768 × 960 from text and noise at seed 707. The first five Euler steps match A. Only the text for steps 6–8 changes. No reference, LoRA, regional sampling, pixel editing or upscaling. The first control ran from scratch and matched the original PNG byte for byte. The other 12 reused the common first steps. All 13 final samplers executed. A1 and A2 are independent alternatives in the last three steps. The camera, expression and identity are not mathematically locked.

| Trial | Iris lightness | Cheek lightness | Groove contrast | Upper + lower lip | Lip width |
|---|---:|---:|---:|---:|---:|
| A | 33.14 | 61.94 | 10.52 | 40.78 | 122.30 |
| A1 | 32.36 | 62.15 | 1.05 | 40.19 | 119.86 |
| A2 | 34.85 | 62.23 | 1.16 | 40.38 | 119.83 |
| Eyes alone | 36.70 | 62.27 | 10.79 | 40.16 | 121.87 |

The [offline check](krea_variation_review.py) levels the eyes at a pupil distance of 144. Iris and cheek values are medians in CIELAB L*. The groove score is the largest drop between the dark mark and the dimmer of two neighbouring samples, 10 pixels either side, after mild smoothing. The search covers only the outer cheek at x 58–86 and y 300–341 in the 360 × 450 comparison. It describes the visible mark, not physical depth. See the unaltered image before judging.

The [tenth worker receipt](krea-variation.json) records deletion at 17:38:06 UTC, 382.67 seconds at $0.615/h including temporary disk. Added $0.06537, cumulative estimate $4.60154 under $15. No retries, extensions or extra workers. Keep the earlier signed design and camera work unchanged. These low-resolution, window-lit photographs are for choosing a likeness. No shadow-free high-resolution turn has been established for this face.

```sh
export THRUM_OFFLINE=1
.venv/bin/python proof/83-body/krea_variation.py closed
.venv/bin/python proof/83-body/krea_variation_review.py --measure
.venv/bin/python proof/83-body/krea_variation_review.py --compare
.venv/bin/python proof/83-body/krea_variation_review.py --backup
.venv/bin/python proof/83-body/krea_variation_review.py
```

Both archives reproduced byte for byte with the network disabled. The five comparisons opened in the shared viewer. The two focused suites passed 117 tests.
