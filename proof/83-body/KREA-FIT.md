# Orla • the full-length A1 design

23 December 2026 · [Selected face A1](KREA-TINT.md#selected-a-without-the-dimple) · [Open hands](POSE.md)

The user chose A1, the softer smile with the dimple sentence removed, and requested natural proportions in a close-fitting outfit. Use the same copper, emerald, freckles and smile cues. This is a new clothed design study. Do not feed the older four views into it. Keep the approved technical source unchanged.

## Result and decision

[Three relaxed proposals at 45° and in profile](../../.cache/krea83/follow/fit-choice-natural.png) · [Seat phrase against depth](../../.cache/krea83/follow/fit-words-seat.png) · [Bust projections](../../.cache/krea83/follow/fit-chest.png) · [Waist settings](../../.cache/krea83/follow/fit-waist.png)

[U3, relaxed four views](../../.cache/krea83/fitting/u3.png) · [A1, A45 and the controlled diagonal](../../.cache/krea83/follow/fit-portrait-and-design.png) · [A1 against U3](http://127.0.0.1:5204/references/?person=orla&a=0bd52eec4d4b1c9255b446a30707cb584b1847ae9d21723ae89beeb015fb4c8c&b=6b947eff67b57405fa06bff9926d4d41e19b4410c068f49351a0dc2177a03d15&u=plain&v=u3&region=Face&free=1) · [U3 against U8](http://127.0.0.1:5204/references/?person=orla&a=6b947eff67b57405fa06bff9926d4d41e19b4410c068f49351a0dc2177a03d15&b=6b947eff67b57405fa06bff9926d4d41e19b4410c068f49351a0dc2177a03d15&u=u3&v=u8&region=Fit&free=1) · [Fitting pack including the chosen face](../../.cache/krea83/Orla-A1-fit.zip)

Start with U3 for design review and the middle guide for separate cameras. A1 is the chosen face. The bun, features and expression on those small figures vary. The relaxed sheet helps judge the outfit, apparent waist, hip curve and leg balance. The open-arm camera study isolates changes in projection. Only the body design remains to be chosen at this stage. No sculpting camera, skin, normals or signed asset has been approved here.

Open [the offline comparison](../../.cache/krea83/fitting/shape-review.html). It starts at the user's requested 45°. Choose Profile for seat and bust or Front for waist. Switch between Full figure and Torso. The first three panels change just the 3D guide. The last panel holds the middle guide fixed and inserts one sentence. Each panel links to the original PNG, exact text and graph. [Portable copy with 21 originals](../../.cache/krea83/Orla-three-controls.zip) · [Garment measurements](../../.cache/krea83/fitting/three-controls.json).

| Garment reading in pixels | First | Middle | Last | Middle plus words only |
| --- | ---: | ---: | ---: | ---: |
| Rear edge in profile, smaller extends farther | 281 | 273 | 265 | 273 |
| Rear edge at 45° | 275 | 273 | 271 | 272 |
| Chest edge in profile, larger extends farther | 468 | 476 | 483 | 476 |
| Chest edge at 45° | 488 | 490 | 501 | 491 |
| Waist width from the front | 157 | 144 | 135 | 143 |
| Waist width at 45° | 136 | 131 | 120 | 131 |

Seed 707 and the camera stay fixed within each row. Coordinates use the same threshold 12 for teal edges and 14 for the central foreground width, with other thresholds in the measurements. The words-only changes moved the target by 0 to 1 pixel. The two other measured edges stayed at 476 and 450 px through the seat test, and at 273 and 450 px through the bust test. The front hip span held at 216 px through all three waist settings. The chest span moved by 7 px across the same three waist settings, so even this control affects other areas. The furthest seat introduces an extra line in the shorts, and the strongest taper flares the hem at 45°. Fingers move too. Do not infer compression, body dimensions, mass or physics from these image coordinates.

[Raw 45° wording trial](../../.cache/krea83/follow/fit-words-raw.png) · [Text-only and local wording comparisons](../../.cache/krea83/Orla-parts-707.zip). With no pose adapter, adding a seat sentence changed the leg stance and camera framing. The four images keep the historical negative prompt. On the separate four-view tests without body terms in either the base positive or negative, E0 to E1 moved the front of the top 12 pixels and shifted the shorts. E0 to E2 left the three measured edges unchanged. There is no dependable one-to-one relationship between a word and a silhouette.

[Ten-camera viewer](../../.cache/krea83/fitting/ten-review.html) · [Two seeds](../../.cache/krea83/Orla-two-seeds.zip) · [Hair and lighting failures](../../.cache/krea83/Orla-hairless-review.zip). Same-seed replay succeeded on both adults. Pose and coarse outline transfer well. Fine surface agreement, hair removal and diffuse lighting failed. See [camera results](#what-the-camera-tests-established) and [surface results](#checking-the-same-skin-across-cameras).

## Before sampling

Start at 832 × 1248 with vanilla Krea 2 Turbo scaled FP8, seed 707, the Qwen3-VL BF16 text encoder and Wan 2.1 decoder used by A1. Compare text alone with a joint drawing in the Open hands stance. Use the [public Krea 2 pose adapter](https://huggingface.co/thedeoxen/Krea-2-pose-controlnet) and its [reference workflow](https://huggingface.co/thedeoxen/Krea-2-pose-controlnet/blob/1da9762ca46e6c9e4014b309bf0147889f10982a/krea2_controlnet_pose.json) for the pose trials. Take only joint positions and finger directions from the rig. The drawing supplies no body contours, clothing or skin colour. We want to see the shapes the generator proposes. No Media Lab LoRA or fine-tuned checkpoint.

Compare a matte short unitard with a similar soft tank and shorts using the same body words. Check for waistband indentations, pulling across the chest and hips, hems cutting into the thighs, bridging across the waist, and wrinkles that could be mistaken for anatomy. Inspect hands, feet, camera angle, level pelvis and face against A1. Do not infer compression force, exact measurements or the hidden shape from clothing.

One Canadian A40 at CA-MTL-1. Price ceiling $0.590/h plus temporary disk estimated at $0.025/h. Previous ten receipts total $4.60154 of the user's $15. The initial 30-minute provider stop limited the first set to $0.3075 including setup and transfer. Start with 12 front studies, then allow up to 12 comparisons, 16 individual views and 8 detail or repeat checks. Up to 48 requests. No generation retries. Verify originals and a second copy before releasing the worker. Replay is offline.

The user asked to keep this same worker available during fitting. Each explicit half hour of review costs up to $0.3075. The controller reads the confirmed fixed expiry for ordinary jobs. It permits a separate 30-minute increase on the active worker after verifying identity, location, price, earlier closures and budget, with at least $0.30 reserved. An hour in total comes to $5.22 including earlier workers. The server keeps an absolute stop even between comparisons. A pre-existing worker is required for review time.

## Revised shape brief

The user wants a more pronounced hourglass for physics work, with a much smaller waist, larger bust and seat, and long strong legs. Keep the selected face and the same opaque one-piece. The H group tests three body descriptions in front and profile. H2 to H3 changes only the lower-body joints. Move the hips up 3% of image height and the knees half as far. H5 and H6 reduce the pose adapter from 1 to 0.78. Compare the photographed contour and ankles against the baseline. The guides do not guarantee that the produced pose changed.

H1 and H2 reduced the projected bust and hip spans along with the waist. The eight V trials restore 03's word order, include the original unsimplified shape and test guidance 1.55 against a contrasting description. The initial 48 trial plan becomes a maximum of 60 on the same worker to include this revision and check the other views. At 16 to 32 seconds apiece the eight extra comparisons require about 2–5 minutes, at most $0.06 within the active lease. No extra worker or change to the stop.

## Three-quarter review

The user switched the review to 45°. D1 and D3 use the left and right orthographic Open hands projection at 45°. D2 and D4 use a perspective projection at the same yaw. D5 to D8 vary pose strength and build. The nearest foot still points towards the camera in the first four, making those unreliable for judging the hips. The Q group tests the same yaw with a narrower stance, greater near to far floor offset, and shorter prompts. Compare proportions at the same viewing angle. No calibrated angle can be inferred from the prompt alone.

The prior C trials predate the change of view. They retarget the width of parts of the still noisy sample before Krea finishes. They are distinct from prompt-only or skeleton-only renders. Store each trial with its exact graph and guide. For the new diagonal request allow up to 24 extra trials on the same worker, up to 84 altogether. Estimated up to $0.14 for the additional 6–13 minutes on the same paid clock. No extra allocation.

## Three body references

The three new clipboard copies are 1024 × 1536. Only colour space and dimensions survived in EXIF. The local copies contain no ComfyUI text chunks. Use the first as a guide to the waist and thigh balance, the second for the curve from back to seat and the third for the resting bust and relaxed lower abdomen. The head design is still A1. No photographs are sent to the worker.

R1 and R2 open both arms a little further so the nearer hand no longer cuts into the hip contour. Keep that guide. Compare the earlier wording with a new description informed by Ciara's [clothed template](https://github.com/ryannel/media-lab/blob/e7d006f8693d1c4ff3f399f59c155e5f07781137/characters/ciara/recipes/clothed-02.json) at seed 707, replacing the flat stomach cue with a relaxed lower abdomen. B1 tests the description and pose alone. B2 keeps R1's shape controls for comparison. B3 to B8 vary the fall of the bust and abdominal contour while keeping the arms and feet clear. Allow up to 16 new tests on this worker, 100 in all. At 7 to 17 seconds each this adds about $0.02–0.05 of active time within the same lease.

## Natural stance and four views

The user wants an easier pose for judging the design. Compare a 45° single and one wide four-view generation from text, then test the effect of relaxed joint drawings. Use the same outfit and body wording within each comparison. Check orientation and visible anatomy before comparing proportions. Start with up to 16 tests including repeats, bringing the limit to 116. About 4–9 minutes ($0.04–0.10) on the same worker within the confirmed stop. Store the sheet as a sheet, never as four independent observations.

## Ciara framing

Discard N6 at the user's request. Stop using local shape adjustments for this design. The first 116 jobs include an earlier W5/W6 experiment of that type. Go back to the full prompt sequences. Use [C11](https://github.com/ryannel/media-lab/blob/e7d006f8693d1c4ff3f399f59c155e5f07781137/characters/ciara/recipes/clothed-02.p10.json) for the angle and [C16](https://github.com/ryannel/media-lab/blob/e7d006f8693d1c4ff3f399f59c155e5f07781137/characters/ciara/recipes/clothed-02.p13.json) for the bun and smile. Keep seed 707, CFG 1.5, actual negative prompt and the 4:7 aspect ratio. Read the local hash-checked source data in lead, variant text, tail order. Adapt hair and face colours, room and wardrobe. Sample on vanilla Turbo. Allow up to 16 additional comparisons on the same worker (132 total), about $0.05–0.11 of active time within the lease.

The [historical loader](https://github.com/ryannel/media-lab/blob/e7d006f8693d1c4ff3f399f59c155e5f07781137/scripts/bodysweep.py#L38-L80) selects a different default checkpoint for these particular files. Neither this run nor the archive uses that checkpoint. The original C11 and C16 prompt text with negatives and the 16 stock-Turbo comparisons are in [Orla-Ciara-45.zip](../../.cache/krea83/Orla-Ciara-45.zip). Recheck locally with `THRUM_OFFLINE=1 .venv/bin/python proof/83-body/krea_fit_pack.py --ciara`.

The W1 and W2 text-only sheets gave four figures. W3 and W4 used a four-figure joint drawing at 1792 × 1024 and both produced **five**, with elevated heels. The adapter limits the reference latent to 1024² pixels. At 1344 × 768 the X1 to X4 trials all gave four. This is a useful design layout. Count alone says nothing about angle accuracy or identity. In X4 the bun and hairline drifted and her back filled in the gap between the top and shorts. Check all three teal thresholds with `THRUM_OFFLINE=1 .venv/bin/python proof/83-body/krea_fit_sheet.py --teal w1 w2 w3 w4 x1 x2 x3 x4`.

[M1 and L3](http://127.0.0.1:5204/references/?person=orla&a=308a7a8a497349154f1970cbcd92fd16f07afd94250bf7ca1a538f2f0a261322&b=308a7a8a497349154f1970cbcd92fd16f07afd94250bf7ca1a538f2f0a261322&u=m1&v=l3&region=Fit&free=1) bracket much of the requested difference in build. M1 to M4 test only the first sentence against one another, as do J1 to J4. Compare the leading descriptions in different intervals of the eight steps and check the best build on a sheet. No latent region changes. Up to 16 more tests (148 total), about $0.07–0.11 of active time. The same worker now has an absolute stop after 90 minutes, $5.524 including previous receipts through that stop.

## One feature at a time

K1 to K4 add one phrase about the seat, bust, thighs or waist to the same J1 opening. F0 to F3 remove the tall cue. Y1 and Y3 each use four views in natural stance. For a separate local test use ComfyUI's built-in masked text conditioning to add the Y1 description only for the seat (U1), only for the bust (U2), or both (U3) to Y3. U4 tries the stronger M2 description in both areas. No reference photo or resizing in these graphs. The final image can still differ beyond the mask because the model sees the full sample at the next step. Allow 16 additional comparisons for the feature request (164 total), about $0.07–0.12 within the existing stop.

The A0 to A3b singles drop the build paragraph. E0 to E3 repeat this test on a four-view sheet without any body terms in the negative prompt. E4 to E7 add waist, legs, arms or all three to E3. At threshold 12 the profile's forward top edge and rear shorts edge sit at x = 575 and 418 for both E0 and E2. E3 to E4 moves these by at most one pixel. E6's arm cue moves them by 24 and 8 pixels, changing both features. These are unregistered image positions, subject to stance, camera, garment and scale. The instructions are coupled. [29 comparisons, prompts and graphs](../../.cache/krea83/Orla-parts-707.zip) can be checked with `THRUM_OFFLINE=1 .venv/bin/python proof/83-body/krea_fit_pack.py --parts`.

U3 is the best balance so far. The [profile viewer](http://127.0.0.1:5204/references/?person=orla&a=6b816051423fd3e797eafa24814443ce81f4496061a258a4526d3b05bea5d24f&b=6b816051423fd3e797eafa24814443ce81f4496061a258a4526d3b05bea5d24f&u=u3&v=y3&region=Torso&free=1) compares U3 against the base Y3. Try tighter masks, separate body-part descriptions and independent repeat samples with another adult design. Up to 16 further low-resolution comparisons (180 total) to test whether changes stay local and transfer, roughly $0.06–0.13 of active time within the same paid session. Keep all originals for review. These are design proposals, with no technical-capture approval.

I1 and I2 use smaller masks than U3 and U4. I3 leaves the first of eight steps alone. I4 uses the explicit feature phrase inside the smaller regions. U5 through U8 give the upper and lower areas their own text. U5 inserts five words into the lower region only. Check it against U0, one additional control with both texts equal to U3 but the same graph as U5 (181 total, up to $0.01 extra active time). Also compare the effect of using the A1 portrait face and expression sentences on a single 45° photo, keeping the bun and clothing. U45 and A45 are two independent proposals at 768 × 1344.

## Repeat and angle tests

The [four-view archive](../../.cache/krea83/Orla-four-view-check.zip) contains 15 samples. Recheck with `THRUM_OFFLINE=1 .venv/bin/python proof/83-body/krea_fit_repeat.py`. Each subject repeated exactly at seed 707 without a sampler cache hit. Changing only the seed to 708 retained the four views in order for both, with visibly different features, floor and positioning. Mean absolute RGB differences on 0–255 were 17.03 for U3 and 26.47 for the anonymous second adult. These are whole-image results on one warm A40. This test covers a four-view layout. It cannot establish multi-camera consistency or exact identity.

Try four independent 768 × 1152 samples with a relaxed stance, natural arms and the public pose adapter. Compare the 45° level, profile and two steep views with their intended projections. The camera axes come from the prior Tilted 10 plan. The first shot does not condition subsequent shots. No surface, portrait or old photograph is an input. Test the difficult angles before spending on full repeats. Allow up to 12 pilot shots (193 total, up to $0.09 active time). The same worker now has a fixed stop at 19:49:03 UTC, $5.83135 cumulative estimate through that stop. Do not promote pilots to technical inputs.

The four CA shots use projected joints and CP uses the same text without them. The 55° low shot raised a foot. The overhead shot misplaced an arm. Glass 1–3 specify a transparent floor and compare joint strength 1, no guide and strength 0.7. Glass 4 changes the overhead description. All four failed. Test the same relaxed mannequin and camera with [Patil's depth adapter](https://huggingface.co/Patil/Krea-2-depth-controlnet/tree/21889413aa7282a6e78bd510247cceccad034b24) on this same machine (four additional images, 197 total, about $0.02–0.04 active time). Only synthetic joint and range drawings are sent to the worker. The depth test supplies a silhouette as well as a pose. It is unsuitable for discovering a new body shape.

The depth pilot addressed both steep camera failures. On the upward diagonal the two soles are visible. On the high diagonal the near arm stays beside the torso. Hands, shadow and distant feet need review at actual size. The stock guide also substantially narrowed the torso. Try four more exposures of a second mannequin with more projection at chest and seat and slightly wider hips. Its form is proposed in three dimensions on the rig before camera projection. It is independent of the Krea photographs and cannot measure the hidden anatomy. Render no photographic input into either guide.

If these pass visual inspection as a pose test, use the fuller rig for Orla's working design and the stock rig for a different adult. Freeze both complete recipes before the first turn. Two separate passes per person across ten independently submitted views at 768 × 1152, seed 707, standard Turbo, 8 Euler steps and guidance 1.5. No pilot counts as a repeat. These 44 additional exposures (241 total) at approximately 20–25 seconds each add $0.15–0.19 of active time within the same maximum. Repeatability covers one machine and a warm model. Use optical checks for pose, repeat checks for reproducibility and visual review for identity. Do not equate any of these with the other two.

The fuller form revealed a blurred hand against the shorts and an extra face in the low right view. The arm is physically clear of the hip. The problem is overlap in projection. Move from shoulder adjustment −30° and elbow adjustment −37° to −18° and −40° for both designs. DTfree keeps a short prompt on the low diagonals. It produced an extra limb on the right. DTsteep restores the initial camera text with depth strength 1.15 for both designs and both diagonals. These two additional four-shot checks cost about $0.03 of active time (249 total including the proposed turns).

**Freeze for the paired runs.** Neither stronger control nor the long full-body description solved the duplicate face. Return to guidance 1.0 and the shorter studio wording. In the actual camera projection of the fuller 3D proxy, only 2,248 of 3,095 projected chin pixels remained unobstructed at 55° below horizontal. At 45° all 2,234 were visible. Keep 55° for the upper rear views, use 45° below horizontal for the two low front diagonals and keep the original six level angles. The arm adjustment reduced the overlapping projected hand area from 4,562/6,869 pixels to 376/6,836 at the front diagonal. See `visibility` in [the guide code](krea_fit_depth.py). DTS and DTG add 14 short calibration jobs before the paired tests (263 total). The resulting setting uses about 11 seconds per image, approximately $0.08 for 40 additional images. Check both separate cases. Use the same probe frames only to assess pose. Every counted sample must be fresh.

## Scalp and exposure checks

The four DTG hairless probes kept dark hair, eyebrows and shading. Try a negative prompt with the same full-length text, then shorter lighting text at two guidance settings. Test the same head in its own field of view, increasing the sampling density directly on the 3D projected model. Render the range map from the mesh at 768 × 1152, with no photograph as input. Keep the actual pose, seed and camera centre. Compare front controls at depth strengths 1.0 and 0.65. Allow six additional tests after the separate passes (269 total, about $0.03 within the same stop).



## One specific contour

For the user's single-feature test, keep the same text and seed as the ten cameras. Change only the posterior projection on the mannequin, once by −0.14 and once by +0.14 model units. Retain the camera, shoulder, front contour, lateral width, hips and feet. Compare 45° and side with the original 0.39 setting. These four tests (273 total) take approximately $0.01 of active time within the same lease. This is a geometric control experiment alongside the earlier text study. The generator can still change detail in other areas.

M1 to M4 in the lighting group (filenames dtm1 to dtm4) left dark hair. The white dome made the outfit and face flatter, with solid green eyes on the body. Try a short bald mannequin cue for the first two, three or four steps. Resume the same sample with the Ciara-derived face, ordinary light green irises, dark pupils and a hairless scalp. Keep both shirt and shorts opaque in all full-length trials. Eight additional exposures, 281 total, approximately $0.03 within the same stop.

## What the camera tests established

[Offline comparison](../../.cache/krea83/fitting/ten-review.html) · [40 original images with graphs and guides](../../.cache/krea83/Orla-two-ten-view-runs.zip) · [Compare the subjects](http://127.0.0.1:5204/references/?person=orla&a=92746013dc4eb60b7e98fe6722e43d64fcd3bd6c650b28bf4b3adf5f86f76e91&b=be53a95fba6583cace10561f5ead9a7a50c36667eeab70dc8ab089e8d74fba84&u=R+45&v=R+45&region=Fit) · [Orla from below, repeat](http://127.0.0.1:5204/references/?person=orla&a=92746013dc4eb60b7e98fe6722e43d64fcd3bd6c650b28bf4b3adf5f86f76e91&b=cf1e12a1a9047fabe00cdf4adc1f1df7f97557c401408f553102a669bd2bf35e&u=Low+R&v=Low+R&region=Fit)

Each subject has ten independently submitted full-length cameras, repeated once from noise on one warm A40. All 40 receipts are distinct. All 40 samplers executed. The controller may reuse model loaders and input encodes. The guide is the range image of a fixed synthetic body. Krea generates the face, clothing and surface. The adult transfer case uses a second body and a different description. No portrait, generated photo or custom character LoRA enters any of the 40 graphs. A1 is the intended design. These experiments never use the four rejected references.

| Subject | Byte-identical pairs | Largest RGB difference | Median guide overlap | Lowest overlap |
| --- | ---: | ---: | ---: | ---: |
| Orla proposal | 10/10 | 0 | 93.88% | 89.60% |
| Transfer adult | 10/10 | 0 | 96.08% | 94.67% |

The overlaps measure intersection over union of a coarse foreground mask with the depth silhouette, threshold 14. See the other two thresholds and the joint errors in [the measurements](../../.cache/krea83/fitting/ten-result.json). Visual review confirmed all requested directions. The hands, gaze, bun, foot contacts and proportions of the visible face change across angles. On Orla's front the eyes are only 37 px apart. A repeatable angle and outline cannot certify a stable face, surface or real photometric data. Keep the 768 × 1152 frames for camera and body review only. In both local and extracted versions the five display modes loaded all ten pairs. The shared viewer was also checked at front diagonal and from below.

Recheck with `THRUM_OFFLINE=1 .venv/bin/python proof/83-body/krea_fit_ten.py`. This checks saved graphs, original request histories, distinct sampler runs, unchanged guide hashes, all RGB values, PNG bytes, and decoded ZIP entries. The fixed archive has 146 entries and SHA-256 `73de00f136c72637c060684d1c40428a4cc2856ee60e6cb73b2a9d1dbdaf0bed`.

## Changing only the seat

[Six guide comparisons, four text controls, and measurements](../../.cache/krea83/Orla-one-feature.zip) · [Profile and diagonal](../../.cache/krea83/follow/fit-isolated.png) · [U3 and U8](http://127.0.0.1:5204/references/?person=orla&a=6b78179b1f4eb60ccd9c35050e245e986ed4956f119813204b5c24add5f57a9e&b=6b78179b1f4eb60ccd9c35050e245e986ed4956f119813204b5c24add5f57a9e&u=u3&v=u8&region=Fit&free=1)

At threshold 12, U0 → U5 adds “and a big round butt” to the seat mask only. In the sheet profile, the rear of the shorts changed from x = 429 to 428, the front from 548 to 540 and the front of the top from 560 to 552. U0 and U3 have the same edges at that threshold. In the separate profile tests the identical body prompt, camera and seed with guide offsets 0.25, 0.39 and 0.53 gave rear x = 281, 273, 265. Front of top and shorts stayed at 476 and 450 respectively. At 45° the rear values were 275, 273, 271 with a one-pixel difference at most at the front. Each series has a different canvas. These are image coordinates, never body measurements. Compare the three thresholds. The furthest projection introduced a second line in the shorts. Hand shape and finger contacts still moved. Prefer U3 for design and the middle guide for control, subject to review.

Recheck with `THRUM_OFFLINE=1 .venv/bin/python proof/83-body/krea_fit_contours.py`. See [the edge screen](krea_fit_contours.py). The single-camera measurements remove isolated colour noise by rejecting horizontal runs shorter than nine pixels. These edge readings are only for the specified outfit and framing.

## Changing the noise seed

The existing Canadian worker's confirmed absolute stop is now 20:19:03 UTC, $6.13885 total estimated through the stop including the previous ten receipts. Change only the seed from 707 to 708, once on all ten cameras for each adult, in the same RING order and on the same worker. These 20 photographs bring the total to 301, about $0.04 active cost within that maximum. Recheck all guide inputs and both output sets. Keep this stress test separate from the same-seed repeats. Neither is a held-out test.

## Flat colour controls

In the two-step mannequin test a hairline returned. At three and four steps the front faded into the background. At three steps on the front diagonal the scalp was exposed but the brows remained. In the full figure the two-stage prompt still produced short dark hair. A separate experiment uses a synthetic colour guide with analytic skin, irises, lips, mouth, nose, clothing, and a continuous 3D distribution of freckles. It uses no photograph. Calculate both colour and range from the same 3D model on the same rays. Move the close camera to eye height for a level portrait. Encode the coloured guide with Wan 2.1, then denoise with vanilla Turbo and the depth adapter. This is a separate constraint test, excluded from raw prompt results and the paired runs. One probe followed by up to seven variations on success. Limit 309 jobs, about $0.02 more active time within the same stop.

[Seed test originals and audit](../../.cache/krea83/Orla-two-seeds.zip) · [Front close-ups](../../.cache/krea83/follow/fit-seed-faces.png) · [Changing the seed at 45° and from below](../../.cache/krea83/follow/fit-seed-test.png)

The 708 check used twenty more separate samplers. All angles were visually recognisable. Median overlap of 707 with 708, at the same camera and colour threshold 14, was 97.27% on Orla and 97.93% on the other adult. Worst overlap was 96.32% and 97.10%. The front photos changed by 0.0167 and 0.0374 pupil spacings respectively on 25 levelled landmark distances. Each front only has about 38 pixels between the eyes, so those are small changes near measurement precision. The gaze moves, hands change shape and a wrist accessory appears on a diagonal at 708. Keep seed and angle fixed for comparisons. The [full measurements](../../.cache/krea83/fitting/two-seeds.json) also include both guide comparisons, the other thresholds, camera links and RGB differences. Replay with `THRUM_OFFLINE=1 .venv/bin/python proof/83-body/krea_fit_noise.py`.

P1 to P4 cleared the scalp on the first head guide. P3 improved skin detail at 0.62, but P8 put dark brows back in the upward view. P5 to P7 left dark hair in the full-length frame. P3's mouth is about 0.72 eye spacings wide against A1 at 0.83. For eight more probes increase the width of the mouth marking in the synthetic model, add more visible pigment and a finer texture field in object space and a little fill on the neck. Compare two text endings, the same denoise amounts, a lighter guide and a low full-length setting. Limit 317 images. About $0.02 more active time within the same maximum.

The added pigment increased fine marks but often triggered scalp hair and eyebrows. The depth adapter remains [Patil's guide](https://huggingface.co/Patil/Krea-2-depth-controlnet). Apply [ComfyUI differential diffusion](https://github.com/Comfy-Org/ComfyUI/blob/1d52500c4fc7e10521c0dca67363dacf8f90a913/comfy_extras/nodes_differential_diffusion.py) to eight more tests, rendering a denoise mask from the scalp, eyelids and brow areas of the 3D model before Krea sees it. Check whether reducing the number of active steps on the scalp prevents hair without leaving a hard boundary. These eight trials (325 total) cost about $0.02 of active time within the same ceiling.

The strong mask brought the measured chin difference close to zero in W1, but the synthetic detail remained and looked like white flaking on the neck and scalp. The stronger lower body mask also damaged the eyes. Remove the fine noise from the synthetic material, soften the boundaries and increase the sampling budget of protected areas. Compare in three directions, eight more shots at about $0.02 of active time within the same ceiling (333 total).

For the selected face compare the exact feature and lip sentences of A1 with A1's final detail cue, keeping the camera description, outfit and light from the technical trial. Remove hair, brow, lash, pearl and side-light language. Test the neutral negative against a specific negative for hair and shading, then front diagonal and lower poses. Eight more tests with the synthetic model (341 total), about $0.02–0.03 within the same ceiling.

The mouth width in O2 was close but unfilled lids and large colour discontinuities rule it out. Keep the two A1 text variants and remove all regional sampling restrictions. Test even denoising with an explicit negative for stubble, eyebrows and deep shadow. Eight trials at about $0.03 in the current lease, 349 total.

Repeat the separate seat test on two other requested features. Change chest projection only for the profile and diagonal, then waist width only for front and diagonal. Hold every prompt, seed and camera parameter fixed against the A run. Eight new views for about $0.02 in the existing block, 357 total.

The A1 language with no mask raised hair or left guide colour on the neck and temples. Test one continuous field across the projected head and surrounding margin instead of separate schedules at the eyes. Two strengths at 45° and from below, with two more K1 close views of the same angles. Six samples at about $0.02 in the same block, 363 total.

Measure transfer of the K1 head treatment over the remaining seven cameras. Reuse the three exact pilots K1, HD5 and HD6 in this diagnostic series. No new front or repeat charge. Seven new 768 × 1152 frames cost roughly $0.02 in the current block, 370 total. Keep these out of the signed source.

Isolate the wording from the guide change by inserting one short sentence into the same adult A0 prompt for the same two angles as each control. Hold the original middle depth map, seed and all graph parameters fixed. Six more comparisons at about $0.02 active time in the existing block, 376 total.

HD1 and HD3 cleared the scalp from the front diagonal and from below but noticeably suppressed the ear at 45°. HD2 and HD4 brought back dark hair. Complete the other eight angles with the HD1 settings as a diagnostic only, retaining those exact two pilots as part of the ten. About $0.02 active time on the same worker, 384 images total.

## Checking the same skin across cameras

[Compare head and full figure at 45°](http://127.0.0.1:5204/references/?person=orla&a=7e6a1894e10bb065c878e7cab525669189846591d9c9baa6575f17d48abd5834&b=b1ecbdffb9792b83af8c98cb11e8ffdf96eabc4ab9bf223d3457e901908b92a6&u=R+45&v=R+45&region=Fit) · [The same pair from below](http://127.0.0.1:5204/references/?person=orla&a=7e6a1894e10bb065c878e7cab525669189846591d9c9baa6575f17d48abd5834&b=b1ecbdffb9792b83af8c98cb11e8ffdf96eabc4ab9bf223d3457e901908b92a6&u=Low+R&v=Low+R&region=Fit) · [20 original diagnostics](../../.cache/krea83/Orla-hairless-review.zip) · [Head-on light check](../../.cache/krea83/fitting/hairless-review.light) · [Projected samples](../../.cache/krea83/fitting/projected-marks.json)

The two ten-view diagnostic columns use independent Krea samples, both with procedurally coloured and depth-rendered geometry. The ten heads came from the DTK1 setup, which uses 0.52 denoise and a 0.9 depth adapter. The ten full figures used 0.62 denoise with one soft mask calculated across the projected head. The rig and directions match but the framing, material cue, garment description and denoising instructions differ. The full figure is not a pasted close-up.

DTK1 preserves the eyelid fold and removes the visible brow from the front. Its outer lashes, narrower mouth and chin shade remain. The mouth measures 0.706 pupil spacings, compared with 0.832 in A1. The darkest sampled chin area sits 0.431 stops below the cheek reference. Nearly matching neck and cheek brightness with DTW1 produced a visibly flaky surface. Some masks lost part of the ear or eyelid. At full length, the newer continuous mask suppresses scalp hair at the expense of ear definition and introduces a painted appearance and spots. The two low close-ups grow hair again. The high views change the freckle coverage. The side and diagonal close views restore eyebrows and the full-length frames have floor shadows. Reject these for skin, geometry detail and normals.

The [surface test](krea_fit_points.py) carries each first-camera triangle and its barycentric weights into the second camera using the same projected vertices as the analytic colour shader. A point has to face both cameras with a dot product above 0.48 and agree with the second depth within 0.006 rig units. Exclude an eight-pixel perimeter and patches smaller than 600 pixels. Use the same named anatomical regions and filters as the [earlier test](krea_turn_detail.py), on the present geometry and masks. The 56 supported patches come from 13 overlapping pairs of head views. Each contributes once to the median. These are repeated regions on a single subject.

| Median Pearson correlation | Synthetic colour supplied to Krea | Krea result |
| --- | ---: | ---: |
| Fine, difference of Gaussian blurs with sigma 0.95 and 2.85 px | 0.99477 | 0.00859 |
| Fine, best single shift within ±4 px on each axis | 0.99477 | 0.06092 |
| Coarser, sigma 2 and 6 px | 0.99919 | 0.02853 |

Both forehead comparisons used 23,942 samples each. The two Krea scores were −0.00569 and 0.00911. The upper views shared 79,026 crown pixels, scoring −0.02457. The analytic input gives a positive control for correspondence. Shape errors, different shadows, regenerated skin and changes to hair can all reduce the output score. This test cannot separate those causes. It demonstrates that a common guide and exact same-seed repeats are insufficient for recovering a single pore or freckle field across cameras.

## Offline replay and cost

The [pinned fitting record](krea-fit.json) points to the local viewer and the two verified archives. Keep private captures under the ignored `.cache/krea83` directory. Back up that directory separately before moving the study. A missing original requires its recorded bytes. None of the following commands starts a worker.

```sh
export THRUM_OFFLINE=1
.venv/bin/python proof/83-body/krea_fit.py closed
.venv/bin/python proof/83-body/krea_fit_pack.py
.venv/bin/python proof/83-body/krea_fit_shape.py
.venv/bin/python proof/83-body/krea_fit_ten.py
.venv/bin/python proof/83-body/krea_fit_noise.py
.venv/bin/python proof/83-body/krea_fit_light.py
.venv/bin/python proof/83-body/krea_fit_previews.py
.venv/bin/python -m unittest tests/test_krea_body.py tests/test_reference_study.py
```

The worker ran in Canada from 17:49:04 to 20:13:03 UTC on 23 December 2026. The controller verified the second local copy before terminating it, then confirmed deletion. At $0.615/h including estimated temporary disk the additional cost was $1.47594. The cumulative estimate is $6.07748 under the $15 ceiling. All 384 final samplers executed. The full audit ZIP has 1,300 entries. The [smaller fitting pack](../../.cache/krea83/Orla-A1-fit.zip) has 33 proposals and comparisons plus the selected A1 portrait, the archived Ciara C11 and C16 prompt text, an offline viewer, the API graphs, input guides and receipts. See [the review guide](KREA-FIT-README.md).

The local and extracted feature pages both passed all 12 combinations of feature, view and zoom. Each displayed four 768 × 1152 originals and linked to their graphs and text. The narrow layout fit a 390 px window. The shared viewer was inspected at the U3 and U8 sheets, the A1 face comparison, the controlled diagonal, and two views of the failed hairless test. The two focused Python suites passed 143 tests. The optional preview script reproduced all twelve comparison panels pixel for pixel on this Mac. Caption fonts can differ between machines. Source image checks use the original bytes.
