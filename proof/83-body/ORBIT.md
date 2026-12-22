# Orla’s ten cameras

The user selected the coverage in [Single](http://127.0.0.1:5204/references/?person=orla&a=61890a0c8f73df13d0e00524f5774bad1937c4856f4cee8e0462fca4b54f04b6&b=61890a0c8f73df13d0e00524f5774bad1937c4856f4cee8e0462fca4b54f04b6&u=Original&v=Single&free=1&region=Hips&l=nearNormal&r=nearNormal). The first two rentals produced the individual front, profile and rear controls. See [the earlier turn](DIRECT.md) for the controls, including failures. The separately metered orbit session is restricted to Orla. Only the three selected covered images and guides derived from them can leave the local bank.

## Plan before capture

From the repository root, run `.venv/bin/python proof/83-body/h3_orbit.py --plan`. Add `--view left45` to see one prompt, inputs, seed, size and proposed camera. No credentials or requests are involved. A design height supplies scale. It is not a measurement of the subject. Make a separate subject file for a new approved complete figure. Omit Orla's job selections and do not recycle her anchors.

Keep the same original full figure as the appearance source for each camera. Never feed an accumulation of edits back into the turn. Use a single pose and one coverage sentence group per visible region. Verify visible coverage, anatomy, foreshortening, the direction of eyes and feet and the actual profile. The targets are in degrees. Looking towards image left is positive yaw, looking down from above is positive elevation. A camera request does not certify the returned angle.

## Selected rear

The third rental used one Canadian A40 at an estimated $0.615/h including disk. The initial estimate was eight separate 5,632 × 8,448 images plus nine map jobs at 285 s and 25 s apiece, about $0.43 of worker time. No automatic retries. Setup, inspection and teardown also count. The project limit includes previous rentals. Check `pod_spend.py` for current receipts.

The worker received the selected rear photograph and returned a point map, normal map and joint estimates in 19.638 s of reported model time, excluding loading. Run the following to verify source binding.

```sh
THRUM_OFFLINE=1 .venv/bin/python proof/83-body/h3_map_job.py capture48_rear4 --check-return .cache/body83/turn/capture48_rear4
THRUM_OFFLINE=1 .venv/bin/python proof/83-body/h3_report.py
```

In the torso prediction the upper edge changes direction by 0.58° against 0.76° on adjacent strips (155 crossings). The corresponding absolute depth step is 1.03× the local comparison. Over 545 crossings around the full lower patch those values are 0.73°, 1.09° and 0.91×. Both the normals and depth look smooth across the top. The predictor can smooth across a real transition. Pair this test with a silhouette and cross-camera check. Treat the affected pixels as missing for skin colour.

## Reproduce the first control

[First oblique and anchors](http://127.0.0.1:5204/references/?person=orla&a=13e100ef408c427a91184dbe584d73c3f12e1732930c6f4591bf4fd4d5c90bca&b=13e100ef408c427a91184dbe584d73c3f12e1732930c6f4591bf4fd4d5c90bca&u=Front&v=L+45&free=1) compares the 47.6 MP front, new left oblique, selected right profile and selected rear. The oblique took 277 seconds. The estimated yaw is 32.8° against a request for 45°. Omitting the wrists moves it by 0.5°. Compare to the earlier 32.3° via **Previous turn**. Check **Face**, **Hand**, **Both · Normals** and **Both · Depth** at fixed framing. Some forehead and cheek markings change. The rear joint fit estimates an implausible 16.8° elevation. Check against the outline before using that estimate.

To prepare a second camera cue, run the following. These commands do not call a model. The projection uses a bracket between the opposing point maps and an approximate profile extent. The profile only adjusts slow changes in range with height. A per-row correction introduced a visible ridge where the outstretched fingers overlapped the thighs. The guide is a diagram for camera conditioning only. Its estimated thickness, blunt fingers, coverage and face do not supply a sculpt observation.

```sh
THRUM_OFFLINE=1 .venv/bin/python proof/83-body/h3_projection.py left45 high
.venv/bin/python proof/83-body/h3_orbit.py --plan --attempt shot_orla_left45_guide
THRUM_OFFLINE=1 .venv/bin/python proof/83-body/h3_replay.py --history --check
```

## Establish the direction

[Wrong side](http://127.0.0.1:5204/references/?person=orla&a=4e44f18e4cf21f83ec50bb9cae0c467318a308d2bc04be1715ac513f72c6da39&b=4e44f18e4cf21f83ec50bb9cae0c467318a308d2bc04be1715ac513f72c6da39&u=Left&v=Right&free=1) records a strict left-facing request that produced a second right profile. The predicted joints measured −86.5° for a target of +90°. This would have entered a naive ten-file batch. It is rejected. The revised right-facing oblique measured −37.8° by joint fit and −36.8° by the front-only check.

[The second estimate](h3_angles.py) uses the horizontal and vertical differences of corresponding shoulders, elbows and wrists. Under a weak-perspective projection and symmetric A pose, dividing by the front span and the change in shoulder-to-ankle height gives cos(yaw)/cos(pitch) and sin(yaw)×tan(pitch). The nose relative to the ears and the toes relative to the ankles resolve the sign. These estimates share a detector. A straight front or rear cannot identify elevation by this check. Reject a wrong direction, review disagreements and inspect the actual outline. Never mirror a failed photograph to create a missing observation.

[Locate the exact lower-patch samples](http://127.0.0.1:5204/references/?person=orla&a=2c4982c6b65746e8afed34dded6c1e6004566b729c3cea3f27a707aeea9619a7&b=2c4982c6b65746e8afed34dded6c1e6004566b729c3cea3f27a707aeea9619a7&u=R+45&v=R+45&region=Hips&l=arcSamples&r=nearNormal). The whole lower boundary of the right-facing oblique measures 2.60° against 1.58° nearby, with a 1.61× depth ratio. Its top alone measures 0.80° against 0.85° and 1.16×, across 116 samples. Look for an anatomical crease or a real silhouette break before blaming pigment. The central 72% of the largest lower component, limited to its top 31% by height, is determined by colour alone. The older rear test uses its original fixed central band. Blank means fewer than 30 supported crossings. The left oblique gives 0.68° against 0.79° and 0.96×. The front top gives 1.22° against 0.75° and 0.93×. The blue pixels and transition remain excluded from skin transfer.
## Reference order

The [high camera overlay](http://127.0.0.1:5204/references/?person=orla&a=7965b849d998cced095217061c81dd803cdf3f2436ebd0f0dcae63e7b6e5ab8c&b=7965b849d998cced095217061c81dd803cdf3f2436ebd0f0dcae63e7b6e5ab8c&u=High&v=High&l=guide&r=deviation) shows what happens with appearance first and camera second. The target was 45° across and 35° down. Three estimates of elevation give 2.7° from joint fitting, 2.6° from pairs and 2.8° from the shoulder to ankle axis in the predicted point map. These measurements share an image and the joint locations. Looking at the tops of the shoulders and hands independently confirms that the camera stayed level. The requested and returned outlines have 67.0% intersection over union. Reject this photograph for the upper slot.

On the level left oblique, the same addition improved joint yaw from 32.8° to 36.3° for the 45° request. Its outline overlap with the unadjusted projection is 77.3%. The 90th percentile edge distance is 21.1 px at 768 px image width. Compare the shape, head and hands before accepting an angle correction.

## What the camera can explain

Use the [outline test](h3_outline.py) to match the colour silhouette to a coarse projection of the three saved observations. This is a separate fit. The search starts around both the target and the joint fit and adds a level candidate for elevation requests. Only silhouette overlap and small alignment penalties enter the search. Recheck the result at the 682 × 1,023 field resolution. A pose change can mimic a different camera. Judge a possible reversal with the face, knees and feet as well.

The [first comparison](http://127.0.0.1:5204/references/?person=orla&a=e559bd6cfbc12b9938795944c73e70b602be38d3ae8a780413db0d55b1e23973&b=61da368da9a2f37f51cf855d8d8127c06a5043a48f013da6518a0ef8c82979a5&u=Front&v=Front&l=outlineFit&r=outlineFit) caught a segmentation problem. A soft transition through grey disconnected blue regions from the largest skin-coloured component. Keeping dark pixels near the pigment reduced the front's 90th percentile boundary error from 22.35 to 3.00 px. The remaining bright violet crescents had median RGB values of (205, 189, 204) and (200, 183, 201). The revised mask detects the lower green channel locally and leaves neutral openings between limbs intact. The original and intermediate reports retain their versioned masks. All three of the anchor silhouettes helped construct the shape estimate. Measure generalisation on the other views.
## A turn of the head

[Compare guide and returned profile](http://127.0.0.1:5204/references/?person=orla&a=68aa4110a3964b456bf3a6b4eaa25294d398db549e04b3e9264c947368ac7187&b=68aa4110a3964b456bf3a6b4eaa25294d398db549e04b3e9264c947368ac7187&u=Left&v=Left&l=guide&r=colour). The guide alone overlaps the result by 47%. Fitting the body yields 0.3° from joints and −1.2° from silhouette. The refitted overlap is 95.6%, a high score for a useless profile. The ratio of widths across eyes and ears is 0.283. The median for shoulders, elbows and wrists is 1.002. Reject the take even if the body joint residual is small. A facial baseline below 45% of frontal width with an upper body above 75%, or the converse, triggers a separate review. Check differences above 30 percentage points. Occluded landmarks can be guesses.

The corrected front silhouette gives a 2.2 px 90th percentile edge distance at 958 px body height. On the left oblique the silhouette and the joint fit agree at 36.3° with 91.5% overlap after registration. The rear oblique reads 147.8° by joints and 144.0° by silhouette. Its top pigment arc measures 1.30° versus 1.13° in adjacent strips and 0.66× the local depth step across 126 samples. Check the different head direction and higher coverage before using it.
## Camera first

The [before and after pair](http://127.0.0.1:5204/references/?person=orla&a=7965b849d998cced095217061c81dd803cdf3f2436ebd0f0dcae63e7b6e5ab8c&b=8ff88be7daa9722d056717abf0c73d939ace6bfe8a959a6eb1345e3ce6e5de27&u=High&v=High&l=colour&r=colour) uses the same photo, same diagram, same 47.6 MP canvas, same LCM schedule and same edit seed. We changed input order **and** named their roles and visible cues more explicitly. We cannot assign the whole gain to either change. The original upper attempt was almost level. With the projection first and appearance second the camera now sees the crown, shoulders and tops of the feet. The lower view sees both soles without a support object. Check the different far-hand positions and coverage. The estimates agree on elevation except for the point maps.

| View | Requested yaw / pitch | Joints | Paired widths | Shape | Point map | Fixed outline overlap |
| --- | --- | --- | --- | --- | --- | --- |
| High | 45° / 35° | 43.6° / 33.8° | 43.7° / 36.1° | 43.6° / 35.3° | 41.1° / 20.3° | 92.93% |
| Low | −135° / −35° | −135.3° / −33.3° | −134.2° / −35.2° | −135.3° / −34.8° | −141.0° / −18.4° | 94.65% |

The [front head at both prediction scales](http://127.0.0.1:5204/references/?person=orla&a=dd27cd9abb3d844f0a8af9e2b58c8c463de359b4a67ad68de517eb4deac42c35&b=dd27cd9abb3d844f0a8af9e2b58c8c463de359b4a67ad68de517eb4deac42c35&u=Front+head&v=Front+head&l=normal&r=nearNormal) uses one photograph. The same 1,536 × 2,048 source window corresponds to just 186 × 248 samples in the whole-body field. Predicting on that window gives 768 × 1,024 samples and clearer eyelids and lips. Median normal disagreement is 9.56° on common supported pixels. The two depth estimates differ by 8.04% of the whole-frame window's depth span after affine alignment. Reject unsupported background and measure agreement with the other views. Do not equate sharper predictions with verified anatomy. Replay with `THRUM_OFFLINE=1 .venv/bin/python proof/83-body/h3_local.py --chapter orbitDetail`.

The alternative standard guide is `THRUM_OFFLINE=1 .venv/bin/python proof/83-body/h3_projection.py --standard high left`. It reads only the body group of the bundled HM08 base OBJ. The geometry is unchanged. The renderer rotates the camera, fits the framing and emits an achromatic diagram. Its pixels carry no coverage labels. The original appearance reference and the prompt retain opaque coverage. The two planned custom guide variations were cancelled before submission.

## Stock camera test

We changed only the projection input from the earlier colour-labelled diagram to a grey render of the unmodified MakeHuman base. This changes geometry, shading and pose together. It does not isolate pigment. The original photograph, order, prompt, LCM settings and seed stayed fixed for High. The [stock profile](http://127.0.0.1:5204/references/?person=orla&a=25fb4f37ad2139499d960000fa57556b693be287f51899e9fa0d0dc214f421ca&b=25fb4f37ad2139499d960000fa57556b693be287f51899e9fa0d0dc214f421ca&u=Left&v=Left&l=guide&r=colour) and [upper view](http://127.0.0.1:5204/references/?person=orla&a=25fb4f37ad2139499d960000fa57556b693be287f51899e9fa0d0dc214f421ca&b=25fb4f37ad2139499d960000fa57556b693be287f51899e9fa0d0dc214f421ca&u=High&v=High&l=guide&r=colour) both returned another front. The joint fit measured respectively 0.2° and 0.1° yaw and −0.2° pitch for both. The point map measured 1.8° and 0.7° pitch. They add no meaningful angle. Do not select either by requested filename. The pair cost 583.43 s for colour before map generation, transfers and review.

## First ten views

Open the [ten-camera control](http://127.0.0.1:5204/references/?person=orla&a=da8e9ef33dd3c9334e2c721ea960316fe4f1917d3b8b7263664f14b2517caa56&b=da8e9ef33dd3c9334e2c721ea960316fe4f1917d3b8b7263664f14b2517caa56&u=High&v=Low&free=1&l=colour&r=colour). The [control manifest](orla-orbit-control.json) fixes the input names and camera order. The pinned original and maps come from [the local bank](h3-turns.json). The planning and replay commands check the historical prompts against those jobs. A newer prompt cannot silently replace an earlier recipe. Keep the candidate separate from the approval record.

| Target | Joint fit yaw / pitch | Read before use |
| --- | --- | --- |
| Front | 0 / 0 | Origin of the turn, single photograph for the first stamp |
| L 45 | 36.3 / 0.8 | Short of the requested turn |
| High | 43.6 / 33.8 | Median joint separation fits, check hand and depth slope |
| R 45 | −37.8 / 1.4 | Short of the requested turn |
| Left | 80.7 / 2.2 | The far hand shows, projection differs from Right |
| Right | −89 / 1.4 | Preserve selected profile. Ignore support beneath the feet |
| Rear | 179.4 / 16.8 | Near axial. Pitch is ill-conditioned. The shape and point map estimate 0° and 1.5° respectively |
| L 135 | 147.8 / 3.9 | Check head turn, edge of pigment and arm alignment |
| R 135 | −138.5 / 3.5 | Head and torso span ratios differ by 0.389. Check the head independently |
| Low | −135.3 / −33.3 | Soles visible. Depth slope is shallow |

The table is a joint fit against two axes for screening. The sequential solver cannot use the right camera before its turn. It starts with the paired spans against the front alone. The silhouette bracket in the reference viewer is also diagnostic only.

## Framing only

The [revised grey controls](http://127.0.0.1:5204/references/?person=orla&a=ad4ef93b5ea65e19527c47e640e2613fc30c756d676e6441f43fb0214e9ba1a1&b=ad4ef93b5ea65e19527c47e640e2613fc30c756d676e6441f43fb0214e9ba1a1&u=L+45&v=R+135&free=1&l=colour&r=colour) give the stock projection only the camera and give the photograph the arm position, stance and identity. The measured turns were 30.1° and −155.0°. The latter turns the head farther than the torso. Equivalent outline fits give 31.6° and −155°. Reject both as primary cameras. Retain the former as an independent photograph for checks. They used 580.35 seconds of colour time. Both had their own maps.

## A locked surface from one view at a time

Run from the root with the approved private files restored. No provider, GPU inference or editor is needed. The baseline uses nine observations of the ten distinct directions. The original R 135 fails the head and body span check. Excluding that input is explicit. Two other H3 photographs are for checks only and do not enter the solver. These checks test a different rendering of the character near a familiar direction. They do not measure error against a physical body.

```sh
export THRUM_OFFLINE=1
.venv/bin/python proof/83-body/h3_sequence.py --subject proof/83-body/orla-orbit-control.json --order front --profile range
.venv/bin/python proof/83-body/h3_sequence.py --subject proof/83-body/orla-orbit-control.json --order front --profile relief
.venv/bin/python proof/83-body/h3_sequence.py --subject proof/83-body/orla-orbit-control.json --order front left45 right45 rear right left left135 high low --profile bounded --held capture48_left45 capture48_right45 --out .cache/body83/sequence/tri9.json
.venv/bin/python proof/83-body/h3_closure.py .cache/body83/sequence/tri9.json --counts 4 6 9
```

Append `--plan` to the sequence command to see the ordered list without building. The cache hashes the code, map and photo, observation, environment, prefix and numerical options. A new code revision emits new review links. The original links below remain pinned to the measured exports. The sequence command reloads the GLB and checks every prior observation. Use the numbered row to change stages and the thumbnails to hold the geometry fixed while changing camera. Use **Mark a spot**, enter an observation, then **Copy link**.

### First stamp

Compare [raw and integrated front](http://127.0.0.1:5204/sculpt/?a=c519662ca5504a5668f8929dd4ab5cb2c9deba03d7fdb8679777071072e07b2c&b=2c13dd59f113b78fb5e13df95f6c37bc038b85e715380198ba78f4be41cfae70&v=0) or [orbit the open sheet](http://127.0.0.1:5204/sculpt/?a=c519662ca5504a5668f8929dd4ab5cb2c9deba03d7fdb8679777071072e07b2c&b=2c13dd59f113b78fb5e13df95f6c37bc038b85e715380198ba78f4be41cfae70&v=0&yaw=66). The head study's range mesh has 320,870 triangles on complete 2 × 2 cells. Four extra subpixel triangles support narrow tips. All 163,463 foreground samples and all empty rays agree. There are 161,626 valid depth samples. The other 1,837 inherit nearest range for the rim only. No rear is inferred here. The literal depth stamp matches all original samples, but only 37.44% of its geometric normals are within 25° of the predicted normal field. Diagonal ridges are visible. With screened normal integration at 9 mm and gradual filtering across pigment, 97.41% are within 25°. Median absolute range change is 0.92 mm and the 95th percentile is 4.67 mm. This is agreement with predictions at a nominal 1.71 m design height. It is not scanner accuracy.

### Adding observations

[Before and after L 45](http://127.0.0.1:5204/sculpt/?a=0e53ebe2dc7da947933ea634f63e5b783e1695134efdea12461de0891db455a1&b=35968c271c6d866b6d054957c267855a27ebfd764f297e6246b24c081743b162&v=1) uses the same camera for both surfaces. The head registration estimates the incoming camera against the previous surface and holds out triangle IDs in every fitting pass. Median joint error fell from 6.96 px to 5.65 px. The oblique gained 32,340 hits and reached 96.04% overlap. It still missed 621 samples, and 5,801 of its 5,851 excess samples were already occupied by the front. Future geometry cannot remove them without breaking an earlier lock. The comparison at the [original front](http://127.0.0.1:5204/sculpt/?a=0e53ebe2dc7da947933ea634f63e5b783e1695134efdea12461de0891db455a1&b=35968c271c6d866b6d054957c267855a27ebfd764f297e6246b24c081743b162&v=0&mode=errors&source=mask) has zero changed first-hit triangles, depths or empty rays at 1× and 2×. The front also has a continuous geometric shadow veto. The other cameras only have the two sampled checks. No colour texture is baked onto the GLB.

The wrapper uses the head study's `depth.relief`, `depth.turn`, `depth.registration`, `depth.accumulate`, `depth.locks`, `depth.occlusion` and `depth.extension`. New vertices are tested again after rounding to the actual GLB coordinates. A floating-point precision change on JSON reload originally changed tied triangles at half pixels. The solver now uses the same precision after deserialisation and the regression test checks triangle IDs.

The [unrestricted diagnostic](http://127.0.0.1:5204/sculpt/?a=f116854ba4b30b7056b15664c11ebcaa28489fd0765b3a66ad93f5412074a78a&b=cf2593a609f6f4643953ddedacb7e86a76715aa124e9fdd8e5b16a42f2c1db38&v=5) accepts disconnected surfaces up to 0.51 m behind the world origin. A [36 mm limit](http://127.0.0.1:5204/sculpt/?a=5693f9342bab04c39fa8cce86f5f804dc597a075f81e576f63465eedcf793d5b&b=fdf0f0cf3a5c92b6a815a3ea027465d861b432f62d2f0ed6715b095e51ae7668&v=5) on the difference from the incoming range removes these but also loses real coverage. Moving the profiles and back first lowered final mean unused-oblique overlap from 87.4% to 82.1%. The [bounded order](http://127.0.0.1:5204/sculpt/?a=287a009cc9175c2c0144b5406e0ee7299dddce8487a78450a384daef9379cda6&b=d210912ff88dfa0f8073df45ec6aa1d90da06d7032a38cd72a17220ad727ccfd&v=1) uses front, both obliques, rear, profiles, a rear oblique, high and low. It reaches 90.0% and 85.1% overlap on the two check photographs at four steps. Five more steps add under 0.1 percentage point to that mean. Look at surface orientation as well. A rear-facing view can see the back of a paper-thin front even though the body is open.

### Closing the surface separately

[Locked patches and separate closed fit](http://127.0.0.1:5204/sculpt/?a=cb3e2c0a25cec7bd3ffe3190138061c66409a933024380f46d0d66f7916a6caf&b=26a962928e658597996ce95c714f298bc90b33d84a3594831a03b593a0ee1320&v=1) use identical observations, cameras and scale. The head signed-distance field, exterior extraction, outline refinement and normal integration run on each accepted prefix. Each closure starts from the original observations with the same calibrated poses. It deliberately does not overwrite or certify the exact locks. The step size is 6 mm. Only the closed outputs have one component and no boundary edges. They merge fingers and soften the face. The [four and six image profiles](http://127.0.0.1:5204/sculpt/?a=06fcbd2294dd8fe5dd33aa05bc5b480eb83f622c57ea489dc4528fbf029bd508&b=26a962928e658597996ce95c714f298bc90b33d84a3594831a03b593a0ee1320&v=4) and [six and nine on a separate photograph](http://127.0.0.1:5204/sculpt/?a=26a962928e658597996ce95c714f298bc90b33d84a3594831a03b593a0ee1320&b=e04dd2232a295741de8b6541588cd52e71e61a57e56a41a897814fa17db526bd&v=10) show the trade.

| Views | Final volume | Front samples lost | Median front shift | Unused L / R overlap | Unused L / R within 25° |
| --- | --- | --- | --- | --- | --- |
| 4 | 71.4 L | 3,067 | 2.5 mm | 89.8 / 87.7% | 89.5 / 84.0% |
| 6 | 70.8 L | 3,807 | 3.8 mm | 89.1 / 88.8% | 88.5 / 85.2% |
| 9 | 65.6 L | 5,441 | 4.4 mm | 88.3 / 87.8% | 88.6 / 83.4% |

Six has a small advantage for predicting these particular outlines. None passes all views. The upper and lower angles help display the soles and shoulders, but using every contour can overconstrain the solid. A simultaneous camera fit with the head calibration routine improved some training scores yet reduced the nine-view unused overlaps to 85.6% and 84.1%. Keep that fit experimental. Never use a screenshot, the projected guide or a later photograph as the first stamp.

## Changing the starting photograph

The [rigid turn](http://127.0.0.1:5204/references/?person=orla&a=2978d4173738cd41598f9cadf4b8e0ff77e7b24f4da3deb15db4072d9e35fa4f&b=2978d4173738cd41598f9cadf4b8e0ff77e7b24f4da3deb15db4072d9e35fa4f&u=Left&v=R+135&free=1&l=colour&r=colour) starts with just the front. The left profile measures 83.4° from the fitted joints and 89.4° from the outline. The head and torso spans agree, but a second hand remains visible and the chest projects 1.72% of height beyond the abdomen compared with 3.13% in the right profile. Keep that discrepancy in the evaluation. The right rear attempt again turns the head independently, measuring −151.3° for the body, with fractional head and body spans of −0.375 and −0.925.

The [rear as source](http://127.0.0.1:5204/references/?person=orla&a=5b3a85e0dc9f840d209488ec939a6a9f242b76bf42e3f8686db31b91614632f2&b=5b3a85e0dc9f840d209488ec939a6a9f242b76bf42e3f8686db31b91614632f2&u=L+135&v=R+135&free=1&l=colour&r=colour) asks for a 45° change from the approved back instead. The two images took 526.2 seconds. Direct bilateral estimates are 155.2° and −145.3°. Fitting all available joints to the three-anchor control gives 158.8° and −146.7°. The outline gives 156.0° and −145.2°. Reject the left as too close to the back. [The right](http://127.0.0.1:5204/references/?person=orla&a=2978d4173738cd41598f9cadf4b8e0ff77e7b24f4da3deb15db4072d9e35fa4f&b=5b3a85e0dc9f840d209488ec939a6a9f242b76bf42e3f8686db31b91614632f2&u=R+135&v=R+135&l=colour&r=colour) is a better candidate but has some head twist. Use the actual angles and inspect each body region before attributing this to lens error.

To compare a turn between two neighbouring photographs, use `h3_orbit.py --plan --attempt shot_orla_right135_between`. The inputs are a selected profile and the covered rear, each verified against a separate original and a different sampling seed from the output. This is a separate experiment. It does not silently introduce earlier results as sources into a fresh subject's plan. The worker stages each return in a private folder, validates its source and bytes, and publishes its receipt last. An interrupted copy is not a map to inspect. A repeated fetch cannot replace a different original.

## Keep the front when closing

[6 mm and 3 mm shells](http://127.0.0.1:5204/sculpt/?a=26a962928e658597996ce95c714f298bc90b33d84a3594831a03b593a0ee1320&b=3a744c529251844fb8ca6c9e1253e20c6cbdbad776e1e0d7f6ff1cceccfe37e6&v=4) show why increasing resolution alone falls short. The ear improves, the wrist deteriorates and 4,037 front samples are missing at 3 mm.

The [single-piece stamp and six locked observations](http://127.0.0.1:5204/sculpt/?a=eec319c109462a9dcc9d533e9c709f1ed83d705c76446b657d073e8d689c327f&b=d34662bc68698d36447c426fc9341de05f9a444c854807f8d3f4c3bac0074d0d&v=0) use the same head quads. Partial cells now end on the half-pixel outline. Each crossing belongs to one foreground endpoint. This connects the four isolated tips. The front records 332,994 triangles, including 12,124 rim triangles with no new measurements. A shared origin for barycentric interpolation and even spacing in the binary GLB coordinates keep rim ties stable. The tests include an added one-pixel tip and a deliberate depth corruption.

[Keep the front](http://127.0.0.1:5204/sculpt/?a=d34662bc68698d36447c426fc9341de05f9a444c854807f8d3f4c3bac0074d0d&b=f65f20d0c5b4599566b628f90e7e38067836e7814a4c699a3536b141d1427a99&v=0) closes the stamp with a single far layer estimated from the separate 6 mm shell. At 3,432 samples without compatible rear support the estimate uses a local thickness prior. The six-input result has one connected component, zero open or non-manifold edges, 665,988 triangles and 67.7 L at design height. Its Euler characteristic is −10. Small through-holes remain. Of its vertices 22,323 have no depth support within 20 mm. Every front triangle ID, depth and empty ray survives GLB reload on both grids, with 163,463 and 658,533 occupied samples. These are rays and not new observations.

[The oblique](http://127.0.0.1:5204/sculpt/?a=d34662bc68698d36447c426fc9341de05f9a444c854807f8d3f4c3bac0074d0d&b=f65f20d0c5b4599566b628f90e7e38067836e7814a4c699a3536b141d1427a99&v=1) loses 3,090 hits compared with the ordered fit, and [the side](http://127.0.0.1:5204/sculpt/?a=d34662bc68698d36447c426fc9341de05f9a444c854807f8d3f4c3bac0074d0d&b=f65f20d0c5b4599566b628f90e7e38067836e7814a4c699a3536b141d1427a99&v=4) shows streaking at the edges. This experiment protects only the front and does not pass the remaining locks. Keep it separate from the numbered stages.

```sh
export THRUM_OFFLINE=1
.venv/bin/python proof/83-body/h3_sequence.py --subject proof/83-body/orla-orbit-control.json --order front left45 right45 rear right left --profile rim --held capture48_left45 capture48_right45 --out .cache/body83/sequence/rim6b.json
.venv/bin/python proof/83-body/h3_closure.py .cache/body83/sequence/rim6b.json --counts 4 6 --paired
```

## The hollow front at two scales

Compare the [same face](http://127.0.0.1:5204/sculpt/?a=a278377c7ff4cebe9ad79a1a4df5ba0abdf9175dfd3a17ad2fe8b1714c5b350e&b=fe35c426684d805dbd51599332f67240897e249c5026c3c128f57fd7f3898fcf&v=0&z=6&x=.003&y=-.393) and [hand](http://127.0.0.1:5204/sculpt/?a=a278377c7ff4cebe9ad79a1a4df5ba0abdf9175dfd3a17ad2fe8b1714c5b350e&b=fe35c426684d805dbd51599332f67240897e249c5026c3c128f57fd7f3898fcf&v=0&z=7&x=-.343&y=.039) with and without gradients from windows of the original photograph. The 1,364 × 2,046 front takes its outline from the original RGB, its scale from the original whole-body range and a portion of the local direction field from two tighter predictions. Use the same camera and pixel centres. Discard local estimates with contradictory large-scale orientation. Keep dark enclosed pixels only where the original body mask and the darker return agree. Without this test, small holes passed through the irises.

The first stamp has 653,464 occupied samples, 1,319,090 triangles and one component. The 8,372 occupied samples without valid range take neighbouring depth at the rim. Exact agreement with this **accepted** field says nothing about hidden form. The higher grid density and the crop predictions add no independent observation. The [closed alternative](http://127.0.0.1:5204/sculpt/?a=d594ccd8a12d08d53571f37cda37de72b726385bd0dd6bcd8625168a3c2cc46e&b=c75c9f93d3d99484c1e0e602d65ac7ed297eba156533b550e07946ecb6dd30ff&v=4) with the same front has Euler characteristic 2 at six inputs and a volume of 61.6 L at the design scale. Look for side ridges.

Only re-fit a newly added profile against earlier cameras. Freezing the earlier transforms in the head bundle raised right outline overlap from 74.1% to 82.4% on the six-camera control, while retaining the right oblique at 93.4%. Doing this for every incoming camera after the first two hurt that oblique (90.8%). This is a choice made on development data.

## How many cameras

Compare [the second ten-frame set](http://127.0.0.1:5204/references/?person=orla&a=7895743209d4f26a7a52f21c9ca199c1459e7171fbe3e928217f313e58fb680e&b=7895743209d4f26a7a52f21c9ca199c1459e7171fbe3e928217f313e58fb680e&u=L+45&v=R+45&free=1&l=colour&r=colour) using the head solver and four other generated photographs. The check photographs never enter registration of a fitted camera, construction of the mesh or depth integration. Their cameras and free depth origins are estimated once from the same front. These comparisons measure agreement with outer shape and other predictions. They cannot establish real-world depth accuracy. The four checks are development diagnostics, separate from the two reserved characters.

| Cameras used in order | Open outline | Closed outline | Closed depth within 20 mm | Closed normals within 25° |
| --- | ---: | ---: | ---: | ---: |
| Front, L 45, R 45, Rear | 86.1% | 86.1% | 58.2% | 81.5% |
| Add Right | 86.1% | 87.6% | 57.4% | 83.0% |
| Add Left | 86.1% | **88.1%** | 56.1% | 84.3% |
| Add L 135 | 86.1% | 87.9% | 57.6% | 84.4% |
| Add R 135 | 86.1% | 86.9% | 57.5% | 84.0% |
| Add High | 86.1% | 87.2% | 57.2% | 85.0% |
| Add Low | 86.1% | 86.3% | 56.7% | 84.6% |
| Front, L 45, R 45, L 135, R 135, Low | 85.4% | 86.4% | 58.2% | 82.3% |

Each entry is the mean over the four unseen cameras. [The two six-view sets](http://127.0.0.1:5204/sculpt/?a=68a1ebbb8694d4b6a1a18b42547cf0f797ac5c580ec5e3c9aa77deec20875893&b=9de2f9f44ec08be5700f83ab09658d27e86ff45943f212fdcc2850910d0dd3ae&v=2&mode=errors&source=mask) differ around the head, waist and legs. [Six and ten](http://127.0.0.1:5204/sculpt/?a=68a1ebbb8694d4b6a1a18b42547cf0f797ac5c580ec5e3c9aa77deec20875893&b=fbdd33380363165b7a147c10dc0e705c4b5416f74ed692d4436aef8bdf81ffda&v=3) use the same calibration on the check set. Closed estimates use the same 6 mm settings, independently of the exact open sequence. The dense front and each accepted field remain unchanged on both raster grids of the open series. This includes earlier **misses**. The resulting 2,074 components in the ten-step surface are unsuitable as one editable sculpt. The six-view closed shape is one piece but sacrifices 26,278 occupied front samples.

[Toggle all ten sources](http://127.0.0.1:5204/references/?person=orla&a=7e14f7d561f7e49b77cc511aa6facc041419a9a78e3d572689237c5bd54a5716&b=7e14f7d561f7e49b77cc511aa6facc041419a9a78e3d572689237c5bd54a5716&u=R+45&v=R+45&l=eligible&r=eligible&keepA=63&keepB=1023) on one fixed six-view closed surface. The 1,024 possible subsets include an empty control. Recommendations retain the front. Weight each triangle by area and discount occlusion, grazing angles, proximity to the silhouette or pigment and every patch identified as blue by any camera under either registration. This is potential coverage. It does not measure fine texture agreement. The hands, feet and head are approximate spatial regions. In the first six views 77.7% of the body has an eligible colour and 36.2% has two. The last row of the table maximises eligible area at six (84.0%, with 46.9% repeated). Ten yield 88.6%, with 72.3% repeated. Allowing only readings that also survive initial camera placement leaves 85.8%. Even at ten the upper bounds for hands and feet are 76.4% and 74.9%.

### Another way to miss 135 degrees

[Profile and back together](http://127.0.0.1:5204/references/?person=orla&a=bd1303a044ec718827022f2caed11f2c5c3b89cdcf9e7f7759215b25e10abfd0&b=5b3a85e0dc9f840d209488ec939a6a9f242b76bf42e3f8686db31b91614632f2&u=R+135&v=R+135&l=colour&r=colour) gave almost straight back views. Point-map wrist axes read −179° and −174°. The joint check could not resolve the first camera and read −166° on the second. Reject both. A symmetric head-to-body span alone would accept these images. Check the target as well.

## Selected inputs and remaining contradictions

[Inspect the ten originals](http://127.0.0.1:5204/references/?person=orla&a=d54e90dcc9887ca12371ceacc7b68bf39fa8d2ca1eab859b22ac9fdb2d6b8bd1&b=d54e90dcc9887ca12371ceacc7b68bf39fa8d2ca1eab859b22ac9fdb2d6b8bd1&u=Front&v=L+45&free=1&l=colour&r=colour). [The selected study](orla-orbit.json) pins Orla's working front, the selected rear and the actual job names. These are development photos, not a second sign-off on identity or proportions. The guide made from the early three-camera estimate survives in the left obliques and both elevations. The later unmodified MakeHuman control failed to hold the requested cameras. No guide supplies geometry to this sculpt.

[Starting from one profile](http://127.0.0.1:5204/references/?person=orla&a=193576fb288115da2aae0399a18d6fd67eecd5e5c141fea72e0f2a6bbe77b672&b=d54e90dcc9887ca12371ceacc7b68bf39fa8d2ca1eab859b22ac9fdb2d6b8bd1&u=L+135&v=L+135&l=colour&r=colour) gave joint estimates of 135.3° and −131.6°. Both have inconsistent limb spans. The point map reports 163.9° and −152.4°. Arm positions and the right pigment contour also change. Reject both. Keep a second measurement of direction and compare the whole pose to the source before buying the next angle.

The latest dedicated A40 in CA-MTL-1 was confirmed deleted at 23:57 UTC, 21 December 2026. Its 145.4 minutes at $0.615/h including disk cost approximately US$1.491. The provider checks for all three rentals indicate **$4.316 of $10**, subject to invoice rounding. No open rental remains. Check with `.venv/bin/python proof/83-body/pod_spend.py --closed`. Reservation, fetching, waiting and debugging are all in this estimate.

### Test the silhouettes before carving

[Find incompatible rays](http://127.0.0.1:5204/references/?person=orla&a=e1d67ce2e7614977e8cf39cec54fed22cc60a000d83f11a551ae8640a088cfcc&b=e1d67ce2e7614977e8cf39cec54fed22cc60a000d83f11a551ae8640a088cfcc&u=L+45&v=L+45&l=conflict6&r=conflict10) by reusing the head solver's ray search. For each foreground pixel centre, test a line extending one design height each side of the camera's origin plane. Other silhouettes receive a pixel of latitude plus the maximum displacement between 3 mm samples and rounding. An orange ray misses the expanded supports even with these allowances. Grey is inconclusive. The masks belong to the registered parallel cameras. Different perspective, pose and segmentation can all explain the failure.

At a 180° turn the opposing depth measurements see almost nothing in common. At that angle the silhouettes should mirror each other. Fit only the incoming sensor to half-pixel contour crossings in the opposite camera, retaining part of each contour for validation. Never resample the source to match. The rear's mean test error fell from 6.06 mm to 3.46 mm at design scale. [Pairing additional directions](http://127.0.0.1:5204/references/?person=orla&a=e1d67ce2e7614977e8cf39cec54fed22cc60a000d83f11a551ae8640a088cfcc&b=023bc07f72808e8742dbd672eb6467e070b0d6eed5abd369c65d785f165652a9&u=L+45&v=L+45&l=conflict10&r=conflict10) reduced incompatible front rays from 31,470 to 12,607 but increased the rear share from 2.1 to 3.0%. The six-camera held outline fell from 88.1 to 87.2%. The ten-camera figure rose from 86.3 to 87.0%. Adjusting only range origins with the head solver's shared patches then changed the ten-camera withheld depth agreement from 54.0 to 54.2%. Preserve this as a sensitivity check.

[Changing carving votes](http://127.0.0.1:5204/sculpt/?a=a1bb3e6a6e86eb400350faa0d1373f93df251085c79e4bf38b70e40c6c16d064&b=69c81e0a1f7b06191be1badf64a5c72513ec938dda4c9a31ca39fef35065624a&v=0) lets only the original six silhouettes remove material. The other four supply range and directions at 35% weight. On the original calibration this recovered the missing hand and 87.9% withheld outline, without recovering individual fingers. Euler characteristic −2 and the forearm ridges remain warnings.

### Local maps from one original

[Inspect all fifty windows](http://127.0.0.1:5204/references/?person=orla&a=793623a3b9fefabbe610e58b197583e61ee0f482fdf867b9546ecb619cef23c9&b=793623a3b9fefabbe610e58b197583e61ee0f482fdf867b9546ecb619cef23c9&u=Front+other+hand&v=Front+other+hand&l=normal&r=nearNormal) and [the second hand in clay](http://127.0.0.1:5204/sculpt/?a=fe35c426684d805dbd51599332f67240897e249c5026c3c128f57fd7f3898fcf&b=cd260bf0bbd64a58715dcd0b57c47e76f83626cb4cf58257cf203cba27258ae3&v=0&z=7&x=.343&y=.039). The new predictions add 34 native windows to the original 16. The GPU measured normals and point maps separately. Pixel-centre mapping, camera, scale and whole-photo depth are shared. Where two foot crops overlap use only the stronger supported normal. No RGB is composited. Ignore apparently detailed background and check for straight bands at the finger joints.

The [fourteen independent colour checks](http://127.0.0.1:5204/references/?person=orla&a=ca00fc4358a7658105d34e78f799e13c18ba23a3751a92d6e3dd7ac107768254&b=ca00fc4358a7658105d34e78f799e13c18ba23a3751a92d6e3dd7ac107768254&u=Cheek&v=Cheek&l=fine&r=obliqueFine) on the six-camera closure produced median fine-band correlation 0.014 across views, 0.941 for the same photograph after round-trip resampling, 0.626 after halving resolution and 0.239 for a single pixel shift. Each chip has 64 × 64 native pixels. These observations cannot establish pore correspondence. The result combines pose error, model inconsistency, light and registration.

```sh
export THRUM_OFFLINE=1
.venv/bin/python proof/83-body/h3_sensors.py --check
.venv/bin/python proof/83-body/h3_local.py --chapter orbitSelectedDetail
.venv/bin/python proof/83-body/h3_sequence.py --profile opposingPairs --order front left45 right45 rear right left left135 right135 high low --held capture48_left45 capture48_right45 capture48_left shot_orla_left135_back --out .cache/body83/sequence/pairedAxis.json
.venv/bin/python proof/83-body/h3_conflict.py .cache/body83/sequence/pairedAxis.json
.venv/bin/python proof/83-body/h3_closure.py .cache/body83/sequence/pairedAxis.json --counts 6 10 --policy core --out .cache/body83/sequence/pairedAxis-core.json
```

## Keep the front and measure the back

[Compare the closures](http://127.0.0.1:5204/sculpt/?a=e350de05901476fe57e93686cdea4421f62a0ea53ff3f6494277053921bf85b0&b=fe0ae8a69c8a4c6b981f397f6e63de1744b92ee57e04f77253c87f5f6d8cdc43&v=4&z=4&x=.04&y=-.39) on the same first six selected observations. The local thickness limit shortened the crown roughly 6 cm relative to the closed shell and left a bump at the back. A thickness estimated from outline width cannot bound body depth. The revised method only uses that estimate where support runs out.

The rear camera looks precisely along the opposite axis in this registration. Reproject its original working range onto each front ray. Fit one depth origin and a small slope against the closed form, reserving every fifth point to test the change. The median difference on 6,139 reserved samples fell from 10.74 to 3.77 mm. This measures agreement with an estimate that uses the rear. It does not measure error against a scan. The rear and shell overlap on 583,271 rays. Both miss 23,923. Treat those, the joined rim and the hand openings as inferred.

| Two-layer surface | Four unused outlines | Within 20 mm | Within 25° | Unsupported vertices |
| --- | ---: | ---: | ---: | ---: |
| Local thickness limit | 86.78% | 54.27% | 76.90% | 261,082 |
| Registered rear | 87.20% | 54.65% | 79.17% | 228,122 |

[The new head at 5×](http://127.0.0.1:5204/sculpt/?a=46702e08c907cd5fd1dc0f75901ec4e6df43f395a0e14e7be3910b3e9543dbfa&b=fe0ae8a69c8a4c6b981f397f6e63de1744b92ee57e04f77253c87f5f6d8cdc43&v=4&z=5&x=0&y=-.378) loses the spike. The ear and temple show why the result remains a diagnostic. Two layers along a front ray cannot separate the ear from the skull. The side has visible ridges. The single-piece 62.7 L GLB keeps 653,464 first hits plus all misses at 1× and 2,623,240 hits plus all misses at 2×, with identical first triangle IDs and depths. **Only the front is locked in these two closed versions.** Use the open sequence to inspect locks on every accepted observation.

```sh
export THRUM_OFFLINE=1
.venv/bin/python proof/83-body/h3_sequence.py --profile detail --order front left45 right45 rear right left left135 right135 high low --held capture48_left45 capture48_right45 capture48_left shot_orla_left135_back --out .cache/body83/sequence/round.json
.venv/bin/python proof/83-body/h3_closure.py .cache/body83/sequence/round.json --counts 6 --paired
.venv/bin/python proof/83-body/h3_closure.py .cache/body83/sequence/round.json --counts 6 --registered
```

### Holding camera estimates fixed

Use `--profile framed` on the same sequence to derive each pose using the original front detail run, then use the 50 extractions of the same colour frames with those exact poses. Comparable sensor positions prevent a change in camera from passing for a change in shape. At 6 mm the six-camera closed fit moves from 88.10 to 88.12% unused overlap. Ten move from 86.27 to 86.38%. Overall outline is a weak reason to predict extra maps. Review each small feature separately.

The registration code converts sampled joint radii to double precision before division. Without that step, the scale of a saved camera changed scalar promotion and could shift a depth origin by a few nanometres. A check photo must differ by file digest from every fitted photo and every other check.

## Keep the finger gaps

[Original 6 mm and uniform 3 mm](http://127.0.0.1:5204/sculpt/?a=5379522aa9d538dc8b9ba2028856435b5e3bf825f19df9a4f8c092664c2666ac&b=a4df9a7b4c15907e0e34f6e01c7a60cbf2db02d399e5eaec56d3c4ff4fb419b3&v=0&z=7&x=-.343&y=.039) use the same six photographs. The 3 mm fit changes the four unused outline scores from a mean 88.10% to 88.15% and lowers normal agreement from 84.31% to 82.13%. It also introduces three through-holes. Splitting each 6 mm triangle into four after extraction retains the topology and reaches 84.49% normal agreement but cannot recreate the missing fingers.

[Use front finger separation](http://127.0.0.1:5204/sculpt/?a=5379522aa9d538dc8b9ba2028856435b5e3bf825f19df9a4f8c092664c2666ac&b=7f60ae8232fb6282fe2d395d706477877af15bb9772384c46658670191a5e3ae&v=0&z=7&x=-.343&y=.039) before extracting the head solver’s exterior. The [hand adapter](h3_distal.py) locates the two exposed hands by the wrists, elbows and 21 landmarks per hand. In these regions an undisturbed spread front is a better indication of the gaps than the changing pose on a later observation. Use the original distance to the outline, front depth and a bounded estimate for palm and digit thickness. Split intervals that intersect a hand to 1 mm in the front plane and 2 mm in depth. Extract one common surface. [The back is marked as inferred](http://127.0.0.1:5204/sculpt/?a=5379522aa9d538dc8b9ba2028856435b5e3bf825f19df9a4f8c092664c2666ac&b=7f60ae8232fb6282fe2d395d706477877af15bb9772384c46658670191a5e3ae&v=3&z=6&x=.343&y=.039&mode=support). These assumptions require unclipped, extended hands.

[The 4 mm pass](http://127.0.0.1:5204/sculpt/?a=0f80ca34239a95f8b9d75ab4e0acd68bbf285e740352fd0a3a880b8d17ac06b4&b=6de954f6e60d2768ac5a2cc92497633a29709a14d971ed9b249047379ed692d3&v=0&z=7&x=-.343&y=.039) places a probe in each of the eight gaps but leaves small bridges closer to the palm. Check the topology separately. The finer grid restores one exterior with Euler characteristic 2. A small reduction in raster stepping takes the front outline agreement to 99.8% in each hand window, from 67.9% and 66.3% on the 6 mm control. All ten tips and all eight gaps pass. Whole-body agreement on the four unused photos is 88.17% for outline and 82.86% for normals. These are **front-guided fingers**, with no claim that the back, nail bed, knuckle depth or individual folds are correct.

[The feet](http://127.0.0.1:5204/sculpt/?a=5379522aa9d538dc8b9ba2028856435b5e3bf825f19df9a4f8c092664c2666ac&b=7f60ae8232fb6282fe2d395d706477877af15bb9772384c46658670191a5e3ae&v=0&z=4.5&x=.105&y=.4) remain weak. They do not have the same front separation. Never interpret a connected exterior as evidence of correct toes or fingers.

```sh
export THRUM_OFFLINE=1
.venv/bin/python proof/83-body/h3_closure.py .cache/body83/sequence/round.json --counts 6 --hand-grid 6
.venv/bin/python proof/83-body/h3_verify.py .cache/body83/sequence/round.json .cache/body83/sequence/round-closed-hands6.json
```

The independent GLB audit reads only the review files. It re-rasterises every prefix on all committed grids and checks earlier triangles, depths, empty rays, parent links, calibration and source membership. The ten-stage run checked 296,294,955 rays. A source from the unused camera list cannot appear in the fit, even under a new job name.

## Estimate the lens independently

Run `h3_optics.py .cache/body83/sequence/round.json` offline and append `--compare` with the six-camera control build ID to repeat the surface screen. The point map presumes a finite camera. Test this on spatially separate blocks of the same prediction. Then fit each body pose from the shoulders, elbows, wrists, hips, knees and ankles, keeping the head, feet and fingertips out. Compare the distance of each withheld feature from the corresponding front ray in the second photograph. Axial depth is free within 24 cm of the origin.

| Fraction of predicted inverse distance | Check head | Check feet | Check fingertips | Unused outline in original cameras | Normal agreement |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original registration | — | — | — | 88.10% | 84.31% |
| Parallel refit | 7.09 mm | 29.82 mm | 17.95 mm | **89.80%** | 84.99% |
| ¼ | 6.26 mm | 23.13 mm | 14.46 mm | 89.67% | **85.57%** |
| ½ | 5.02 mm | 16.06 mm | 11.77 mm | 89.10% | 84.68% |
| ¾ | 5.47 mm | 8.67 mm | 12.71 mm | 88.66% | 84.36% |
| Full | 6.62 mm | **8.58 mm** | 14.00 mm | 88.00% | 84.51% |

These are median landmark residuals in image-plane millimetres at design scale. The surface columns use the 6 mm free closure on the six-camera prefix without the hand adapter. They use the original four check cameras for every model. The shape score favors adjusting pose. A single global perspective correction does not explain the inconsistency at the feet. Preserve the original registration as a control.

## Keep the body grid fixed

[Whole body](http://127.0.0.1:5204/sculpt/?a=d5168c70fa444c1fe929610a0e109b7925af40292b2692229a2a88d95e7f6199&b=67d742e4ed7e343425d71b81c1aa3801618c96a5300abab232f5b0c427e8d9e4&v=0) · [Front fingers](http://127.0.0.1:5204/sculpt/?a=d5168c70fa444c1fe929610a0e109b7925af40292b2692229a2a88d95e7f6199&b=67d742e4ed7e343425d71b81c1aa3801618c96a5300abab232f5b0c427e8d9e4&v=0&z=7&x=-.343&y=.039) · [Side of the head](http://127.0.0.1:5204/sculpt/?a=d5168c70fa444c1fe929610a0e109b7925af40292b2692229a2a88d95e7f6199&b=67d742e4ed7e343425d71b81c1aa3801618c96a5300abab232f5b0c427e8d9e4&v=1&z=4&x=.01&y=-.39) · [Feet](http://127.0.0.1:5204/sculpt/?a=d5168c70fa444c1fe929610a0e109b7925af40292b2692229a2a88d95e7f6199&b=67d742e4ed7e343425d71b81c1aa3801618c96a5300abab232f5b0c427e8d9e4&v=0&z=4.5&x=.105&y=.4)

On the 6 mm closure, use the head solver’s plane cut, boundary walk and bridge to join two 1 mm hand fields to the existing forearms. The global grid no longer moves when a finger needs a smaller cell. The joins and back thickness count as estimates. Split shared edges near the head and feet twice, gradually reducing the update to zero towards the torso. Each round uses the original normal observations. The [face in the obliques-first order](http://127.0.0.1:5204/sculpt/?a=330dcf66e3a8438277697c07867484547716b9a4f4b2eb7132a8dce9a6774fb9&b=d8f2b376ff6fae06599bf79419b7883ca93e6d91054741c55c8a5e2bc6b667f5&v=0&z=6&x=.003&y=-.393) improves from 86.7% to 89.9% of front normals within 25°, while the face outline drops from 92.4% to 90.8%. Inspect the eyelids. A visible fold can still be misplaced.

The columns below average four unused photographs. All fits use the same source colours. Only the camera order, local sampling and wrist treatment vary. Each line is a separate closure. Use the open sequence to inspect exact locks.

| Order and treatment | Outline | Within 20 mm | Within 25° |
| --- | ---: | ---: | ---: |
| Both front obliques first, coarse | 89.80% | 54.42% | 84.99% |
| Same plus local wrists | 89.87% | 54.60% | 85.37% |
| Same plus wrists, head and feet | 89.58% | 54.76% | 85.47% |
| Profiles before obliques, coarse | 89.77% | 55.14% | 85.67% |
| Profiles before obliques with all three local changes | 89.56% | 55.65% | 86.09% |

Four cardinal views alone reached 86.67% overlap. The two obliques help. In the last row, all ten front tip and eight gap tests pass. The ear and lips read from the side. The cranial outline, a crease across the forearm, the wrist joins and the feet remain weak. Only 47.1% and 66.1% of the two foot regions agree within 25° on the front. Do not treat this fit as a production asset.

```sh
export THRUM_OFFLINE=1
.venv/bin/python proof/83-body/h3_sequence.py --profile landmarks --order front right rear left right45 left45 --held capture48_left45 capture48_right45 capture48_left shot_orla_left135_back --out .cache/body83/sequence/cross4.json
.venv/bin/python proof/83-body/h3_closure.py .cache/body83/sequence/cross4.json --counts 4 5 6
.venv/bin/python proof/83-body/h3_closure.py .cache/body83/sequence/cross4.json --counts 6 --wrist .001 --detail 2 --out .cache/body83/sequence/cross4-head2.json
```

## The camera study in one replay

[Inspect all ten stages](http://127.0.0.1:5204/references/?orbit=9ec9fdc9eb374dbb2a025585870d3aa9a6149abfdac9e0cd9ad30eb023228b85) · [High camera](http://127.0.0.1:5204/references/?orbit=9ec9fdc9eb374dbb2a025585870d3aa9a6149abfdac9e0cd9ad30eb023228b85&step=9) · [First profile](http://127.0.0.1:5204/sculpt/?a=500b175398434c6397fe5646eebdf2b6dde3b9008bce8286f6d552cb3dc7d9ab&b=1c24feada6071eb043f50f373ec0e36e920b0be3cc6814bd40d2820558634915&v=1) · [Six open vs six closed](http://127.0.0.1:5204/sculpt/?a=9af747ace9bdd97a36f23f1f2b88ce5f8abf93753aab102a83e58786ebc25bcb&b=84d23e866ec720eff789b387b67f557b117e1cf886b1043d4b4c0eed01894dce&v=4) · [Detailed six vs ten](http://127.0.0.1:5204/sculpt/?a=84d23e866ec720eff789b387b67f557b117e1cf886b1043d4b4c0eed01894dce&b=ea1cc33659f40c362976bea87ab410fae6077a468b03d5e9bb76f8c57b4facbd&v=10&mode=errors&source=mask)

Run these commands from the repository root with the private source bank in place. The proposal and replay run locally with no provider credentials, downloads or rendering requests. `--plan` works from the public tree. The first replay on this workstation took 329 s with previous solver stages cached.

```sh
export THRUM_OFFLINE=1
.venv/bin/python proof/83-body/h3_orbit_replay.py --plan
.venv/bin/python proof/83-body/h3_orbit_replay.py
.venv/bin/python proof/83-body/h3_orbit_replay.py --check
```

[The contract](orla-study.json) specifies both orders, the four unused photographs, grid spacing, disputed features and GPU estimates. [The pin](orbit-report.json) identifies the report and inputs. `--candidate` writes a proposal under `.cache/body83/sequence/orbit/`. Inspect the proposed link and compare the measurements before replacing a tracked pin. The proposal rebuilds the working comparisons. The gallery link stays pinned until a matching replay. The approval of a coverage design does not approve any of the resulting shapes.

Use the ten photos via the **Orla · View count** button. Click one to see its requested and calibrated camera. **Incoming view** compares the mesh before and after that observation. **Inspect lock** compares the committed result to the end of the sequence in the same camera. **Copy link** preserves the selected step. Use **Mark a spot** in the native or sculpt inspector to add coordinates and an observation.

The ordered front uses the accepted mask at 1,364 × 2,046. Its single hollow sheet reaches all 653,464 foreground samples. Depth agrees within 20 mm on 99.3% of the valid raw samples, normals within 25° on 98.3%. The exact preservation test refers to the accepted sheet, which incorporates filtered range, local predictions and an estimated rim. The raw point map remains available separately. Each independently read sequence checks 296,294,955 rays across the ten prefixes at two scales. After the front, empty rays stay empty even when a later sensor wants to fill them. That policy protects the original camera but fragments the open mesh. In the profiles-first run the first profile introduces 60 separate pieces. There are 1,495 after ten.

The second experiment closes each prefix with the head solver. Applying the same local refinement to six and ten views gives the following means on four additional model outputs excluded from the solve. These checks share appearance, provider and camera assumptions with the fit. They do not measure error against a real scan or replace the two cast holdouts.

| Detailed fit | Unused outline | Depth within 20 mm | Normals within 25° | Lost front samples | Median front change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Six | 89.56% | 55.65% | 86.09% | 11,727 | 4.1 mm |
| Ten | 87.79% | 57.73% | 85.97% | 7,008 | 3.9 mm |

[One forearm](http://127.0.0.1:5204/sculpt/?a=500b175398434c6397fe5646eebdf2b6dde3b9008bce8286f6d552cb3dc7d9ab&b=84d23e866ec720eff789b387b67f557b117e1cf886b1043d4b4c0eed01894dce&v=0&z=5&x=-.242&y=-.046) illustrates the cost of reconciling inconsistent observations. The broad first surface turns into a deep crease on the closed fit. Reject this as anatomical evidence. The first six comprise front, both profiles, rear and both front obliques. The rear obliques, high and low remain useful for diagnosis. The overview flags fitted yaw differing from the request by more than 5°, point-map pitch differing by more than 5°, inconsistent head and body spans, light warnings and boundary ratios over 1.25. These prompts for inspection do not certify shape or prove that paint caused a ridge.

[Toggle colour sources](http://127.0.0.1:5204/references/?person=orla&a=9b0da748d10eeb9d987314af6655982f19bfc204d4f980a93aa75e030b169ea0&b=9b0da748d10eeb9d987314af6655982f19bfc204d4f980a93aa75e030b169ea0&u=Front&v=Front&l=eligible&r=eligible&keepA=63&keepB=1023). At fixed detailed geometry, a 1% border allowance and a common cross-camera pigment veto, the first six supply at most 74.6% colour with 35.0% repeated. All ten reach 87.7% and 68.9%. Of 1,024 masks, the best six containing the front for single observations use front, rear, right front oblique, left rear oblique, high and low. They reach 82.8% with 43.8% repeated. These are area-weighted upper bounds. The skin-colour test is tuned to Orla's light warm tones. Recheck it before cast transfer.

[Inspect the native cheek pair](http://127.0.0.1:5204/references/?person=orla&a=61873832484a4604915f8fc1a3b0386db13f350c3699d3c959aea8ffb560fe61&b=61873832484a4604915f8fc1a3b0386db13f350c3699d3c959aea8ffb560fe61&u=Cheek&v=Cheek&l=fine&r=obliqueFine). Across 14 separate 64 × 64 patches on front and rear, median fine-band correlation at the projected location was −0.007 against selected obliques and 0.001 against unused obliques. The same-image round trips were 0.936 and 0.941. Registration, pose, illumination and invented marks remain confounded. No individual pore location is verified. Predicting extra fields on the same native photos with `--profile landmarkTiles` moves the detailed six-camera outline from 89.56% to 89.61% and normals from 86.09% to 86.03%. Front foot normal agreement drops from 47.1% and 66.1% to 43.6% and 63.3%. Keep the extra checks, omit them from the default shape fit.

Worker timings for the six chosen outputs and their first predictions sum to 29.3 minutes, about $0.30 at $0.615/h. Ten total 49.9 minutes, about $0.51. These are lower bounds on a future successful run. They exclude loading, review, extra fields, accepted design creation and discarded images. Across all three recorded rentals the estimate is $4.316 of $10. All were terminated.

## Can we drop one profile?

[Four vs five on the same unused angle](http://127.0.0.1:5204/sculpt/?a=47df92e535678342aaf5ca96deac5eba1f78a2c6e1f259bc01cfbf691d49ea93&b=5fb1f781ef0808ce72b178ff163832b2d0eb3f7912018d57e668ccbeebd7114b&v=1) · [Five vs six](http://127.0.0.1:5204/sculpt/?a=5fb1f781ef0808ce72b178ff163832b2d0eb3f7912018d57e668ccbeebd7114b&b=7c126debd371323e0403e76e9cf4d5ea32c9413729f2486c8376804d31524349&v=1)

Use the head solver’s field integration and exterior extraction at 12 mm for all 502 subsets of the ten source views which contain the front and at least two others. The cameras are fixed, including estimates that depended on earlier views. Use a common 341-row sample of the ten original sensors to compare all fits. Those ten scores screen alternatives. They are in-sample, and the extra four photographs stay out of this ranking. The first screen took 139 s. The separate [colour subset comparison](http://127.0.0.1:5204/references/?person=orla&a=9b0da748d10eeb9d987314af6655982f19bfc204d4f980a93aa75e030b169ea0&b=9b0da748d10eeb9d987314af6655982f19bfc204d4f980a93aa75e030b169ea0&u=Front&v=Front&l=eligible&r=eligible&keepA=63&keepB=1023) holds the shape fixed instead.

The best outline scores for sizes three to seven form a nested sequence. Refit the cameras from scratch in that sequence at normal resolution, beginning with the user’s preferred front and left oblique. Use all four unused photographs to score these new builds. The checks are repeated engineering comparisons, with no claim of a blinded generalisation test.

| Count | Add | Ten-image coarse screen | Unused outline | Depth | Normals |
| --- | --- | ---: | ---: | ---: | ---: |
| 3 | Front, L 45, rear | 85.81% | 84.48% | 54.93% | 79.47% |
| 4 | Left | 86.25% | 88.47% | 54.62% | 82.42% |
| 5 | R 45 | 86.47% | 89.68% | 54.39% | 84.61% |
| 6 | High | 86.59% | 89.53% | 54.36% | 84.67% |
| 7 | Right | 86.35% | 89.61% | 54.32% | 84.76% |

Three has Euler characteristic −6. Four through seven have one exterior with Euler characteristic 2. At the finer local settings, the five-view trial reaches 89.52% outline, 54.74% depth and 85.01% normals. Four reaches 88.69%, 54.32% and 82.84%. The five-view face window agrees with 94.5% of the front outline and 91.9% of front normals. The six-view control with both profiles and no elevated view scores 88.2% and 89.0% on that face window. This comparison varies camera order too. Five looks useful for a first estimate. Neither result passes the arm and foot review.

```sh
export THRUM_OFFLINE=1
.venv/bin/python proof/83-body/h3_survey.py .cache/body83/sequence/orbit/order.json
.venv/bin/python proof/83-body/h3_sequence.py --profile landmarks --order front left45 rear left right45 high right --held capture48_left45 capture48_right45 capture48_left shot_orla_left135_back --out .cache/body83/sequence/short.json
.venv/bin/python proof/83-body/h3_closure.py .cache/body83/sequence/short.json --counts 3 4 5 6 7
.venv/bin/python proof/83-body/h3_closure.py .cache/body83/sequence/short.json --counts 4 5 --wrist .001 --detail 2 --out .cache/body83/sequence/short-head2.json
```

## Why the forearm creased

The same elbow sits at different apparent distances in different predictions. Estimate the limb centre from the hollow front and compare the expected surface depth with samples at the other views' wrist and elbow landmarks. Ignore low confidence, large residuals and occluded far joints. Subtract 80% of the discrepancy in the working point fields, tapering the change near the elbow and across the arm. Keep the original depth and normal fields for scoring. This is a motion estimate and an unlocked fit. The ordered surfaces are separate and unchanged.

On the 6 mm five-view grid, a correction across the full arm brought front normal agreement on the affected forearm from 71.4% to 99.8%. Moving the joints in the image as well reduced agreement on unused normals. The depth adjustment alone [introduced a shoulder ridge](http://127.0.0.1:5204/sculpt/?a=90dd5990dc88dd752c4767b093d6c04263e89a99ad54d924b4421eb544069383&b=5c781a648d6a621ed8de9b262edbb592dde2b310e85c75623289884631ef99ac&v=2&z=3&x=-.14&y=-.275). Limiting it to the forearm gives the following local fits with identical settings.

| Fit | Outline on four unused | Depth within 20 mm | Normals within 25° | Front forearm outlines |
| --- | ---: | ---: | ---: | ---: |
| [Five](http://127.0.0.1:5204/sculpt/?a=6913d4626edffe367e6a8ac91139122cf706bb601b17abdd3bd63a97efb295de&b=5c781a648d6a621ed8de9b262edbb592dde2b310e85c75623289884631ef99ac&v=0&z=5&x=-.242&y=-.046) | 89.73% | 54.75% | 86.50% | 96.1% / 95.3% |
| [Six](http://127.0.0.1:5204/sculpt/?a=84d23e866ec720eff789b387b67f557b117e1cf886b1043d4b4c0eed01894dce&b=5f6bb5076c5646cda916de9b4cdea3f4e6721ea467ddd959af40fbcfbb18dbc3&v=2) | 89.57% | 55.59% | 87.25% | 92.1% / 95.1% |

Both have one exterior with Euler characteristic 2. The five-view fit loses 9,591 front samples and shifts the median by 3.7 mm. A similar silhouette can hide a poor estimate of thickness. Inspect the [reverse of the hand](http://127.0.0.1:5204/sculpt/?a=6913d4626edffe367e6a8ac91139122cf706bb601b17abdd3bd63a97efb295de&b=5c781a648d6a621ed8de9b262edbb592dde2b310e85c75623289884631ef99ac&v=2&z=5&x=.33&y=.03) before choosing.

```sh
export THRUM_OFFLINE=1
.venv/bin/python proof/83-body/h3_motion.py .cache/body83/sequence/short.json --count 5 --use control range gentle both
.venv/bin/python proof/83-body/h3_localfit.py .cache/body83/sequence/short.json --count 5 --use elbows
.venv/bin/python proof/83-body/h3_localfit.py .cache/body83/sequence/orbit/order.json --count 6 --use elbows
```

## Check the closed mesh for crossings

A positive volume, two incident faces per edge, one component and Euler characteristic 2 did not exclude folds. With four observations the rear hand correction moved 79 front depths even though we had protected all locally front-facing triangles. A reverse-facing wrist patch was visible to the front camera. The two-scale audit detected the change. Now freeze the actual first-hit triangles too. [Inspect the protected hand](http://127.0.0.1:5204/sculpt/?a=22f4c83da1331ac0c98ecf50aa4f81f86ecbdc1cea11ec1309654de357dfeef2&b=3d94da71e8cb48c6faef01952e43e63f3fb4abacf22b883f5cef6978c78d8f18&v=0&z=7&x=-.343&y=.039).

The [crossing test](h3_intersections.cpp) reuses the project's triangle tree and finite-segment intersection tests. Count a pair once. For triangles with a common vertex, check the opposite edges. Shared edges and coplanar contact are excluded. [The step guard](h3_clearance.py) checks the initial extraction, outline fit, normal fit and both local detail levels. Reduce movement on both sides of a crossing, taper along the graph and check again. Test the wrist join separately. Reload the exported surface and retest. One independent diagnostic counts rays whose nearest triangle points away from the sensor. The ten-view fit retains one such sample in front and one behind. The test does not prove a continuous clearance margin.

| Views | Crossings before | Crossings after | Unused outline | Depth within 20 mm | Normals within 25° | Foot normals |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 3,746 | 0 | 88.99% | 54.48% | 85.32% | 56.80% |
| 5 | 1,649 | 0 | 89.71% | 54.95% | 86.87% | 59.63% |
| 6 | 844 | 0 | 89.56% | 55.63% | 87.56% | 60.05% |
| 10 | 447 | 0 | 87.90% | 57.63% | 86.58% | 54.25% |

Before uses the forearm correction. After includes clearance, wrist, palm and facial refinement. The last four columns use the same four photographic checks with no additional alignment. The views in the four- and five-camera trials arrive in a different order from six and ten. This compares complete recipes, including their calibration. A fifth photo is worth testing for shape. The advantage in mean outline over six is only 0.15 percentage point. Keep six when testing profile depth, and retain ten for visibility and colour. [Look at the ankles](http://127.0.0.1:5204/sculpt/?a=5c781a648d6a621ed8de9b262edbb592dde2b310e85c75623289884631ef99ac&b=b7f077595cba7e62783e0c93846a1576d04bbb72de9c20fcec3a566356e8992a&v=0&z=4&y=.374). One near the base of the shin is still pinched.

### Do the local predictions add evidence?

[Compare the rear of the hand](http://127.0.0.1:5204/sculpt/?a=48488abc0c6dc2c79925f42d8ae5ccc1d706fe4371c95032a3f9f075d65e14a9&b=3d94da71e8cb48c6faef01952e43e63f3fb4abacf22b883f5cef6978c78d8f18&v=2&z=6&x=.33&y=.03). Map the two predictions by 21 hand landmarks. Holding back each point in turn gave median transfer errors of 1.12 and 0.84 mm in their image planes at the assumed design height. Rotate normals by the rigid part of this correspondence. Reuse the head solver's area-weighted normal integration and orientation guard. Freeze the front hits during the reverse fit, including at double resolution. The reverse estimate changes the visible relief. Keep hand thickness and wrist joins marked as inferred. The same photographs supply the cropped fields, so no additional camera or colour sample has been introduced.

[The central face](http://127.0.0.1:5204/sculpt/?a=3d94da71e8cb48c6faef01952e43e63f3fb4abacf22b883f5cef6978c78d8f18&b=1f3a93e8bcd3d979d3f5c9af0f8b66ad2ad9b9462596da41cfc5de1c0e5cd3c3&v=0&z=6&x=.003&y=-.393) uses its own front prediction, tapering away before the neck. The doubled eyelid is much less visible. The five-view face window reaches 87.33% outline, 45.49% range and 87.46% normal agreement on other photos. This is limited evidence for fine geometry, especially near the nostrils. Each regional score includes every valid foreground pixel in landmark windows and counts missed samples against the fit. Occlusion can replace fingers with thighs in a window. Keep the full frames available to diagnose this.

```sh
export THRUM_OFFLINE=1
.venv/bin/python proof/83-body/h3_clearance.py .cache/body83/sequence/short.json 5c781a648d6a621ed8de9b262edbb592dde2b310e85c75623289884631ef99ac
.venv/bin/python proof/83-body/h3_intersections.py 5c781a648d6a621ed8de9b262edbb592dde2b310e85c75623289884631ef99ac 1f3a93e8bcd3d979d3f5c9af0f8b66ad2ad9b9462596da41cfc5de1c0e5cd3c3
```

## Review the shortlist

[Open all four candidates](http://127.0.0.1:5204/references/?orbit=1c72c41fa0a535d7910ac94c2ee53552279254d2fc24dd00c4f0fbc261fb092e). Choose a row and region, inspect the source photographs and follow a **vs** link to align both sculpts on an unused view. **Copy link** preserves the row, region and original rotation step. The newer study keeps the original ten-stage report intact. Its [pin](orbit-shortlist.json) refers to the same parent and a second seven-stage audit of 170,813,748 rays. Both reports and all original bytes are private. The gallery requires the local bank.

```sh
export THRUM_OFFLINE=1
.venv/bin/python proof/83-body/h3_shortlist.py --plan
.venv/bin/python proof/83-body/h3_shortlist.py
.venv/bin/python proof/83-body/h3_shortlist.py --check
```

The first candidate took 260 s and a second replay with saved inputs and a populated solver cache took 239.5 s. Both produced the same report. A cold restoration can take substantially longer. There are no new AI calls. Five successful photographs and their initial map predictions represent about 24.7 minutes of an A40 ($0.25). Six use 29.3 minutes ($0.30). These sums exclude setup, rejects and the extra crop predictions. The three closed rentals used an estimated $4.316 including earlier experiments. Treat the agreement scores as development checks. Repeated comparisons on those same four photos can influence choices. They remain distinct from the final two cast holdouts.

## What the feet reveal

[Five-view feet](http://127.0.0.1:5204/references/?orbit=5023ec80162c16d1d502b417185ce989f3331eda7f604ca1d2f92fea7dc69254&window=feet&fitCount=5&step=2) · [Six-view toes](http://127.0.0.1:5204/sculpt/?a=1df973eac11a355129f8c85042495975eb74c2e0729e62c20b195a8f72235051&b=3d7f0375082641732db023c1dade8100517d06d2efde0201b9ca62f0c5c7e71b&v=0&z=8&x=.06&y=.443) · [An unused angle](http://127.0.0.1:5204/sculpt/?a=1df973eac11a355129f8c85042495975eb74c2e0729e62c20b195a8f72235051&b=3d7f0375082641732db023c1dade8100517d06d2efde0201b9ca62f0c5c7e71b&v=10&z=5&y=.412) · [Failure underneath](http://127.0.0.1:5204/sculpt/?a=e09e8c67110e2d80596176c90dd97eca4dd9ab9c41967f914b4e52f7572f81d5&b=c63225a9cde91b1ba90e9f5a6e1ef8b7818d240411596bf340daf3bbb35132a8&v=0&z=4&y=.341&pitch=54)

The feet slope by 33–39 mm across their length in the five-view parallel fit. Correcting only the silhouette can fill over 99.9% of the front toe pixels and still square off the toes below. Reject that option.

Fit camera distance from the input joints, then use a shared multiplier of 0.75 on inverse distance for this comparison. The four other images have median foot landmark residuals of 9.0 mm instead of 17.2 mm for five inputs, 11.1 mm instead of 18.9 mm for six. Scale comes from the chosen 1.71 m height. These values depend on Orla's framing and pose.

Rebuild the lower legs on a 3.5 mm grid with 4 mm smoothing. Split the forefoot edges once. Use the head fitter on normals predicted from native front toe windows. Reuse its seam join at the shin. The join is inferred. Every original vertex above −530 mm remains unchanged. Each row uses the same fitted cameras and the same four unused photographs. Higher percentages mean closer agreement. Depth accepts 20 mm, normal direction 25°.

| Fit | Outline | Raw depth | Depth after shin alignment | Normals |
| --- | ---: | ---: | ---: | ---: |
| Five, original | 74.65 | 26.93 | 71.35 | 65.09 |
| Five, fitted feet | 84.08 | 22.75 | 67.73 | 76.42 |
| Six, original | 74.96 | 28.03 | 70.23 | 62.38 |
| Six, fitted feet | 84.42 | 25.49 | 71.82 | 75.73 |

Depth remains weak. The adjusted column uses one offset per image measured against the original shin outside the foot window. Show both scores. For five images the sole slopes fall to 10.7 and 10.5 mm. For six they fall to 15.2 and 14.3 mm. Five-view front toe agreement rises from 40.0% to 81.6% for depth and from 45.7% to 89.3% for normals. That front supplied the targets. Gaps, nails, the crease behind the ankle and the underside still need evidence.

The next test adds Low to each fitted body. Fix all vertices hit in previous views and solve the remaining degrees of freedom with fixed boundary conditions. Recheck the reloaded GLB against each protected parallel and perspective camera at 1× and 2×, including empty rays. With two earlier views protected, 14,535 points can move in the five-view fit. With all five protected, 2,135 move and mean unused normal agreement stays at 76.42%. Six gives 11,043 and 1,779 respectively. Keep the low photograph as a check for now. This tests a late addition. It does not settle whether Low would be useful earlier in the order.

```sh
export THRUM_OFFLINE=1
.venv/bin/python proof/83-body/h3_feet.py --plan
.venv/bin/python proof/83-body/h3_feet.py
.venv/bin/python proof/83-body/h3_feet.py --check
```

The [pinned report](orbit-feet.json) extends the shortlist. The prototype took 231.6 seconds and replayed from cache in 130.5 seconds. The final candidate took 205.6 seconds, replayed in 132.4 seconds and passed a 36.4 second independent audit. Its eight exported sole meshes and scores agree exactly with the prototype. No paid calls or retries.

## When exact locks go wrong

[Low third vs side third](http://127.0.0.1:5204/sculpt/?a=6c2f260ad2e2edc16ad44d7010fc3a403239b00f431e993b1123651d22f20270&b=69b1bb5d8edd2dd164c35ea7413a67eaf1a8b7802479aca52e9d643c22fb69be&v=2) · [Other rear angle](http://127.0.0.1:5204/sculpt/?a=6c2f260ad2e2edc16ad44d7010fc3a403239b00f431e993b1123651d22f20270&b=69b1bb5d8edd2dd164c35ea7413a67eaf1a8b7802479aca52e9d643c22fb69be&v=3) · [Incoming rear fitted with previous cameras protected](http://127.0.0.1:5204/sculpt/?a=c94ed4f4d612be943c43a0f9bcdf73ec69e1accebf1eba34ae08b1b3f55be321&b=620005527b5680e3010353474a203e43a2c36b7e3081fa089cf112fb3db6f109&v=4) · [A smoother section leaves a spike behind the ear](http://127.0.0.1:5204/sculpt/?a=16427dff78ee21373819acee81ba8cf1980a9d6b1d06ee0fba9f4338d916957b&b=a65ffca2fcac846b5abdca966e28be2e6e29975e89ddf351dd0fb78b70d7d57f&v=2&z=2.2&y=-.224)

Start with Front, L 45, Left, R 45, Rear and Low. Compare against moving Low to third. Both orders use the same six photographs. The prefix also determines some of the camera fits, so the change includes registration. In each trial the first step is the original open sheet. Step two proposes an opposite depth for every occupied front ray from the head field. Subsequent steps can change the unseen exit only. The first-hit triangle number, depth and empty pixels must remain identical in each earlier camera after export. The viewer reports changes in depth and normals even when no new silhouette pixel appears.

| Six observations, four other photos for scoring | Outline | Depth within 20 mm | Normals within 25° | Foot normals |
| --- | ---: | ---: | ---: | ---: |
| Low third | 83.70% | 50.18% | 67.04% | 35.82% |
| Left third, Low last | 85.70% | 51.55% | 72.34% | 35.82% |
| Rounded section, Low last | 84.79% | 50.78% | 71.34% | 30.67% |

Reject all three for sculpting. The rear surface freezes too early and profiles show sharp steps. The first fit limits the distance between front and back based on the width of the silhouette. A cross section through the skull at 744 mm above the camera origin had a proposed far depth of −152 mm. The limit moved the centre to −127 mm. The limit also overruled new observations, imprinting frontal features on the back of the head. The rounded version extends the rim harmonically, scales a rounded cross section and blends in visible measurements. It softens some steps but leaves a protrusion behind the ears. One depth interval per front ray also cannot separate an arm from the body where their projections overlap.

Each order passed an independent replay of 135,956,721 rays including empty pixels across six exported GLBs. A check at two finite resolutions says nothing about unseen views. A contact query using the groom's float32 segment routine reported 7,051 apparent crossings on the first paired control. Even the untouched open grid triggered 6,719. One pair used in [the tests](../../tests/test_h3_ordered.py) has disjoint projected interiors. The second test uses original GLB coordinates and signed volumes in double precision. It found zero transverse intersections on those meshes. Both tests exclude coplanar contact and shared edges. A separate [grid check](h3_closed_order.py) verifies the orientation, simple contour, oppositely wound paired triangles and strictly separated depths between the two surfaces.

```sh
export THRUM_OFFLINE=1
.venv/bin/python proof/83-body/h3_order_replay.py --plan
.venv/bin/python proof/83-body/h3_order_replay.py
.venv/bin/python proof/83-body/h3_order_replay.py --check
```

All inputs come from the selected private camera bank. The [order replay](h3_order_replay.py) calibrates both sequences with the original head passes, scores the three controls, reloads their GLBs and creates matched comparisons for the four other photos. Keep these controls for diagnosis.

A local replay with earlier camera stages cached and new closure work took 324.1 seconds. Rechecking the three exported sequences took 23.2 seconds. Zero paid calls or retries.

## Connected hollow and locked views

22 December 2026 · [Hollow vs rear addition](http://127.0.0.1:5204/sculpt/?a=10486b5f9b9a34372f19811f58caf62b477ceaf0a2bff3b7eb242b209b3e9e86&b=71f78526a95e09d6eac5fc7aaf00d986c682bd8b21222f470e8d3acd6e0fb551&v=2) · [Return to the front](http://127.0.0.1:5204/sculpt/?a=10486b5f9b9a34372f19811f58caf62b477ceaf0a2bff3b7eb242b209b3e9e86&b=71f78526a95e09d6eac5fc7aaf00d986c682bd8b21222f470e8d3acd6e0fb551&v=0) · [Oblique surface](http://127.0.0.1:5204/sculpt/?a=10486b5f9b9a34372f19811f58caf62b477ceaf0a2bff3b7eb242b209b3e9e86&b=71f78526a95e09d6eac5fc7aaf00d986c682bd8b21222f470e8d3acd6e0fb551&v=1&z=2.2&y=-.12) · [Check the head from another profile](http://127.0.0.1:5204/sculpt/?a=414a40d0a66172509a5b928cef3cdc8228f9de1a52ccf0f9b0205ff2e59b78df&b=a7499dda4fcdb48ec4e094b7c1a94455c5f63dc7bcf771eb478af8cbe48b2310&v=2&z=5.1&y=-.39)

The first GLB has 646,182 vertices, 1,275,500 triangles and one open component. It uses only the front image and native windows from that same image. It recovers 99.84% silhouette overlap, 99.09% agreement within 20 mm and 97.88% within 25° of the predicted normals. These are agreements with an estimated field. The surface does not reproduce every source pixel.

[Start the hollow](h3_opening.py) with the head exterior, silhouette, rim and normal operators. Cut a connected front from a private temporary volume. Keep the one-ring around visible faces so their vertex normals survive the cut. Reserve the uncovered remainder for the next image. The temporary back is a thickness estimate. It is absent from the open export.

[Grow the surface](h3_growth.py) by registering one incoming view against the exposed patch with the head registration solver. Fit the uncommitted region using the head extent and normal operators. The rear gets a tapered range update. Test the same float32 step against earlier camera hits and transverse intersections. Append the new faces without reordering earlier ones, including at ties. The last export includes inferred closure. Use **Support** to inspect the estimate. A vertex can contribute to a silhouette without agreeing with a depth prediction.

[Reopen the GLBs](h3_lock_audit.py) and compare the old vertex and triangle arrays, the saved normals at every visible triangle vertex and first-hit triangle IDs, depths and misses at 1× and 2×. Require one open component at the beginning, a closed oriented genus-zero surface at the end and no detected transverse crossing. These finite grids cannot certify other angles. The intersection test omits coplanar contact and shared edges.

For the three-photo run, adding Rear to Front and L 45 brought rear normal agreement from 3.6% to 87.9% at almost constant silhouette overlap. The earlier views survived all 52,295,766 sampled rays across the three exports. The silhouette of the five-photo result (adding Left and R 45) matches the three-photo result to the displayed precision on all four unused views. At most 0.578 mm separates a vertex in the five-view result from the closest three-view vertex. Vertices without range support fall from 239,547 to 190,737 of 847,037. Those observations support more of the model even when the shape barely moves.

Three is enough to close this version. It fails the head profile, wrist and foot reviews. The side of the skull inherits the frontier of the first observation. [Pushing a sharper ear into the free patch](http://127.0.0.1:5204/sculpt/?a=bd64475c511cd6b8b9f79cc10971e24c73009bf019a2c632abd65e33fe7ee4cf&b=20ad48caf556dea37274042c0a0ad48d6d5475ba4325bddf04a7618e47d0f978&v=1&z=9&y=-.411) carves a visible groove along the fixed region. Reject it. Keep the landmark calibration experiment separate. It uses other images before the first lock.

## Count the views that change a locked surface

[Step through eight orders](http://127.0.0.1:5204/references/?orbit=671e4ff62d69d1a5abb0262bd4e5f750d411faf85c4ac40661173f048c3a4825&lock=ten&shot=4). The first six start from the same front. The final two move the face in depth using sparse landmarks from later views before committing the first patch. Every input to that calculation counts. The joint control at the foot of the table can move any point at any time.

| Observations in order | Overlap | Depth | Normals |
| --- | ---: | ---: | ---: |
| Front, L 45, Rear | 87.35% | 53.30% | 78.39% |
| Same start, then Left and R 45 | 87.35% | 53.30% | 78.39% |
| Same five, then High and Right | 87.35% | 53.30% | 78.39% |
| Front, L 45, R 45, Rear | 87.22% | 54.02% | 78.93% |
| Same start, all ten | 87.22% | 54.02% | 78.93% |
| Both profiles early, all ten | 85.97% | 52.02% | 75.41% |
| Five, head calibrated from three side views | 88.45% | 51.05% | 80.44% |
| Four, head calibrated from both front obliques | 88.28% | 51.56% | 80.78% |

Means over the same four other photographs. Higher is better. Overlap is silhouette intersection over union. Depth within 20 mm and normals within 25° count misses. The photos share the generator, and all four have been inspected during development. Their depth origins are uncertain. None are the reserved characters.

After Front, L 45 and Rear, more than 99% of the area is already fixed. Ten views can constrain the appearance and expose errors, but an extra image cannot move an already committed ear. Setting head depth from landmarks improves the face outline and normal direction on the four checks while worsening depth. Check [the profile](http://127.0.0.1:5204/references/?orbit=671e4ff62d69d1a5abb0262bd4e5f750d411faf85c4ac40661173f048c3a4825&lock=offset&shot=5) for the residual seam. Try calibrating broad shape with a few photos before making any permanent surface decisions.

Run `THRUM_OFFLINE=1 .venv/bin/python proof/83-body/h3_locks.py --plan`. Use `--case three` for one ordered reconstruction, `--check` to audit the saved exports (186 seconds here), and no flags for the pinned full replay and viewer menu. `--candidate` writes a provisional address under `.cache/body83/sequence/orbit/` without moving the menu. A warm candidate took 763 seconds with other solves running. The check rereads the GLBs and the four control records. Each ten-view path checks 296,294,955 rays across the exports. The photo bank stays private. No requests, retries or fees.

## What should enter the first lock?

22 December 2026 · Orla only. The [ten saved steps](http://127.0.0.1:5204/sculpt/?walk=671e4ff62d69d1a5abb0262bd4e5f750d411faf85c4ac40661173f048c3a4825&step=1) start with a single photograph. The following separate trials estimate the body with several photographs before committing any triangles. Keep those budgets separate. These experiments remain outside the working sequence.

The common fit uses the head solver’s field, silhouette forces and normal integration. It starts at 6 mm with a smoothing radius of 1.30 cells and two refinement levels. It checks contacts on each grid, fits the wrists, hands and face, then aligns the first contour. At each step it tapers newly fitted displacement over 22 mm near the earlier surface. Restraint near a join can protect a conspicuous error. Check both profiles and the four excluded photographs. They come from the same generator and their ranges have an uncertain origin.

| Cameras used before step 1 | Unused outline | Depth within 20 mm | Normals within 25° | Calf edges over 42° |
| --- | ---: | ---: | ---: | ---: |
| Front, L 45, rear | 87.68% | 54.50% | 83.30% | 586 mm |
| Front, L 45, R 45, rear | 88.85% | 54.86% | 84.87% | 43 mm |
| Front, L 45, rear, left profile, R 45 | 89.62% | 54.39% | 86.38% | 21 mm |
| First row plus L 135 for legs | 88.41% | 54.60% | 83.20% | 307 mm |
| Second row plus L 135 for legs | 88.77% | 54.93% | 84.66% | 6 mm |
| Third row plus L 135 for legs | 89.41% | 54.10% | 85.38% | 0 mm |

The last three trials also change the camera projection and fit a local leg volume, so the difference cannot be attributed to the extra photo alone. Edge length sums both shins in a fixed height range at the assumed scale. It helps locate a fold. It cannot certify anatomy. The five-camera fit still has 520 mm of flagged edges behind one arm. [See the opposite profile](http://127.0.0.1:5204/sculpt/?a=1983e9b17ff3e1dce9142c51e14a68efe8337bac40ea52c182be3ed1ba8e4239&b=0dcadf9203e38356952b5dd387b01808b8b84591373388748def56c5439becbd&v=1&z=2.55&y=-.209). In a separate comparison before locking, adding the other side profile in place of a leg-only input removes most of the sharp edge. [Six and ten before locking](http://127.0.0.1:5204/sculpt/?a=95423b516457a784edbc8d2cd7de6dfabce19d18fed419db3052a14ae7ec4c75&b=160ac1de2f5c0e81b76c87f21a506b27dd2bc1e21c662b9321cb5972a709d3c1&v=0) still disagree around the wrists.

The first run produced individual records in `.cache/body83/sequence/orbit/locks/*-joint.json`. The user paused the independent replay and leg variants for viewer work. A final panel and full repeatability check remain open. No new quota or model is involved. When sculpt work resumes, plan first and use a named case for a targeted comparison.

```sh
export THRUM_OFFLINE=1
.venv/bin/python proof/83-body/h3_budget.py --plan
.venv/bin/python proof/83-body/h3_budget.py --case five
.venv/bin/python proof/83-body/h3_budget.py --case five --check
```

Omit `--case five` to run all six cases and compare the common checks. Check the printed cost before a longer replay. `h3_profile_check` holds the left, right and extra left cameras fixed using the same front landmarks. Measured chest projection relative to the abdomen is 1.77%, 3.13% and 1.87% of subject height. Correcting for the shoulder-to-hip slope still gives 1.77%, 3.34% and 1.96%. Treat the two sides as conflicting observations. The signed clothed design and H3 appearance also differ in identity, pose, clothing and camera.

Three smaller diagnostics are parked here. [Taper the cheek correction](http://127.0.0.1:5204/sculpt/?a=878c2bcc1279e9d598986830e54a307a15001b7d7a9df0d4e6f1ca34117333cc&b=e09fe390388df01a8ea3a10fece7024ed3ba8df2b862fd7d46de98f8efd12527&v=1&z=6&y=-.39&x=.065) instead of changing the whole face. [Inspect the wrist transition](http://127.0.0.1:5204/sculpt/?a=0b150ee471f2c72c4e0f0c2bd7886ea1cddf17334a188d8e32127f64ca8495ac&b=9b913e14d92c51a89594ce67e70c8fbdcc907e3affa509560d5a42b650ec7756&v=1&z=6&x=.257&y=.039) after relaxing only the hand edge. Compare rear depth weight and rear outline separately with `h3_leg_subset.sweep` on the six level cameras. A zero normal suppresses range and normal votes while keeping the rear grid bounds and outline. Test those fits on the same unused toe windows, both with the original depth origin and the frozen shin offset. None of these diagnostics promotes a new sequence.

## Check the incoming view before advancing

22 December 2026 · The [audit](h3_review_quality.py) stops on **step 1, Front**. The preserved camera rays can be identical across exports even when the first sculpt misses the reference. All 45 later comparisons of earlier error maps are byte-identical in the ten-step experiment. This includes the errors below.

| Registered front sample | Valid rays | Missing hits | Depth ≤1 mm | ≤5 mm | ≤20 mm | Normals ≤5° | ≤10° | ≤25° |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Whole frame | 645,092 | 289 | 60.08% | 91.97% | 99.09% | 66.31% | 89.22% | 97.88% |
| Head window | 84,136 | 55 | 43.39% | 92.08% | 98.87% | 42.29% | 87.93% | 98.30% |

The full silhouette has 832 missed and 201 outside pixels. The valid field excludes some of the rim, so it has a smaller missed count. Depth is in model millimetres. Angles compare the visible triangle with the predicted normal. Missing valid rays count as failures in both columns. The head sample uses all valid pixel centres inside the saved 1,536 × 2,048 colour window, which maps to a 372 × 496 rectangle on the front scoring grid. It includes some neck. The comparison uses the registered full-frame fields throughout. The independently predicted crop helps inspect detail but supplies no independent geometry truth.

The first left oblique reaches only 93.56% outline overlap. The earlier front already protrudes into its background. Even filling every missing pixel would cap this camera at 96.61% while retaining the front triangles. Recheck the camera and the first surface before accepting a second view. Do not equate front agreement with correct depth in profile.

### Reproduce the decision

Use the [published ten-step exports](#count-the-views-that-change-a-locked-surface) and the original private observations. The first command checks the exact prefix up to the named GLB record. Its expected exit status is **1** here. Running with `--gate` alone checks in the published order and stops at the same front. Use the prefix check before accepting another view. It reloads each export in turn and does not read later photographs to decide the current one. A perfect sampled match still needs visual checks for likeness, joins and missing coverage.

```sh
THRUM_OFFLINE=1 .venv/bin/python proof/83-body/h3_review_quality.py --gate --prefix 0a650e64f666e901c5c1102316fe10755e93b4c747233f92125ccadacfe2d282
THRUM_OFFLINE=1 .venv/bin/python proof/83-body/h3_review_quality.py --build
THRUM_OFFLINE=1 .venv/bin/python proof/83-body/h3_review_quality.py --check
```

The latter commands restore and verify [the pinned diagnostics](orbit-quality.json) for historical inspection. The complete run reopened ten GLBs in ten registered and four excluded cameras, compared each numeric result with the original measurements and reproduced 140 maps in about 30 seconds. No new solve, inference, AI calls or rental. The ten-step trial remains available even when the production check fails. The bands reveal the error distribution. None is a pass threshold for an exact match.

### The next camera decision

The [head sequence](../80-surface/third.py) went front, left 45°, high, right 45°, left, right, rear, left 135°, right 135°, below the jaw. This body trial tested a different order with the rear fourth. By then 99.81% of the final area was already fixed. Test the earlier head order on the same body inputs only after the first-view problem is resolved. Preserve the comparison with the same four excluded photos.

The current low view aims at −135° yaw and −35° pitch, behind the shoulder. It cannot settle the underside of the chin. Retain the low rear for inspection and request a low frontal camera with the head neutral for that question. Check that the jaw, throat and upper neck are actually visible before treating it as evidence. This view has not been captured.

The front colour source has 5,632 × 8,448 pixels. The full-frame predictions have 682 × 1,023. The 1,364 × 2,046 registered front interpolates the fields and resamples the silhouette from colour. This creates no new measurement of eyelids or fingers. The solver can also use smoothed and local estimates. Compare a larger **model input** on the same front with the default input and its existing native windows, holding the scoring grid and camera fixed. Check model support, memory and cost first. A sharper estimate can still invent detail. Prefer one colour frame per angle while testing this.

## Can both normal estimates be right?

22 December 2026 · Open [the conflict map](http://127.0.0.1:5204/sculpt/?conflict=1&crop=1&field=normal&light=36&mode=normal&page=inputs&qa=4cf070b3facf242d130a928593ab746a45d2d254f20907d7e6347638b649308b&region=head&source=normal&step=1&walk=671e4ff62d69d1a5abb0262bd4e5f750d411faf85c4ac40661173f048c3a4825&x=0.002652727272727362&y=-0.3939539393939394&z=4.3) or [the measurements](http://127.0.0.1:5204/sculpt/?conflict=1&crop=1&field=normal&light=36&mode=normal&page=inputs&panel=details&qa=4cf070b3facf242d130a928593ab746a45d2d254f20907d7e6347638b649308b&region=head&source=normal&step=1&walk=671e4ff62d69d1a5abb0262bd4e5f750d411faf85c4ac40661173f048c3a4825&x=0.002652727272727362&y=-0.3939539393939394&z=4.3). Gold marks pixels where the predicted directions differ by more than 10°. At these pixels no single unit normal can be within 5° of both directions. Teal means that individual ray could satisfy both. Reconstructing one continuous surface through many such rays is a stronger constraint. Dark pixels are outside this comparison.

| Front window | Shared pixels | Misses | Within 5° of whole | Within 5° of crop | Within 5° of both | Over 10° apart |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Head | 351,830 | 33 | 42.30% | 23.35% | 4.34% | 44.85% |
| Hand on viewer’s left | 164,025 | 277 | 71.35% | 39.75% | 35.50% | 18.79% |
| Hand on viewer’s right | 165,509 | 255 | 63.80% | 20.64% | 15.75% | 16.70% |
| Foot A | 245,343 | 0 | 46.10% | 3.81% | 0.11% | 43.56% |
| Foot B | 241,294 | 0 | 54.09% | 4.26% | 0.11% | 44.35% |

The [script](h3_review_detail.py) reuses the [original crop study](h3_local.py) for the head, hands and feet of each incoming view. Restrict the comparison to warm-colour pixels with usable predictions from both sources after the study’s four-pixel erosion. Project the first visible triangle of the reloaded GLB at each 768 × 1,024 crop pixel centre, keeping the recorded camera and axes. Test both predictions on exactly this sample, counting misses against both. The five windows can overlap and include nearby surfaces. The head includes neck and shoulders. The separate registered target uses another grid and population. Compare the two columns **within** this table.

On the front head, at most 55.15% could pass both direction checks simultaneously. The observed 4.34% leaves substantial error even among compatible measurements. The two estimates share a photograph. The fit has also used local information. These comparisons cannot select the true shape or prove that a sharper crease is genuine. A crop can change the model’s assumed perspective or the broad form. Recheck camera, silhouette and detail independently before adopting a crop as a constraint. Keep a single colour image per angle for the next measurement.

The same [replay commands](#reproduce-the-decision) now reproduce all 140 error maps and 50 prediction comparisons in about 53 seconds offline. The earlier whole-frame and fixed-window links remain reproducible.
