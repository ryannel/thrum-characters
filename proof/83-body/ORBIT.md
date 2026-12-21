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
