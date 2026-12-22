# Which pose gives us a usable turn?

**Start with Open hands.** Use the unshaped MakeHuman HM08 body at its default stance with the original shoulder, elbow and wrist positions. Its upper arms are 39.6° from down and its elbows bend 46.9°. Rotate each forearm about its long axis by 55° in the direction in [this drawing](http://127.0.0.1:5204/references/?person=orla&poses=586b4e7987ce9303afcaeed3203004e6c3cd28ede38d655123906b8eefbf5877&a=77d443d7679a3d17ea6128bbbc4861439e7cf0ca9e061722783da7ed474d6077&b=8eeed542ee853a01126731e391836924c4212f9d3055545f5d17fb32b84f09bb&region=Fit&u=Front&v=Front&l=guide&r=guide). Fan the fingers up to 12° at the knuckles, preserving the original flexion. Use a single pose throughout. Moving an elbow to rescue one side view changes the surface we are trying to lock.

The [profile test](http://127.0.0.1:5204/references/?person=orla&poses=586b4e7987ce9303afcaeed3203004e6c3cd28ede38d655123906b8eefbf5877&a=fe5ca2f0af2beb748d9652171cbe4f233138673f53c178347aaf4da5ed44fc22&b=77d443d7679a3d17ea6128bbbc4861439e7cf0ca9e061722783da7ed474d6077&region=Fit&u=Left&v=Left) rules out my initial straighter pose. The forearm hides much of the waist. The stock bend makes room. [Opening the fingers](http://127.0.0.1:5204/references/?person=orla&poses=586b4e7987ce9303afcaeed3203004e6c3cd28ede38d655123906b8eefbf5877&a=77d443d7679a3d17ea6128bbbc4861439e7cf0ca9e061722783da7ed474d6077&b=8eeed542ee853a01126731e391836924c4212f9d3055545f5d17fb32b84f09bb&region=Hand&u=Front&v=Front) gives a useful front without losing that clearance. The [raised A](http://127.0.0.1:5204/references/?person=orla&poses=586b4e7987ce9303afcaeed3203004e6c3cd28ede38d655123906b8eefbf5877&a=8eeed542ee853a01126731e391836924c4212f9d3055545f5d17fb32b84f09bb&b=156db005cdd21f8ac4b36216e2d80a3680e9cfeb5042f5d0061d6f33ef716583&region=Torso&u=Left&v=Left) clears more of the abdomen, but moves the crossing up near the lower chest and decreases the front image scale. The [T pose](http://127.0.0.1:5204/references/?person=orla&poses=586b4e7987ce9303afcaeed3203004e6c3cd28ede38d655123906b8eefbf5877&a=8eeed542ee853a01126731e391836924c4212f9d3055545f5d17fb32b84f09bb&b=4594d953dd7b0a0d19e7c4ae62d146198c98b23f740191fc417eb094b092f670&region=Fit&u=Front&v=Front) gives the clearest profile and costs almost a third of the front’s linear samples in the current frame. The rig here has a generic build. Recheck all distances and occlusions on the generated adult figure.

## Where the guidance agrees

- [MakeHuman](https://static.makehumancommunity.org/assets/creatingassets/makeclothes/introduction.html) documents its standard A-pose for making clothes. That establishes the default. Its suitability for these views is a separate measurement.
- [Triplegangers](https://triplegangers.com/blog/technology/full-body-scan-library-pt1-bacs) uses roughly 45° arms, some bend and open fingers in its character base pose. [Epic](https://dev.epicgames.com/documentation/metahuman/metahuman-stylized-character-character-geometry-and-rig-creation) favours relaxed shoulders with palms toward the legs for the MetaHuman reference pose. Our forearm turn is a deliberate capture compromise. Check for muscle activation and retain a separate rigging decision.
- [Artec](https://www.artec3d.com/learning-center/3d-body-scanner) calls out fingers, elbows and underarms and recommends extra angles in the recesses. A [published scanning protocol](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0262296) used separated feet and about 90° arm abduction for maximum visibility under the arms. Fixed image area changes that tradeoff. [Chiu and colleagues](https://shura.shu.ac.uk/16994/1/Chiu%20Effect%20of%20different%20standing%20poses%20on%20whole%20body%20volume%20acquisition.pdf) also found that measured volume depends on posture. None of these sources establishes the best H3 camera plan.

## What the camera actually sees

| Pose | Hidden torso at 90° | Waist | Hip | Front height at map size | Front gaps |
|---|---:|---:|---:|---:|---:|
| Straight arms | 24.81% | 29.47% | 10.11% | 946 px | 8/8 |
| Stock A | 17.19% | 10.33% | 0% | 946 px | 4/8 |
| Open hands | 17.15% | 10.54% | 0% | 946 px | 8/8 |
| Raised A | 14.62% | 0% | 0% | 882 px | 8/8 |
| T pose | 0.31% | 0% | 0% | 661 px | 2/8 |

The overlay measures where the first surface changes from trunk to arm on **identical rays** at 682 × 1,023. Orange includes other body occlusions outside the scored trunk. Triangle groups come from majority arm and hand weights. Height bands are approximate fractions down the rest body. The trunk spans 22–55%, waist 33.5–43.5% and hip 43.5–55%. The other hand can disappear entirely behind the nearer one in profile. A finger gap needs two visible distal bones and at least three contiguous background pixels along the projected chord between their midpoints. The narrowest front gap on Open hands is about five pixels. A centre gap says nothing about the webbing near the finger roots.

At 5,632 × 8,448 the front uses 5,112 × 7,814 px. A perfectly fit frame of the same area could improve linear sampling by less than 1% in front or from the four proposed tilted positions. A level 45° camera could theoretically gain 18% around a 0.48 width-to-height ratio. In profile the upper bound is 69% at 0.23. Such a narrow frame is fragile to yaw, arm changes and model limits. Keep 2∶3 for the first front. Test a narrower portrait frame on a profile only after verifying the actual figure. Framing gains are theoretical and cannot restore detail lost inside a predictor.

## Which cameras earn their cost?

[Compare the chin](http://127.0.0.1:5204/references/?person=orla&poses=586b4e7987ce9303afcaeed3203004e6c3cd28ede38d655123906b8eefbf5877&a=8eeed542ee853a01126731e391836924c4212f9d3055545f5d17fb32b84f09bb&b=8eeed542ee853a01126731e391836924c4212f9d3055545f5d17fb32b84f09bb&region=Cheek&u=Low+L&v=Low+L&l=baseTen&r=tiltTwelve) · [Crown](http://127.0.0.1:5204/references/?person=orla&poses=586b4e7987ce9303afcaeed3203004e6c3cd28ede38d655123906b8eefbf5877&a=8eeed542ee853a01126731e391836924c4212f9d3055545f5d17fb32b84f09bb&b=8eeed542ee853a01126731e391836924c4212f9d3055545f5d17fb32b84f09bb&region=Face&u=Top+L&v=Top+L&l=baseTen&r=tiltTwelve) · [Soles](http://127.0.0.1:5204/references/?person=orla&poses=586b4e7987ce9303afcaeed3203004e6c3cd28ede38d655123906b8eefbf5877&a=8eeed542ee853a01126731e391836924c4212f9d3055545f5d17fb32b84f09bb&b=8eeed542ee853a01126731e391836924c4212f9d3055545f5d17fb32b84f09bb&region=Feet&u=Low+L&v=Low+L&l=baseTen&r=tiltTwelve) · [Hands](http://127.0.0.1:5204/references/?person=orla&poses=586b4e7987ce9303afcaeed3203004e6c3cd28ede38d655123906b8eefbf5877&a=8eeed542ee853a01126731e391836924c4212f9d3055545f5d17fb32b84f09bb&b=8eeed542ee853a01126731e391836924c4212f9d3055545f5d17fb32b84f09bb&region=Hand&u=Front&v=Front&l=tiltTen&r=tiltTwelve)

**Test twelve before ordering more.** Keep the eight level cameras at 45° yaw intervals. Add the front diagonals at yaw ±45°, elevation −55° and rear diagonals at ±135°, elevation +55°. This is a geometric proposal for one fixed pose. The **Original 10** has just one high front and one low rear at 35° elevation magnitude. **Tilted 10** spends four images on steep shots and drops the two level rear diagonals. The thumbnails include the union of the plans so that a camera can inspect a surface that the selected plan misses. A coloured overlay is never a generation input.

| Plan | Less visible hand | Under chin | Crown | Soles | Underarm band |
|---|---:|---:|---:|---:|---:|
| Original 10 | 97 / 82 | 58 / 54 | 75 / 49 | 73 / 13 | 95 / 81 |
| Tilted 10 | 99 / 64 | 100 / 99 | 100 / 95 | 100 / 86 | 93 / 65 |
| Eight level + two low at ±25° yaw + one high rear | 99 / 85 | 100 / 100 | 100 / 50 | 100 / 93 | 100 / 93 |
| Tilted 12 | 100 / 92 | 100 / 99 | 100 / 95 | 100 / 90 | 96 / 89 |

Values are percentages of template area with **one / two** useful cameras, rounded. Pink marks zero observations, gold one and teal at least two. The [camera screen](h3_pose_plan.py) tests 191 combinations at 8–12 views, keeping the four cardinal directions fixed. Each triangle centre must be visible by a continuous, orthographic ray through the posed surface and face within 60° of the camera. We sum the corresponding rest areas to avoid rewarding stretch. The chin, crown, underarm and soles are anatomical windows on HM08. Inspect the mask as well as the numbers. A 100 here can hide small gaps, triangle discretisation and invisible surfaces outside the window. Two views do not prove stereo correspondence or independent detail.

Perturbing all four inclined cameras by common yaw and elevation errors of −6°, 0° and +6° leaves the twelve-view plan with at least 88% of each hand, 87% under the chin and 85% of the crown seen twice. Separately, a stricter 50° incidence limit on the nominal cameras reduces those figures to 53%, 65% and 62%. That is a substantial limitation for texture. The 25° low-yaw variant improves underarm coverage but loses some hand coverage. Eight level views alone poorly cover the soles. Additional low or high shots should close a measured gap on the generated body. Before freezing a count, test the actual angles, effects of foreshortening, camera fit and whether a withheld view improves the sculpt.

## Replay

Run from the root with the viewer on port 5204. The first two commands use only the CC0 template and local code. The last checks the local signed sheet against the planned monochrome guide. None rents a GPU or calls an image model.

```sh
THRUM_OFFLINE=1 .venv/bin/python proof/83-body/h3_pose_plan.py
THRUM_OFFLINE=1 .venv/bin/python proof/83-body/h3_pose_review.py
THRUM_OFFLINE=1 .venv/bin/python proof/83-body/h3_source_lease.py plan --rig
```

[Review checks](h3_pose_browser.py) exercise the local links, marks, pose changes and six viewport sizes. Use **Mark a spot**, leave a note and choose **Copy link**. Share the URL with a reviewer who has the same local bank. The grey guide suppresses facial features. The [signed clothed four-view sheet](REALISM.md) alone supplies likeness. Keep coverage and photographic lighting in the prompt. Recheck the face, shoulder roll, fingertip gaps, legs, colour and both fields on the returned picture. This study makes no change to the hollow mesh or any lock.


## When the pose becomes the body

22 December 2026. **Reject the first guided front.** [Signed and returned faces](http://127.0.0.1:5204/references/?person=orla&a=e1500060353774322cdf16159c74497290ba22641c4b762b8ea0773cd5b08303&b=ff75d332a56021fda3231f743bc0528892f73e28a878a6f4a11b3909d3ee2e27&u=Front&v=Front&region=Face) · [Whole figure](http://127.0.0.1:5204/references/?person=orla&a=e1500060353774322cdf16159c74497290ba22641c4b762b8ea0773cd5b08303&b=ff75d332a56021fda3231f743bc0528892f73e28a878a6f4a11b3909d3ee2e27&u=Front&v=Front&region=Fit) · [Hand](http://127.0.0.1:5204/references/?person=orla&a=ff75d332a56021fda3231f743bc0528892f73e28a878a6f4a11b3909d3ee2e27&b=ff75d332a56021fda3231f743bc0528892f73e28a878a6f4a11b3909d3ee2e27&u=Front&v=Front&region=Hand&l=guide&r=colour) · [Outline](http://127.0.0.1:5204/references/?person=orla&a=ff75d332a56021fda3231f743bc0528892f73e28a878a6f4a11b3909d3ee2e27&b=ff75d332a56021fda3231f743bc0528892f73e28a878a6f4a11b3909d3ee2e27&u=Front&v=Front&region=Fit&l=colour&r=deviation) · [Exact prompt](http://127.0.0.1:5204/references/?person=orla&a=ff75d332a56021fda3231f743bc0528892f73e28a878a6f4a11b3909d3ee2e27&b=ff75d332a56021fda3231f743bc0528892f73e28a878a6f4a11b3909d3ee2e27&u=Front&v=Front&region=Fit&l=guide&r=colour&prompts=1). These links refer to one full-length image. The signed sheet was the only appearance input. The first input was the grey Open hands guide including the whole silhouette and lighting cues from the surface. The prompt lost the open-eye constraint from the [earlier controls](DIRECT.md#checking-high-resolution-settings). Both eyes closed. There is no pupil registration. Approximate lid positions place the viewer and lighting windows, with no identity measurement. The cheek difference is about 0.56 stops and the temple difference 1.94. Reject the directional lighting too.

The guide and proposed outlines overlap by 98.28% at 1,024 × 1,536, with no refit. At 31.5% and 35% down the body the central spans are 14.85% and 14.43% of height on HM08 and 14.92% and 14.55% on the returned image. The signed panel's green top spans 19.09% and 16.94% of the hair-to-foot height there. These are visible widths. Clothing, arm position and hair confound an anatomical comparison. The close agreement with the guide is evidence that it is also supplying proportions.

At 682 × 1,023 all ten projected distal finger midpoints hit the figure. The eight clear chord runs range from 2.95 to 25.24 px, so one narrowly misses the three-pixel screen. From the widest initial opening in the first half of the 45–71% height interval down to the knee proxy the narrowest leg gap is 50 px. These are colour tests with fixed guide probes. The toes still touch. No predictions or geometry were commissioned for a rejected face.

Replay with `THRUM_OFFLINE=1 .venv/bin/python proof/83-body/h3_rig_review.py --check`. The [evidence](rig-evidence.json) pins the raw image digest, full input pair, graph, measurements and local view. The [capture](h3_rig_front.py) verifies the signed design, the diagram from the rig, graph and receipt. Preserve `.cache/body83/realism/rig48` and the signed design bank. The dry plan and this check need no inference.

### Which GPU fits the current graph?

| Observation | 47.6 MP render time | Estimated execution cost | Whole rental |
| --- | ---: | ---: | ---: |
| [A100 80 GB pair](H3-IMAGE.md) | 174 and 177 s | $0.102 and $0.104 | $0.443 for two |
| [A40 48 GB edits](REALISM.md) | 295–301 s | $0.050–0.051 | $0.141 and $0.143 for the two isolated leases |
| A40 48 GB pose and sheet | 282.673 s | $0.048 | $0.123 for one |

A single 22 December observation during step five showed 48,222 MiB in use and 100% utilisation on the A40. This includes cached allocations. ComfyUI stages the INT8 text encoder, INT8 DiT and FP16 decoder. Neither minimum VRAM nor the effect of offload can be read from that sample. The [A40](https://www.runpod.io/gpu-models/a40) at $0.615/h including disk is the cost baseline. The [5090](https://www.runpod.io/gpu-models/rtx-5090) has 32 GB. At the observed secure rate of $1.415/h with disk it would need to finish the same job in under 123 s to beat this execution cost. A 48 GB L40S at $1.115/h needs under 156 s. These are break-even times, with no claim about speed on those cards. Actual jobs used different references. Recheck regional stock and prices. Keep setup, review and transfer in the spend estimate.

One capacity refusal was verified empty before the eventual placement. One submission and zero generation retries. The provider confirmed deletion. Nine rentals to date cost an estimated $5.957 of $10. To reproduce the ledger run `THRUM_OFFLINE=1 .venv/bin/python proof/83-body/pod_spend.py --closed`.


## Separating pose from appearance

[Pose, likeness and image order](../../.agents/skills/minimax-h3-image/POSE.md) traces the still model, edit instructions, Civitai graphs and the different input order used by a pose adapter. The base model gives the guide an ordinary reference slot. A written assignment does not exclude geometry in that picture.

The [joint drawing](h3_pose_lines.py) projects the same Open hands pose and camera as the previous trial. It keeps hand and foot silhouettes, shoulder, elbow, wrist, pelvis, knee and ankle joints and coarse head orientation. It omits torso contours, face shape and model shading. The [single base-model control](h3_framed.py) uses the complete signed four-view sheet first and the drawing second. It restores the open-eye instruction. The prompt asks for a photograph in even light with opaque blue coverage. There is no separate portrait or previously generated identity.

This compares two recipes. Input order, guide content and wording all change together. Keep the 5,632 × 8,448 canvas, seed 12345, six simple LCM steps and original three weights fixed. The 1,024 × 1,536 guide and the signed sheet both reach the vision encoder and VAE. Their roles are inferred from the text. No LoRA, video checkpoint or text expander.

```sh
THRUM_OFFLINE=1 .venv/bin/python proof/83-body/h3_source_lease.py plan --take bones
THRUM_OFFLINE=1 .venv/bin/python -m unittest tests/test_body_pose.py tests/test_body_source_lease.py
```

These checks make no requests. The [controller skill](../../.agents/skills/thrum-runpod/SKILL.md) explains how to identify a live lease. Require confirmed rate, region, cap and stop before sending anything. Keep the approved sheet and the exact submitted graph in the private bank.


### Signed sheet and joint drawing

22 December 2026. **Keep the joint drawing as a pose candidate. Reject the skin.** [Signed face](http://127.0.0.1:5204/references/?person=orla&a=e1500060353774322cdf16159c74497290ba22641c4b762b8ea0773cd5b08303&b=d366f8355c49d5b2903439314da97edee30fca0de5e3092c457355616cad9074&u=Front&v=Front&region=Face) · [At the signed pixel scale](http://127.0.0.1:5204/references/?person=orla&a=e1500060353774322cdf16159c74497290ba22641c4b762b8ea0773cd5b08303&b=d366f8355c49d5b2903439314da97edee30fca0de5e3092c457355616cad9074&u=Front&v=Front&region=Face&native=1&Z=0.16571429) · [Both recipes](http://127.0.0.1:5204/references/?person=orla&a=ff75d332a56021fda3231f743bc0528892f73e28a878a6f4a11b3909d3ee2e27&b=d366f8355c49d5b2903439314da97edee30fca0de5e3092c457355616cad9074&u=Front&v=Front&region=Fit) · [Actual inputs and prompt](http://127.0.0.1:5204/references/?person=orla&a=d366f8355c49d5b2903439314da97edee30fca0de5e3092c457355616cad9074&b=d366f8355c49d5b2903439314da97edee30fca0de5e3092c457355616cad9074&u=Front&v=Front&region=Fit&l=guide&r=colour&prompts=1) · [Fingertips](http://127.0.0.1:5204/references/?person=orla&a=d366f8355c49d5b2903439314da97edee30fca0de5e3092c457355616cad9074&b=d366f8355c49d5b2903439314da97edee30fca0de5e3092c457355616cad9074&u=Front&v=Front&region=Hand&l=guide&r=colour) · [Stock outline](http://127.0.0.1:5204/references/?person=orla&a=d366f8355c49d5b2903439314da97edee30fca0de5e3092c457355616cad9074&b=d366f8355c49d5b2903439314da97edee30fca0de5e3092c457355616cad9074&u=Front&v=Front&region=Fit&l=colour&r=deviation).

| Check | Shaded body first | Signed sheet first, joints second |
| --- | ---: | ---: |
| Eyes | Both closed | Both open, 301 px between pupils |
| Unfitted overlap with stock body | 98.28% | 85.21% |
| Width at 31.5% and 35% down the body | 14.92%, 14.55% | 16.08%, 15.29% |
| Distal gaps at least three pixels wide | 7 of 8 | 7 of 8 |
| Narrowest distal gap | 2.95 px | 2.95 px |
| Narrowest leg gap after the initial opening | 50 px | 28 px |
| Cheek and temple differences | 0.56, 1.94 stops | 0.56, 1.64 stops |
| Darkest neck below cheek level | 1.01 stops | 1.54 stops |

The guide fixes the projected hands well enough that every projected distal finger midpoint still hits. Both hands show nails. The blue pelvic patch climbs to the navel and grows from 37,867 to 50,564 colour samples on the 1,364 × 2,046 check. The earlier central widths moved toward those of the approved clothed sheet. Hair, pose, clothing, height and shadow all confound a comparison of widths. The legs, shoulders and eye region diverge from HM08. No drawing or generic body enters the sculpt as evidence.

The signed smile and cheek colour have weakened. The eyelids are open and the mouth is nearly level. There is little convincing variation on the cheeks or brow. On the [earlier colour test](REALISM.md), less than 0.04% of samples on each cheek and chin meet the local warm-mark test, and 0.60% on the nose. These values describe contrast only. The signed sheet has insufficient resolution for this 200 px spacing test. Its own [light screen](h3_metrics.py), centred on the rounded 387, 170, 50 px ruler, reports differences of 0.40 and 0.69 stops across cheeks and temples, in the same direction. Both generated images exaggerate that bias. The unchanged sheet and returned PNGs stay private. No field predictions for either rejected image.

```sh
THRUM_OFFLINE=1 .venv/bin/python proof/83-body/h3_framed.py bones --check
THRUM_OFFLINE=1 .venv/bin/python proof/83-body/h3_rig_review.py --check
THRUM_OFFLINE=1 .venv/bin/python proof/83-body/h3_framed_review.py --check
```

[Evidence](bones-evidence.json) and [publisher](h3_framed_review.py). Replay the shaded control first to restore the earlier comparison record. One 279.648 s still, no retries, $0.114 estimated for 11.2 min on the Montréal A40 including setup and download. Provider deletion confirmed. Total $6.071 of $10 after ten rentals. The [next wording test](h3_exposure.py) keeps this graph, order, pose, seed and both images fixed. It changes the photographic brief, the instruction to preserve complexion and the lower patch placement together.


## Does asking for frontal fill help?

[Signed sheet and capture](http://127.0.0.1:5204/references/?person=orla&a=e1500060353774322cdf16159c74497290ba22641c4b762b8ea0773cd5b08303&b=d6b289ae9bad9bad48bbabe8951a868bf9c361d76d3a30363c588c51428e9e04&u=Front&v=Front&region=Face) · [Both at signed scale](http://127.0.0.1:5204/references/?person=orla&a=e1500060353774322cdf16159c74497290ba22641c4b762b8ea0773cd5b08303&b=d6b289ae9bad9bad48bbabe8951a868bf9c361d76d3a30363c588c51428e9e04&u=Front&v=Front&region=Face&native=1&Z=0.16194805) · [Previous vs frontal fill](http://127.0.0.1:5204/references/?person=orla&a=d366f8355c49d5b2903439314da97edee30fca0de5e3092c457355616cad9074&b=d6b289ae9bad9bad48bbabe8951a868bf9c361d76d3a30363c588c51428e9e04&u=Front&v=Front&region=Face) · [Whole bodies](http://127.0.0.1:5204/references/?person=orla&a=d366f8355c49d5b2903439314da97edee30fca0de5e3092c457355616cad9074&b=d6b289ae9bad9bad48bbabe8951a868bf9c361d76d3a30363c588c51428e9e04&u=Front&v=Front&region=Fit) · [Submitted wording](http://127.0.0.1:5204/references/?person=orla&a=d6b289ae9bad9bad48bbabe8951a868bf9c361d76d3a30363c588c51428e9e04&b=d6b289ae9bad9bad48bbabe8951a868bf9c361d76d3a30363c588c51428e9e04&u=Front&v=Front&region=Fit&l=guide&r=colour&prompts=1)

**Reject for likeness and texture.** In both direct 47.6 MP captures the colouring across the cheeks and nose fades, the eyes are pale and the smile loses its lift. The second keeps traces of brows. Both preserve open eyes and the pose. Neither gets a depth or normal request.

| Trial | Between pupils | Forehead | Temples | Cheeks | Neck | Narrowest distal gap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Joint drawing | 301 px | −0.558 | −1.644 | −0.564 | −1.542 | 2.95 px |
| Frontal fill | 308 px | −0.622 | −1.363 | −0.584 | −1.355 | 2.95 px |

Skin readings are in stops, right relative to left in the image. Neck compares the dark patch with the cheeks. Skin tone and form can both affect them. Gaps use the 682 × 1,023 predictor grid. The camera, joint drawing, whole sheet, seed, model files and sampler are unchanged. [The prompt](h3_exposure.py) now requests illumination from directly behind the camera and below the chin. It also changes the backdrop, complexion and coverage language. The trial compares those instructions together. The stronger wording was insufficient. It does not isolate a causal lighting effect.

The bottom patch moves down 17 rows on a 2,046 px image. Its area falls from 50,564 to 48,982 pixels. Its shape and effect on predicted relief remain unverified. The colour alone is enough to reject this front.

One submission, no retry. Inference took 282.659 s. The Montréal A40 was deleted after 10.9 minutes at $0.615/h including disk, about $0.112. Running total $6.183 of $10. To reproduce without inference, restore the original files and the two earlier viewer records first.

```sh
THRUM_OFFLINE=1 .venv/bin/python proof/83-body/h3_exposure.py axis --check
THRUM_OFFLINE=1 .venv/bin/python proof/83-body/h3_framed_review.py --take axis --check
```

## What changed in her face?

[See the exact inputs](http://127.0.0.1:5204/references/?person=orla&a=e1500060353774322cdf16159c74497290ba22641c4b762b8ea0773cd5b08303&b=d6b289ae9bad9bad48bbabe8951a868bf9c361d76d3a30363c588c51428e9e04&u=Front&v=Front&region=Face&faces=bfdf3441e8ec774355e0ba2801720fed94c85161e0889378cb2921ef32e3b411&prompts=1) · [Where the samples fall](http://127.0.0.1:5204/references/?person=orla&a=e1500060353774322cdf16159c74497290ba22641c4b762b8ea0773cd5b08303&b=d6b289ae9bad9bad48bbabe8951a868bf9c361d76d3a30363c588c51428e9e04&u=Front&v=Front&region=Face&faces=bfdf3441e8ec774355e0ba2801720fed94c85161e0889378cb2921ef32e3b411&areas=1) · [Read both submitted prompts](http://127.0.0.1:5204/references/?person=orla&a=d366f8355c49d5b2903439314da97edee30fca0de5e3092c457355616cad9074&b=d6b289ae9bad9bad48bbabe8951a868bf9c361d76d3a30363c588c51428e9e04&u=Front&v=Front&region=Face&faces=bfdf3441e8ec774355e0ba2801720fed94c85161e0889378cb2921ef32e3b411&prompts=1) · [Offline measurement](h3_face_fidelity.py)

The user flagged the smooth face twice. The signed sheet and the pose drawing were the only inputs to both of those fronts. Neither prompt mentions freckles. The four-view sheet contains 49.88 px between the front pupils. The two much larger faces lose broad colour variation as well as tiny marks.

Measure the signed photo without resampling. Use level eyes and round the spacing to 50 pixels. Area-sample each larger face to the same grid for the comparison alone. The shared viewer still loads each original PNG. Inspect 15 × 13 pixel boxes over the bridge of the nose, cheeks and forehead. Compare median redness (Lab a*) on the nose and the mean of both cheek medians to the forehead. For local contrast, read the 95th percentile of the mean of four green-channel neighbours two pixels away minus the centre. This is measured in 8-bit intensity levels. Recheck all boxes at nine placements within ±2 pixels. Screen left and right refer to the displayed image.

| Input | Nose redness | Cheek redness | Left contrast | Right contrast | Forehead contrast |
| --- | ---: | ---: | ---: | ---: | ---: |
| Signed | 8.19 | 4.45 | 4.25 | 4.32 | 4.00 |
| Joint drawing | 3.02 | 2.70 | 1.71 | 0.94 | 1.28 |
| Frontal fill | 4.02 | 3.48 | 3.03 | 1.55 | 1.59 |

The signed nose differs from the forehead by 7.69–8.28 across placements. Both proposals stay below 4.67. Cheek redness overlaps under a shift. Neither measurement is an identity score. Lighting, compression, surface orientation and noise can produce a dark or red response. Never use these scores to position a freckle, build relief or reward stronger spots. Look at the native photograph, the expression, coverage and measured lighting before deciding.

**Check the input list.** Open **Prompt & inputs** to see each picture in submission order, then click a thumbnail to open the exact file. For two generated fronts select **Compare prompts**. Gold marks changed sentences. The **Samples** button toggles the four locations on frontal colour photos. Copy link retains the report revision and the full comparison state. New records rebuild earlier subsets so an old issue keeps its original options.


## Does a face crop help?

[Submitted text and all three inputs](http://127.0.0.1:5204/references/?person=orla&a=e1500060353774322cdf16159c74497290ba22641c4b762b8ea0773cd5b08303&b=cc6aebdae68962eee5438bef78ccba7a5b92fbf17b1bb91328fd3051c74a0830&u=Front&v=Front&region=Face&faces=00c08eab1084d5ab2dfe7087832afe725d1c4300fe3cea20fe76d6274d27b79e&prompts=1) · [Exactly what changed](http://127.0.0.1:5204/references/?person=orla&a=d6b289ae9bad9bad48bbabe8951a868bf9c361d76d3a30363c588c51428e9e04&b=cc6aebdae68962eee5438bef78ccba7a5b92fbf17b1bb91328fd3051c74a0830&u=Front&v=Front&region=Face&faces=00c08eab1084d5ab2dfe7087832afe725d1c4300fe3cea20fe76d6274d27b79e&prompts=1) · [Signed face](http://127.0.0.1:5204/references/?person=orla&a=e1500060353774322cdf16159c74497290ba22641c4b762b8ea0773cd5b08303&b=cc6aebdae68962eee5438bef78ccba7a5b92fbf17b1bb91328fd3051c74a0830&u=Front&v=Front&region=Face&faces=00c08eab1084d5ab2dfe7087832afe725d1c4300fe3cea20fe76d6274d27b79e) · [Native detail](http://127.0.0.1:5204/references/?person=orla&a=e1500060353774322cdf16159c74497290ba22641c4b762b8ea0773cd5b08303&b=cc6aebdae68962eee5438bef78ccba7a5b92fbf17b1bb91328fd3051c74a0830&u=Front&v=Front&region=Face&native=1) · [Body and pose](http://127.0.0.1:5204/references/?person=orla&a=e1500060353774322cdf16159c74497290ba22641c4b762b8ea0773cd5b08303&b=cc6aebdae68962eee5438bef78ccba7a5b92fbf17b1bb91328fd3051c74a0830&u=Front&v=Front&region=Fit)

**Reject the capture.** The extra face condition brings the irises closer to the signed colour. The freckling across the nose and cheeks is still absent. The corners of the mouth flatten. A few lashes remain. The pose remains usable for a trial. The left/right difference across the cheeks reaches 0.605 stops, and the neck is 1.372 stops below the cheek reference. The tightest finger gap is 2.95 px on the predictor grid in both hands. The image fails before shape prediction.

The [extra picture](h3_focus.py) is the original RGB rectangle from (259, 50) to (515, 306), exclusive at the high end. The whole sheet remains first and the joint drawing second. The sole extra sentence binds the third picture to the first subject. The 256 × 256 native crop raises effective spacing at each encoder input to roughly 200 pixels **by resampling the same 50**. It cannot supply lost positions of tiny marks. At matched scale the new measurements are 4.69 nose, 3.83 cheeks, 2.26 and 1.31 left and right contrast and 1.57 forehead contrast. The nose range across offsets is 4.27–5.69. Read [the protocol](#what-changed-in-her-face) before comparing. The result is one seed and one subject.

One covered direct front, no retries. A capacity refusal was verified against the provider before another placement. The returned graph and all input bytes matched. The environment package lists match the frontal fill trial. Inference took 300.719 s. The Montréal A40 was deleted after 11.2 minutes. At $0.615/h including disk, that is about $0.115 for this trial, $6.297 cumulative. The estimates use unrounded durations.

Restore the controls and run from the project root. `CHROME` points to the local Chrome executable. The last check uses a fresh browser context with loopback requests only.

```sh
THRUM_OFFLINE=1 .venv/bin/python proof/83-body/h3_focus.py focus --check
THRUM_OFFLINE=1 .venv/bin/python proof/83-body/h3_framed_review.py --take focus --check
THRUM_OFFLINE=1 .venv/bin/python proof/83-body/h3_face_fidelity.py --check
THRUM_OFFLINE=1 .venv/bin/python proof/83-body/h3_face_browser.py --trial focus --browser "$CHROME"
```

[Exposure receipt](focus-evidence.json) · [Measured records](face-colour.json) · [Browser check](h3_face_browser.py). These checks reproduce the UI from private saved captures with no fresh AI calls.


## Does softer coverage solve the map edges?

[Open the direct tests, mask checks and first hollow](COVERS.md). The revised waist looks better. Upper edges still register in the torso normal prediction. A clearly visible change in the normal map at a colour boundary can occur without any physical change. Verify the camera, report both direction and depth, and use the exact same pixels as a colour control before trusting the relief.
