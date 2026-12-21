# Orla from the direct turn

**Current decision, 21 December 2026.** Keep [Single](http://127.0.0.1:5204/references/?person=orla&a=1ce4df4ad56afa6a72541cf063a3dfa5da32dcbcd6b2a775af2b47b5e79a9510&b=1ce4df4ad56afa6a72541cf063a3dfa5da32dcbcd6b2a775af2b47b5e79a9510&region=Hips&u=Anatomy&v=Single&free=1) as the clearest rear wording candidate. Check the [soft transition](http://127.0.0.1:5204/references/?person=orla&a=cfae75d0584b21b04f977904a3c8b5d15235eb86d1d4aa523fd361dbc137fc04&b=cfae75d0584b21b04f977904a3c8b5d15235eb86d1d4aa523fd361dbc137fc04&u=Original&v=Single&region=Hips&free=1&l=textureMargin&r=textureMargin) before judging its value for textures. The [ten-camera trial](http://127.0.0.1:5204/references/?person=orla&a=aabf397add7c367d99fa2e2cd4ad8925585bd81660ff9ece393b6b044145c502&b=aabf397add7c367d99fa2e2cd4ad8925585bd81660ff9ece393b6b044145c502&u=Front&v=Right&free=1) and the [first two matched fits](http://127.0.0.1:5204/references/?person=orla&a=874c0059f89c393f6277b746f0d4d45b3083d416b98e9ec36c59f078d312e18c&b=eb85408c08f6e9031c1cc9510ce2c0222723de5896e12bba68ea170ee485e91e&u=L+45&v=L+45&l=volumeNormal&r=volumeNormal) still use Original. Neither fit is suitable for production. See [measurements](h3-evidence.json), [cost](H3-TURN.md#rental-and-provenance) and [offline replay](#replay).

The later 47.6 MP front called Low was generated from the supplied Ciara portrait and a build description. Every camera in that trial uses this one front directly. The signed sheet, the earlier direct four below and Low are distinct sources. “Low” in the camera selector means the request from below. It does not designate a second front.

[Design vs profile](http://127.0.0.1:5204/references/?person=orla&a=e1500060353774322cdf16159c74497290ba22641c4b762b8ea0773cd5b08303&b=fff38dc38660b972cdd892c996336793ebbf23e7cb9e76f1daa5a9931ade3e4d&u=Left&v=Left) · [Hair removal](http://127.0.0.1:5204/references/?person=orla&a=fff38dc38660b972cdd892c996336793ebbf23e7cb9e76f1daa5a9931ade3e4d&b=3e2508843bd75c0d1bea794af9de336e20e3bbe4507dc032007317366135ea78&region=Face) · [Full prompt history](h3_turn.py) · [Earlier camera controls](H3-TURN.md)

This branch uses the approved clothed sheet for the body and the supplied fictional adult portrait for the requested change of likeness. The turn and athletic edit are proposals. The earlier neutral form changed the build and is retired as a source of shape, lighting, poses and inspection targets. No human template supplies the following measurements.

## Decisions

1. **Keep the direct four as a design comparison.** One base H3 Image edit, the original clothed sheet first and the supplied portrait second. The 7,168 × 3,072 sheet preserved the broad shape across front, left oblique, profile and rear. The wrists nearly touch the thighs. The eyelids and brows retain hair. Each [panel](h3_panels.py) keeps the native pixels with white side margins for the measurement camera. The four panels count as one inference.
2. **Reject a continuation sheet.** The [second row](http://127.0.0.1:5204/references/?person=orla&a=67944be7f60a028b8a4716e736e06a7df7be3b5dcaf97c0a4f75fe3e79e5b43f&b=a1b00eb6601b709c4ae866e77a91164e66363d6e5673e0a311f5d077bfebd7c8&u=Sheet&v=Sheet) was meant to supply two rear obliques, right profile and right front oblique. Its first and last panels repeat the rear and front, and the background gained spurious texture. Keep the requested layout in the receipt. No measurements or geometry from these panels.
3. **Request a change to the actual subject.** The original direct front alone conditions the athletic edit. Describe continuous bare brow ridges, bare pink lid margins, an open low A-pose, palms facing forward, rounded deltoids, a defined waist and strong hips and thighs. The 3,328 × 4,992 frame has clear hands and bare brows. Some dark lid margin, forehead reflection and uneven light remain. The right side reads 0.50 stops darker across three pairs of regions. Its 190 px pupil spacing is a manual review measurement. Changed facial and body proportions remain a design decision.

## Why the blue ridge matters

[Inspect the controlled normal change](http://127.0.0.1:5204/references/?person=orla&a=fff38dc38660b972cdd892c996336793ebbf23e7cb9e76f1daa5a9931ade3e4d&b=fff38dc38660b972cdd892c996336793ebbf23e7cb9e76f1daa5a9931ade3e4d&region=Waist&l=spot&r=control) · [Depth change](http://127.0.0.1:5204/references/?person=orla&a=fff38dc38660b972cdd892c996336793ebbf23e7cb9e76f1daa5a9931ade3e4d&b=fff38dc38660b972cdd892c996336793ebbf23e7cb9e76f1daa5a9931ade3e4d&region=Waist&l=spot&r=controlZ) · [Reported torso](http://127.0.0.1:5204/references/?X=0.04668932204838849&Y=0.05659570830127382&a=5a877071f3d4e45f8d9f51ae1e7a08d8f4e44553a9aad8a611144976f5967895&b=5a877071f3d4e45f8d9f51ae1e7a08d8f4e44553a9aad8a611144976f5967895&person=orla&r=nearNormal&region=Torso&x=0.04668932204838849&y=0.05659570830127382)

In a second copy of the exact torso crop, [add one opaque disk](h3_colour.py) on clear abdominal skin, keeping spatial variation in brightness. No object, clothing or displacement is added. Re-run both predictors on the pod. This changes chromaticity and intensity together. It cannot establish the model's internal classification of the mark.

On the first direct front the median change at the test boundary was **3.12°** against 0.69° in distant foreground. The 90th percentile was 7.74°. Aligning global scale and offset on distant pixels alone gives **2.125%** vs 0.472% of the original 1st–99th percentile depth span. This is a relative scale, without a metric depth guarantee. Some of the change reaches well outside the disk. In the actual image, chords across the upper pigment turn 4.96° vs 3.43° nearby. At the lower boundary they turn 10.39° vs 3.57°. This last measurement includes any real curvature and a visible shaded edge in RGB. Only the added disk isolates an appearance change on fixed geometry.

## Separating hue and brightness

[The two inputs](http://127.0.0.1:5204/references/?person=orla&a=1a5ee71f24d60249d8a804c22401b0effa72325e3107d2f2f882e149b270e91c&b=1a5ee71f24d60249d8a804c22401b0effa72325e3107d2f2f882e149b270e91c&u=Coverage&v=Coverage&l=before&r=colour) · [The resulting differences](http://127.0.0.1:5204/references/?person=orla&a=1a5ee71f24d60249d8a804c22401b0effa72325e3107d2f2f882e149b270e91c&b=1a5ee71f24d60249d8a804c22401b0effa72325e3107d2f2f882e149b270e91c&u=Coverage&v=Coverage&l=control&r=controlZ) · [Equivalent dark disks](http://127.0.0.1:5204/references/?person=orla&a=1a5ee71f24d60249d8a804c22401b0effa72325e3107d2f2f882e149b270e91c&b=1a5ee71f24d60249d8a804c22401b0effa72325e3107d2f2f882e149b270e91c&u=Hue&v=Hue&l=before&r=colour) · [The two heads of the study](http://127.0.0.1:5204/references/?person=orla&a=f867ffd3e8799f0a7478a4c82adb98811e969d99c413febbf121d4f5392580cc&b=1a5ee71f24d60249d8a804c22401b0effa72325e3107d2f2f882e149b270e91c&u=Hue&v=Hue&l=control&r=control)

[Eight additional inputs](h3_probe.py) cover two fronts with a repeat, a dark grey test spot, a light blue spot and a neutral version of the original coverage. Run the same normal and point predictors at the original 768 × 1,024 torso grid. [Measure changes](h3_sensitivity.py) within about 3 px of the edge. For each comparison, align depth scale and offset on distant foreground, excluding the intervention. A stricter common foreground mask removes weak and grazing pixels, so depth percentages differ slightly from the original viewer above. Depth units below are percent of the original 1st–99th percentile span.

| Test at boundary | First sheet normal | First sheet depth | 48 MP normal | 48 MP depth |
| --- | ---: | ---: | ---: | ---: |
| Repeat exactly | 0° | 0% | 0° | 0% |
| Add dark blue disk | 3.12° | 2.20% | 2.35° | 1.48% |
| Add equally dark grey disk | 3.97° | 2.64% | 2.99° | 1.29% |
| Add blue tint at original luminance | 2.39° | 1.47% | 2.01° | 1.36% |
| Compare the two dark disks directly | 2.60° | 0.36% | 2.03° | 0.45% |
| Change actual opaque blue to equally dark grey | 2.54° | 0.58% | 2.50° | 0.69% |

Equal luminance means within 0.005 on a linear 0–1 scale using sRGB primaries. It need not match whatever representation the model uses. In the last row, the 48 MP lower boundary shifted by 3.82°, upper by 1.84° and distant pixels by 0.46°. Colour alone can change predictions. The model's concept of material is unknown. A neutral dark covering is also a strong cue. Keep the original blue for reliable segmentation and treat predictions around it as uncertain. Never present these differences as real changes in body shape.

## The first sculpt

[Compare hard exclusion and gradual filtering](http://127.0.0.1:5204/references/?person=orla&a=7a8a79181743d1a99ed952ed83fc3206bcd9c75320988b4148d3b213e97f7613&b=7a8a79181743d1a99ed952ed83fc3206bcd9c75320988b4148d3b213e97f7613&region=Torso&l=guardNormal&r=broadNormal) · [Turn the clay](http://127.0.0.1:5204/sculpt/?a=51bf41cbfbc24569772af0ae1cdbe40a7da946d708d3dd4c43f3e0ff3774d8d6&b=879a77c7cd11c56aed137f3eed5904f3d25f8ff1a18d2fced5fc298e45afa18b&z=2.7&y=-0.20&source=normal) · [Unused left oblique](http://127.0.0.1:5204/sculpt/?a=dd9c6bad18b66b19e547f886b7c017b2c1a7a75027b33d1999565fbbaaaef873&b=879a77c7cd11c56aed137f3eed5904f3d25f8ff1a18d2fced5fc298e45afa18b&v=1&mode=errors&source=mask)

[The adapter](h3_body.py) feeds the [Phase 1 solver](../../pipeline/sculpt/job.py) using only the photographic panels. Scale comes from an assumed 1.71 m height. Fit a shared front and left silhouette proxy. Convert relative point ranges with their vertical extent and allow a single plane per used image to compensate for tilt. Check the direction of both predicted normal axes against the depth gradients. Zero depth in each used view comes from median visible overlap with the original intersection. No per-region offset fitting. The oblique contributes neither pixels nor camera adjustments. It is an unseen view of the same generated sheet, with its own pose errors.

The 8 mm grid run on the pod CPU took 10.1 s for four stages, before transfer. At each stage load the exported GLB again, project into the original cameras and measure on the same full reference masks.

| Three fit views | Unused outline overlap | Upper edge / nearby | Lower edge / nearby |
| --- | ---: | ---: | ---: |
| Silhouettes | 78.21% | — | — |
| All valid fields | 80.02% | 1.842 / 1.291 | 0.617 / 0.576 |
| Exclude blue and 10 px | 80.00% | 1.080 / 1.310 | 0.495 / 0.393 |
| Gradual filtering | 80.01% | 0.968 / 1.088 | 0.403 / 0.494 |

Last two columns give median absolute second depth differences in mm along a 10 px chord across the colour edge, with the same test repeated 13 px to either side. They compare discretised surfaces and do not imply submillimetre accuracy. Hard exclusion cuts an obvious circular region out of the updates. [Gradual filtering](h3_colour.py) interpolates coarse estimates through a strip on either side of the border. Report all blue and its margin as untrusted for support. Coarse estimates inside blue can still bias shape. Pressure in the source silhouette cannot be undone by this filter.

The gradual transition reduces the visible border without a clear loss in unused overlap. The original seed extrudes the arms across the torso, the fingers and face have little useful shape and the feet disagree. No stage is approved.

**A smoother mesh can be less accurate.** Compare the [unprocessed and filtered response to the extra mark](http://127.0.0.1:5204/references/?person=orla&a=bd81873b77eecbd7f3608850ac9de4b562f3fbb1100a4412bd3bb5ace123108b&b=bd81873b77eecbd7f3608850ac9de4b562f3fbb1100a4412bd3bb5ace123108b&u=Blue&v=Filtered&l=control&r=control&free=1). The original clear abdomen gives the target for this one intervention. On the first sheet median normal error rose from 3.12° to 3.73° as depth residual fell from 2.20% to 2.00%. On the larger front normal error rose from 2.35° to 3.95° and depth fell from 1.48% to 1.26%. The prediction on clear skin is a baseline for colour sensitivity, with no anatomical ground truth.

### Using depth earlier

[Clay](http://127.0.0.1:5204/sculpt/?a=d5bb0a346a9e4412b5398f08cd35667852ba87713209db032540e6cdbdb1370b&b=1ac0a50c493f58aaf5a0e173175b9dbcc1865a63f33c3ce94594266e3e45d43d&v=1&z=2.1&y=-0.18&source=normal) · [Outline errors](http://127.0.0.1:5204/sculpt/?a=d5bb0a346a9e4412b5398f08cd35667852ba87713209db032540e6cdbdb1370b&b=1ac0a50c493f58aaf5a0e173175b9dbcc1865a63f33c3ce94594266e3e45d43d&v=1&mode=errors&source=mask) · [Surface normals](http://127.0.0.1:5204/references/?person=orla&a=7a9ee54798485461512412b5e0d19578cbe30593b0804aec74230d42ec902efb&b=7a9ee54798485461512412b5e0d19578cbe30593b0804aec74230d42ec902efb&region=Torso&l=broadNormal&r=volumeNormal)

Trim excess volume in front of reliable depth rays before extracting the mesh. Limit removal to 43% of the inferred thickness in any one view, cap it at 12 cm and reduce it at grazing angles. Use the same range calibration and the same five refinement steps. This experiment on the original sheet took 15.44 s including the other stages. The unused outline improved from 80.01% to 85.64%. Excess pixels fell from 39,216 to 20,288, with 5,412 missing instead of 344. A through-line at chest height is much less visible. The cuts can leave steps at the shoulder and streaks along the forearm. One connected component still includes false connections.

### Single-camera pilot

The [athletic fronts](http://127.0.0.1:5204/references/?person=orla&a=998f055adfb4951cb96e0854404645bd1be60e76ad7e923bac45b11b710d2b36&b=2eae738265fbd3fc2efabcaabc8bf8865345081765758432cdd73268710888da&region=Face) took 108 and 330 seconds of GPU time in separate draws. Eye spacing rose from 190 to 323 px and standing height from 4,543 to 7,675 px. The larger front shows a dark lash line, a partially raised lower patch and a 0.66 stop side difference. The marked [45° failure](http://127.0.0.1:5204/references/?person=orla&a=3c87a84ab957f593291dcebc25431a064fbb1f3a7b0b2b61fd3a093cce027446&b=3c87a84ab957f593291dcebc25431a064fbb1f3a7b0b2b61fd3a093cce027446&u=Front&v=L+45&free=1) turns the head, keeping both hands and feet almost frontal. Estimated joint yaw is −0.6° with a 0.2° change when omitting wrists. The side reads 85.9°. The rear is visibly mottled. Exclude the oblique from any 45° validation or fit.

### Checking high-resolution settings

[Same 47.6 MP canvas, two seeds](http://127.0.0.1:5204/references/?person=orla&a=ff0258efe9b1c67c90aacc1283a48b1d6a0aeeaf1d69fcc5afb6b0ffb67500ae&b=ff0258efe9b1c67c90aacc1283a48b1d6a0aeeaf1d69fcc5afb6b0ffb67500ae&u=Euler&v=New+seed&free=1&z=5.262304675481986&Z=5.262304675481986&x=-0.03217189610086186&X=-0.03217189610086186&y=-0.35636485806396706&Y=-0.35636485806396706) · [Hands at 1∶1](http://127.0.0.1:5204/references/?person=orla&a=ff0258efe9b1c67c90aacc1283a48b1d6a0aeeaf1d69fcc5afb6b0ffb67500ae&b=ff0258efe9b1c67c90aacc1283a48b1d6a0aeeaf1d69fcc5afb6b0ffb67500ae&u=Euler&v=New+seed&free=1&native=1&region=Hand) · [Canvas size](http://127.0.0.1:5204/references/?person=orla&a=ff0258efe9b1c67c90aacc1283a48b1d6a0aeeaf1d69fcc5afb6b0ffb67500ae&b=ff0258efe9b1c67c90aacc1283a48b1d6a0aeeaf1d69fcc5afb6b0ffb67500ae&u=Euler&v=16+MP&free=1)

The [48 MP report](https://www.reddit.com/r/StableDiffusion/comments/1xw9oja/the_minimax_h3_image_is_a_beast_at_ultrahigh/) uses this [20 MP workflow](https://huggingface.co/buckets/n8te0/diffusion/tree/Minimax-H3-Image-20MP/Minimax-H3-Image-20MP.json) at a larger size. Its edit path uses a Lanczos resize to the output aspect and area on a 32 px grid. The graph defaults to seed 77 and the text branch. Its [author](https://www.reddit.com/r/StableDiffusion/comments/1xt9ocv/minimax_h3_image_20mp_workflow/) also reports visible noise at high zoom. A claim of an optimum at 48–56 MP needs testing on the same task.

[Audit the submitted graphs](h3_quality.py) from the output back to the inputs. Change one item per row from Euler. Every row uses the same rear prompt, the same base INT8 weights, FP16 VAE, six simple steps and one direct front. Measure unsaturated backdrop on each side of the scalp at a common 1,600 px frame width. Subtract a Gaussian blur of σ 5 px and report the RMS of grey residuals in code values out of 255. This catches speckled paper. It does not measure pores.

| Change from Euler | Seed | Output MP | Seconds | Background RMS | Correlation to Euler residual |
|---|---:|---:|---:|---:|---:|
| Baseline | 12345 | 47.6 | 274 | 3.80 | 1.00 |
| Spectral plus texture | 12345 | 47.6 | 331 | 5.53 | 0.86 |
| Cropped and reduced input | 12345 | 47.6 | 229 | 3.17 | 0.89 |
| Smaller output canvas | 12345 | 16.6 | 88 | 1.05 | 0.28 |
| Change seed | 12346 | 47.6 | 271 | 1.15 | 0.35 |

The front itself reads 0.99. Reusing its exact seed and canvas produced a repeating pattern in these edits. Changing only the seed sharply reduced the pattern, with some changes to fingers and skin. This does not isolate a mechanism or establish that a neighbouring seed will generally work. Use separate recorded seeds for the source and camera passes. Hold the camera seed fixed for paired comparisons. Inspect source and result at native size for residual noise and identity drift.

The [single original portrait test](http://127.0.0.1:5204/references/?person=orla&a=cf8c553178f5325d7050bc587848d1f06029c49db739c78d3497a173472dcc9f&b=68dfa50c57f15854b9232be2dd9c254e4bab6f4ed366308d5f7bb40afb7cf3b0&region=Face) bypassed all earlier H3 outputs. Both eyes disappeared with the short request for hairless brows and lashless lids. Reject this image regardless of any predicted landmarks.

### Isolating the linked sampler

[Euler and LCM on the same hand](http://127.0.0.1:5204/references/?person=orla&a=8df3d9c02ef2bc687ae9d580daddb04eb1155e20a615fd2bf16811c691245827&b=8df3d9c02ef2bc687ae9d580daddb04eb1155e20a615fd2bf16811c691245827&u=Euler&v=LCM&free=1&native=1&region=Hand) · [Back detail](http://127.0.0.1:5204/references/?person=orla&a=8df3d9c02ef2bc687ae9d580daddb04eb1155e20a615fd2bf16811c691245827&b=8df3d9c02ef2bc687ae9d580daddb04eb1155e20a615fd2bf16811c691245827&u=Euler&v=LCM&free=1&native=1&region=Torso)

The [source workflow](https://huggingface.co/buckets/n8te0/diffusion/tree/Minimax-H3-Image-20MP/Minimax-H3-Image-20MP.json) and the ComfyScript LCM branch share the INT8 convrot DiT and encoder, FP16 VAE, positive conditioning with a reference latent, BasicGuider, Simple at six steps and denoise 1 and SamplerLCM with 1.10 to 0.90 noise and no clipping. Prompt expansion is off. The source defaults to 20 MP, seed 77 and AVIF. Our 2:3 rear already has the target dimensions, so no input resize is needed. It uses seed 12346 and lossless PNG. In the portrait-only case the guide stays at portrait aspect and the output is taller. The official conditioning node internally resizes each reference separately for the vision encoder and VAE.

On the rear, changing only Euler to LCM reduced RMS from 1.145 to 0.792 and sampling time from 271 to 258 seconds. The mottling on the wrist eased. Many of the back marks disappeared. Neither picture can establish the position of a freckle on a part of the back missing from the original front.

The optional audit reads the downloaded workflow strictly as data. It requires SHA-256 `35457ef5f4cf4c9d87dcfc7c2983fe3fe935f6fa4a484abe617f63c37c6a6bde`. The usual offline replay has no dependency on this example. Verify the saved graph connections as well as the sampler widgets.

```sh
THRUM_OFFLINE=1 .venv/bin/python proof/83-body/h3_quality.py --workflow .cache/body83/workflow20.json --samplers
```

### Can independent photographs help the sculpt?

[Compare cameras](http://127.0.0.1:5204/references/?person=orla&a=8b8cb4f3497ba92e553d03cebee54207472a9ede474882db87c18f0ae49db515&b=8b8cb4f3497ba92e553d03cebee54207472a9ede474882db87c18f0ae49db515&u=Front&v=L+45&free=1) · [Hold out the improved oblique](http://127.0.0.1:5204/sculpt/?a=2947754792a114f4e64b7e17e2a5068e30cc22fb51bb1db24353eef7f420677f&b=8b04a3256a36cb500b0497bbaee01013dc04b2891a32314cf112df0f45b75bfc&v=1&mode=errors&source=mask) · [Check reloaded geometry](http://127.0.0.1:5204/references/?person=orla&a=a1fd6be446cd503f191c506c88d28a72c86f9e24380fc08d4ca58fc4ef03d23b&b=a1fd6be446cd503f191c506c88d28a72c86f9e24380fc08d4ca58fc4ef03d23b&u=L+45&v=L+45&l=normal&r=volumeNormal)

A rotating floor cue moved the whole figure, including the feet. Joints read 47.7° yaw and 3.6° pitch. Omitting wrists changed yaw by 0.1°. A physical platform became visible below the feet. Use this 16.6 MP image as a check on three separate 47.6 MP photographs. The rear estimate of 17.8° pitch is suspect, so treat shoulder levels and foot placement with caution. The profile includes speckle. The raw sculpt has three components and 71.4% overlap on the unused angle, the depth-assisted version one component and 78.4%. This is worse than 85.6% on the earlier sheet with a different build, pose and camera. Extra pixels alone did not resolve the hand and hip inconsistencies.

### Measuring real samples

[Three 64 px windows from the first sheet](http://127.0.0.1:5204/references/?person=orla&a=45d77dd2f284886b7e7f4af4b750b59efca33d35bf6a6dc7919dfc54f2e43823&b=45d77dd2f284886b7e7f4af4b750b59efca33d35bf6a6dc7919dfc54f2e43823&u=Thigh&v=Thigh&l=fine&r=obliqueFine) use the reloaded depth-assisted GLB. The oblique was withheld. Of nine attempted sites, three gave distinct windows close to their proposed centres. Clavicle, waist and thigh fine correlations were −0.010, −0.013 and −0.055. Passing the same samples through both cameras and back gave 0.915, 0.928 and 0.932. Geometry, pose and lighting remain confounds. There is no positive evidence of surviving pores here.

The projected thigh includes a dark transition near the edge. Treat that location as an occlusion risk and inspect the waist separately. The [waist round trip](http://127.0.0.1:5204/references/?person=orla&a=45d77dd2f284886b7e7f4af4b750b59efca33d35bf6a6dc7919dfc54f2e43823&b=45d77dd2f284886b7e7f4af4b750b59efca33d35bf6a6dc7919dfc54f2e43823&u=Waist&v=Waist&l=fine&r=returnFine) is a control for the resampling cost alone.

### Edge softness

The [controlled mark](http://127.0.0.1:5204/references/?person=orla&a=790f1ce25baf2e22ef6744f588ff57cd998a1b9e7e9a7d8495a6ed8512c4d075&b=790f1ce25baf2e22ef6744f588ff57cd998a1b9e7e9a7d8495a6ed8512c4d075&region=Fit&u=Hard&v=Quarter&free=1&l=control&r=control) goes on clear skin. Compare against the original prediction with no added mark. The three inputs share the same camera, source pixels outside the disk and outer radius. The fade runs inward. The true coverage is identical throughout. The test measures estimator sensitivity.

| Transition | Median normal change | Peak radial median | Median depth residual | Depth residual away |
|---|---:|---:|---:|---:|
| Hard | 2.58° | 3.33° | 1.27% | 1.30% |
| Outer quarter | 1.71° | 1.83° | 0.17% | 0.58% |
| Outer half | 1.06° | 1.17° | 0.17% | 0.43% |

Use the same 4,784 pixels in all cases. Sample 42–110% of the radius to catch an inward shift. Fit depth scale and offset on the same distant foreground. Report depth relative to the 1st–99th percentile span. Changes extend far outside the mark, so the depth result alone is weak evidence of a local ridge. The half-radius fade has a smaller solid area, which also changes the amount of blue. Results on the chest and hips can differ.

The [hip comparison](http://127.0.0.1:5204/references/?person=orla&a=cf7d16f7e09a2ff7006d72656a31385694cac56de4e549705d01f21f0b6aa6ab&b=a5f865358cc79d2416adfa968227b6c2867446b9db4faf6f2786221a92b1e344&region=Hips&l=nearNormal&r=nearNormal) shows a faint line below the navel in the inward version. A foreground threshold initially cut black gaps into the purple transitions. Keep interior, valid rays close to the pigment and reject invalid background Z. No prediction was filled in.

### Placement of opaque colour

[Compare Original and Low in the reported frame](http://127.0.0.1:5204/references/?person=orla&a=feea6de2ccea2ea778e08241d63aee3c9e0e9c4e7b22a209e0a7310e9aca4f70&b=feea6de2ccea2ea778e08241d63aee3c9e0e9c4e7b22a209e0a7310e9aca4f70&region=Hips&u=Original&v=Low&free=1&X=0.06422513506936368&Y=-0.1501580680582064&Z=0.7512626159468858&x=0.06422513506936368&y=-0.1501580680582064&z=0.7512626159468858). Each front starts from the same original 1,024 × 1,280 portrait, with base INT8 H3, LCM, six steps and seed 12345. Only the coverage instructions changed.

| Front | Centre below navel | Highest corner below navel | Lower width | Lower area | Chest area |
|---|---:|---:|---:|---:|---:|
| Original | 192 px | 126 px | 1,008 px | 100% | 100% |
| Outward | 356 px | 279 px | 1,020 px | 80% | 143% |
| Inward | 278 px | 156 px | 1,126 px | 99% | 97% |
| Level | 166 px | 147 px | 1,049 px | 108% | 72% |
| Low | 465 px | 421 px | 847 px | 54% | 59% |

Use the [recorded landmarks and measurement](h3_feather.py). Navel centres are manual to about one preview pixel (7 native pixels). Count B−R > 35 and B−G > 20 on the original. The gap is the median across 4% of image width. At B−R thresholds of zero and 90 the gap in Low is 445 and 499 px. Measure the first row with more than 1% width as the highest corner. Pale contamination can extend farther. No claim about opacity or safe coverage follows from pixel counts alone.

Low kept the original outward falloff around the opaque pelvic centre, applied the inward instruction only to the smaller circular chest areas and removed the extra placement instructions. Keep each new camera independent of the last, with the original Low photograph as its sole guide. The study aims to preserve a new proposal derived from the portrait. The earlier clothed sheet did not condition these images.

The [predicted normals](http://127.0.0.1:5204/references/?person=orla&a=efce427e468f22677078bf7b7b6d40c16e397d01c8c5ab28d64bc58261759534&b=efce427e468f22677078bf7b7b6d40c16e397d01c8c5ab28d64bc58261759534&region=Hips&u=Original&v=Low&l=nearNormal&r=nearNormal&free=1) improve across the central top edge. In 153 four-pixel chords across Low, median change is 1.22° (0.75° nearby) and the 90th percentile is 1.48°. On Original the median is 1.86° and the 90th percentile is 6.94°. The [depth step](http://127.0.0.1:5204/references/?person=orla&a=efce427e468f22677078bf7b7b6d40c16e397d01c8c5ab28d64bc58261759534&b=efce427e468f22677078bf7b7b6d40c16e397d01c8c5ab28d64bc58261759534&region=Hips&u=Original&v=Low&l=nearDepth&r=nearDepth&free=1) relative to its neighbours is 0.92 and 0.97 respectively. The chest still shows a weak arc. These are separate draws. Use the fixed-pixel control above to test causality.

### Measurements from a single frame

The [head](http://127.0.0.1:5204/references/?person=orla&a=32f36a4edcc770e69847a3adba4f44c5c3518eadc891bae196d80d53c60b7c54&b=32f36a4edcc770e69847a3adba4f44c5c3518eadc891bae196d80d53c60b7c54&u=Front+head&v=Front+head&l=normal&r=nearNormal) and [hand](http://127.0.0.1:5204/references/?person=orla&a=32f36a4edcc770e69847a3adba4f44c5c3518eadc891bae196d80d53c60b7c54&b=32f36a4edcc770e69847a3adba4f44c5c3518eadc891bae196d80d53c60b7c54&u=Front+hand&v=Front+hand&l=normal&r=nearNormal) come from the original 5,632 × 8,448 photograph. There is no second colour draw, enlargement by a model or composite. At whole-body prediction scale their windows contain only 186 × 248 and 140 × 186 samples. Passing the 1,536 × 2,048 and 1,152 × 1,536 windows separately to the same predictors gives 768 × 1,024 samples each. More eyelid, mouth and finger structure becomes visible.

| Same input pixels | Common interior | Median normal disagreement | Median registered depth difference |
|---|---:|---:|---:|
| Front head | 351,830 | 9.56° | 8.04% |
| Front hand | 164,025 | 6.23° | 6.31% |
| Left oblique head | 334,147 | 9.22° | 8.15% |
| Left oblique hand | 148,279 | 5.17° | 3.32% |

[The check](h3_local.py) aligns pixel centres, fits a positive depth scale and offset on the shared interior and normalises by the whole prediction's 1st–99th percentile span inside the window. Both estimates depend on one image. The extra definition shows sensitivity to context and sampling. It does not independently confirm smaller structures. The unmasked channels show false background returns.

### Testing two changes of proportion

Keep the [first profile and revised profile](http://127.0.0.1:5204/references/?person=orla&a=590fc1ee39a628b2a99aa78c485f331a057136f5a3596141cc2044972c67f413&b=590fc1ee39a628b2a99aa78c485f331a057136f5a3596141cc2044972c67f413&region=Torso&u=Left&v=Right&free=1) separate. The left profile and left oblique keep the baseline prompt. For the other side the prompt asks for more forward projection at unchanged torso width. The straight [rear](http://127.0.0.1:5204/references/?person=orla&a=fea7daff57c1235481ab9879f622df1ffa4575059b292f85b651babdee126c4e&b=fea7daff57c1235481ab9879f622df1ffa4575059b292f85b651babdee126c4e&region=Fit&u=Front&v=Rear&free=1) asks for lower, narrower coverage. In the rear obliques the rounded upper edge should also leave the base of the spine clear. The central area and underside stay opaque. These are changes to the brief within the series. Use this set to diagnose disagreement before considering a single production specification.

At matched scale the chest extends past the upper abdomen by 1.79% of image height on the left and 3.13% on the right. [The measurement](h3_profile.py) uses the leading contour between 22.5% and 29.8% of the height and the median upper abdomen between 31.9% and 37%. The far hand disappears and the two feet remain offset. Either pose or camera angle can bias the difference. The first rear blue row is 40.82%, 41.38% and 42.63% down the body on the left, right and rear. Never infer a precise change in volume from this pair.

### Rear prompt audit

The [paired rear views](http://127.0.0.1:5204/references/?person=orla&a=1879ae69eb01cb757a70b1c2023fea777c67f4de7480e1f3f1350cdf2443bc03&b=1879ae69eb01cb757a70b1c2023fea777c67f4de7480e1f3f1350cdf2443bc03&region=Hips&u=Anatomy&v=Positive&free=1) show a larger patch in both revisions. The graph check fixes seed, weights, guide, size and schedule. Original asks for a small rear arc and also repeats the word seat. Anatomy specifies additional locations and repeats the opaque core. Positive replaces three negative phrases with a description of the desired result. The latter is a comparison of two texts. It cannot isolate the effect of a specific token.

| Rear | Top from crown | Upper width / hip | Area relative to Original |
|---|---:|---:|---:|
| Original | 42.63% | 47.32% | 100% |
| Anatomy | 41.93% | 58.37% | 152.66% |
| Positive | 41.87% | 58.61% | 166.36% |
| Single | 42.29% | 41.16% | 86.96% |

Use the [connected component measurement](h3_profile.py) at 1,364 × 2,046. Normalise area by the square of figure height. Upper width is the largest count in the top fifth of the blue. Exclude hands from the hip width. A lower top has a larger percentage from the crown. The fade is partly outside the measured region.

[Single vs Anatomy](http://127.0.0.1:5204/references/?person=orla&a=1ce4df4ad56afa6a72541cf063a3dfa5da32dcbcd6b2a775af2b47b5e79a9510&b=1ce4df4ad56afa6a72541cf063a3dfa5da32dcbcd6b2a775af2b47b5e79a9510&region=Hips&u=Anatomy&v=Single&free=1) · [Single vs Original](http://127.0.0.1:5204/references/?person=orla&a=1ce4df4ad56afa6a72541cf063a3dfa5da32dcbcd6b2a775af2b47b5e79a9510&b=1ce4df4ad56afa6a72541cf063a3dfa5da32dcbcd6b2a775af2b47b5e79a9510&region=Hips&u=Original&v=Single&free=1). The first three prompts all say “seat” twice. Single uses 103 words instead of 288 in Anatomy. This is the entire coverage section of the submitted prompt.

> Opaque cobalt pigment covers a compact area low on the gluteal midline, tapering down towards the perineum. Its edges fade softly into the surrounding skin.

This removes repeated instructions, hidden landmarks, the physical table and the request to change proportions. The camera target, seed 12346, Low input, LCM sampler, model and output dimensions stay fixed. Different finger spacing and the gap between the legs reveal pose drift. This one comparison cannot isolate the effect of deleting “seat” or prove that anatomical terms alone improve the image.

#### Useful colour after the fade

The [native colour screen](http://127.0.0.1:5204/references/?person=orla&a=cfae75d0584b21b04f977904a3c8b5d15235eb86d1d4aa523fd361dbc137fc04&b=cfae75d0584b21b04f977904a3c8b5d15235eb86d1d4aa523fd361dbc137fc04&u=Original&v=Single&region=Hips&free=1&l=textureMargin&r=textureMargin) uses the same relative window across four rear photos. Open **Rear colour** to check the skin and **Show margin** to compare a photograph with its classified pixels. The two photographs can be switched independently. Green passes the screen. Amber fails the distance check. Blue shows the thresholds and grey includes pale transitions and background.

| Prompt | Top fade | Warm RGB | With 1% margin | Upper part with margin |
|---|---:|---:|---:|---:|
| Original | 40 px | 69.85% | 54.36% | 48.40% |
| Anatomy | 61 px | 54.67% | 36.79% | 30.88% |
| Positive | 61 px | 51.64% | 33.50% | 29.48% |
| Single | 87 px | 70.56% | 54.72% | 47.10% |

Use the [script](h3_rear.py) on the original 5,632 × 8,448 PNGs. The window spans the central 80% of hip width, from 38% to 55% of figure height below the crown. The upper portion ends at 50% to reduce the contribution of the gap between the legs. Count R−B > 18 and R−G > 4 on 8-bit RGB. Reject pixels within 1% of height (about 79 px) of any failed pixel, including those outside the window. Skin tone, lighting and pose affect this proxy. It measures projected photo pixels, without any visibility or surface-area claim. Recalibrate on a different complexion.

The top transition is the median distance over the central 2% of figure height in columns, between B exceeding both R and G and a strong blue threshold (B−R > 90 and B−G > 20). Only the connected central patch counts. Single shrinks the darker centre. Its diffuse boundary spreads further. Relative to Original, Single gains **0.37 percentage points** overall at the 1% margin and loses **1.29 points** higher up. The overall gain ranges from 0.22 to 0.71 points as the margin changes from 1.5% to zero. Prefer Single to Anatomy and Positive. The upper edge still needs work.

[Normals](http://127.0.0.1:5204/references/?person=orla&a=edd08275b4fef2dd51d7b6a39af08b5f2c0e9ece78bcdc9630a63c2b0e73a5f1&b=edd08275b4fef2dd51d7b6a39af08b5f2c0e9ece78bcdc9630a63c2b0e73a5f1&u=Original&v=Anatomy&free=1&region=Hips&l=nearNormal&r=nearNormal) · [Depth](http://127.0.0.1:5204/references/?person=orla&a=edd08275b4fef2dd51d7b6a39af08b5f2c0e9ece78bcdc9630a63c2b0e73a5f1&b=edd08275b4fef2dd51d7b6a39af08b5f2c0e9ece78bcdc9630a63c2b0e73a5f1&u=Original&v=Anatomy&free=1&region=Hips&l=nearDepth&r=nearDepth). On the upper arc, Original, Anatomy and Positive have median four-pixel normal turns of 0.88°, 0.77° and 0.96°. Nearby strips read 1.09°, 0.83° and 0.77°. The corresponding depth step ratios are 1.03, 0.94 and 1.03. There is no large common jump on those arcs. No control observes the real surface. **Single has no predicted maps.** Its 282.675 s render finished after the prediction launch cutoff. Preserve the PNG and measure that same file before any more renders. Never transfer geometry approval from another view.

Preview [the briefs](h3_brief.py) with `.venv/bin/python proof/83-body/h3_brief.py all --plan`. The plan takes the archived front and Single as inputs and lists eight untested camera prompts. Only Single has been tested with this structure. The proposed next rear comparison, `rear --inward --plan`, changes only the edge sentence. It is an offline preview, not a submission. Do not mix these jobs into the original ten-camera evidence.

#### Resume the missing rear measurements

Single has an original, graph and receipt. The [field job](h3_map_job.py) checks the source, seed, prompt, guide and model locks with the same validator used by the viewer. This step needs neither an active rental nor a new image. On the controller, run

```sh
THRUM_OFFLINE=1 .venv/bin/python proof/83-body/h3_map_job.py capture48_rear4 --plan
THRUM_OFFLINE=1 .venv/bin/python proof/83-body/h3_map_job.py capture48_rear4 --stage
```

The private ZIP contains one PNG, a minimal receipt, public scripts, locks and the observed Python package versions. The graph, face guide, other images, credentials and provider ledger stay on the controller. Two local runs produced the same 42,866,177-byte packet. Its SHA-256 at this checkpoint is `0333e928f2c31f0bb064fd24cc37a7fbf50109b078dc4c04ce97fcdd200e2820`. Any worker edit changes the packet hash.

On a future authorised [dedicated GPU](../../.agents/skills/thrum-runpod/SKILL.md), check placement, price, disk and the verified stop first. Estimate one prediction job, zero renders and zero retries. The three earlier rear jobs used about 19 s each for the models on a prepared A40. A fresh setup and transfer can dominate this. Use a new directory and check the ZIP against its filename after transfer. In the extracted directory use a CUDA environment matching the pinned versions.

```sh
python -m pip install -r requirements.txt
python h3_setup.py fields
python h3_fields.py --standalone capture48_rear4
```

That path fetches just pose, normal and pointmap weights. It skips ComfyUI. The standalone GPU run is untested. Retrieve `fields.json` and `fields.npz` to an isolated directory and use `h3_map_job.py capture48_rear4 --check-return DIRECTORY` on the controller. This checks model and image hashes, crop boxes, sample grids, array shapes and finite values. The saved Original, Anatomy and Positive pairs each passed their own checks. All three failed when paired with Single. No checker writes into a reviewed set.

Inspect the raw fields and compare the upper arc before adding a new review. Preserve the existing colour-only report and the three-camera field report. If accepted, store the checked files next to the original, pin them with `h3_publish.py --pin capture48_rear4` and add a separate `singleFields` group using all four rear jobs and the settings from `rearFields`. Verify its viewer key and the updated measurement summary before publishing.

### Camera and mesh checks

The [left and right obliques](http://127.0.0.1:5204/references/?person=orla&a=9deb4e95d57bb046c1119b2014dcf237d845c06d29eec3eb2a7d889713a1c670&b=9deb4e95d57bb046c1119b2014dcf237d845c06d29eec3eb2a7d889713a1c670&region=Face&u=L+45&v=R+45&free=1&native=1) retain the broad eye and mouth shapes. Hair no longer obscures the brow ridges. Skin is visibly smoother than the portrait. The [first elevated request](http://127.0.0.1:5204/references/?person=orla&a=d62798b60e4165680900e2591c75384484a04156ebfa063dfd6ea0e37f6a7fff&b=d62798b60e4165680900e2591c75384484a04156ebfa063dfd6ea0e37f6a7fff&u=L+45&v=High&region=Fit&free=1) is practically level. Treat the requested camera, estimated camera and mesh registration as three distinct values.

The user preferred the revised right profile. Front and Right supply the scale and the initial intersection for both fits. Allow at most one other silhouette to disagree. The four-view fit uses the cardinal directions. The six-view fit adds both rear obliques. The common unused view is L 45. The six-view fit also holds out R 45 and both elevation requests. Both jobs use the Phase 1 solver at 8 mm grid spacing, assumed height 1.71 m and the same filter. These are exploratory fits from mismatched prompts. Changing projection midway makes the reference family unsuitable for a frozen recipe.

The [diagnostic](h3_surfaces.py) keeps the GLB fixed. First project at the requested camera, with image framing from the source outline. Then use only the predicted joints to adjust yaw, pitch, scale and centring relative to a simple symmetric scaffold from the two reference views. This second test sees the held joints and framing, but never optimises for silhouette overlap. A changed hand pose can influence the estimated camera. Report both scores. Check the right outline at chest and upper abdomen against the registered source in each version.

For [source availability](h3_sources.py), keep one reloaded mesh. Test each triangle centre for visibility against the rendered depth within two pixels in depth units and require a facing cosine above 0.45. Require warm subject pixels outside the blue, with and without a 1% body-height margin to rejected pixels. Weight by triangle area. Test subsets of four, six, eight and ten cameras on the same geometry. For each camera measure the area that loses its last candidate when omitted. Inspect points marked blue in one view and clear in another as conflicts. Do not copy their colour without checking the correspondence.

#### What the 47.6 MP turn recovered

The [ten individual frames](http://127.0.0.1:5204/references/?person=orla&a=aabf397add7c367d99fa2e2cd4ad8925585bd81660ff9ece393b6b044145c502&b=aabf397add7c367d99fa2e2cd4ad8925585bd81660ff9ece393b6b044145c502&u=Front&v=Right&free=1) each have 5,632 × 8,448 pixels. The front uses seed 12345. Each subsequent view uses the same front and seed 12346, with six LCM steps and the pinned base model. The preferred right profile and the new facial reference belong to this Orla proposal. The signed clothed sheet remains the design record. The original turn uses Original for the rear. Single has never entered a fit.

The joints suggest +32.3° and −36.9° for the two front obliques. The first elevated request reads +32.1° yaw and +4.6° pitch. Its replacement reads +0.3° and +0.2°, against a +45° and +35° target. The low camera reads −134.6° and −8.7° against −135° and −35°. A glass support appeared and the soles are missing. Omit the support from the new briefs. We have no evidence for an invisible rotating table.

The [high camera diagnostic](http://127.0.0.1:5204/references/?person=orla&a=eb85408c08f6e9031c1cc9510ce2c0222723de5896e12bba68ea170ee485e91e&b=eb85408c08f6e9031c1cc9510ce2c0222723de5896e12bba68ea170ee485e91e&u=High&v=High&l=requestedError&r=jointsError) raises outline overlap from 57.78% to 83.62% on the same six-view mesh. [Low](http://127.0.0.1:5204/references/?person=orla&a=eb85408c08f6e9031c1cc9510ce2c0222723de5896e12bba68ea170ee485e91e&b=eb85408c08f6e9031c1cc9510ce2c0222723de5896e12bba68ea170ee485e91e&u=Low&v=Low&l=requestedError&r=jointsError) moves from 42.53% to 74.86%. Joint registration accounts for some of the error. The adjusted number depends on information from the held photograph. It cannot certify the camera or the surface.

Compare [four and six fit cameras](http://127.0.0.1:5204/references/?person=orla&a=874c0059f89c393f6277b746f0d4d45b3083d416b98e9ec36c59f078d312e18c&b=eb85408c08f6e9031c1cc9510ce2c0222723de5896e12bba68ea170ee485e91e&u=L+45&v=L+45&l=volumeNormal&r=volumeNormal) against the same unused left oblique. Fitting all stages took 37 and 62 seconds respectively. With unfiltered fields, overlap went from 76.39% to 77.81%. Trimming the volume early reversed the ordering, from 77.40% to 76.44%. The [strict silhouette intersection](http://127.0.0.1:5204/sculpt/?a=1d118ce19e97e6048890186303d840ee475a9123c4fd19a939c1314ebf625068&b=3f3bd8c3d25e52c82264fd1e4ad6878143cb19a373bcaea14fc48efecd38440d&v=0&mode=clay) scores 81.41% on the withheld view with six cameras but leaves broad flat facets. The early depth cut brings the right projection to 2.70% of body height against 3.11% in the registered source. It [loses both hands and much of one forearm](http://127.0.0.1:5204/sculpt/?a=717a73d4d6c63032fd2c1c3a0341630ab32ad4e47266bbb104be7b37976d9cb4&b=3f3bd8c3d25e52c82264fd1e4ad6878143cb19a373bcaea14fc48efecd38440d&v=1&mode=errors&source=mask) and leaves three disconnected parts. Reject both for character use.

#### Does another view recover the covered colour?

[Compare four and ten sources](http://127.0.0.1:5204/references/?person=orla&a=c3c49cd5f7fbe2c323d81b0993317dd2f6a855545b0d5525f586951b241c5b90&b=c3c49cd5f7fbe2c323d81b0993317dd2f6a855545b0d5525f586951b241c5b90&u=Rear&v=Rear&region=Hips&l=skinFour&r=skinTen) on the same damaged surface. The percentages describe candidate area on the surviving mesh. Missing fingers contribute nothing to its denominator.

| Sources at a 1% margin | One or more | Two or more |
|---|---:|---:|
| Four principal views | 66.81% | 4.09% |
| Add rear obliques | 71.99% | 35.04% |
| All eight level targets | 79.13% | 58.68% |
| Add both elevation requests | 82.66% | 64.40% |
| Ten, requiring both registrations on held views | 79.12% | 60.55% |

Discarding colour that conflicts with pigment in another view leaves 75.14% in the last row. **None of the other seven level views supplies a clear sample on the area marked blue in Original's rear.** Adding the two elevation requests produces candidates for 3.92% of that patch. Requiring agreement between camera estimates removes all of them. Preserve the unknown area explicitly.

#### Does the fine texture match?

Of 14 requested sites per side, 11 and 10 had a usable 64 × 64 native window. Elbow, forearm and palm failed on both sides. Median fine-band correlations were −0.005 and −0.004 across views, against 0.888 and 0.895 for the same pixels projected through the mesh and back. Downsampling gave 0.607 and 0.620. A one-pixel shift gave 0.303 and 0.266. The [cheek comparison](http://127.0.0.1:5204/references/?person=orla&a=2ba7b2ed4a4d44ae8870cd8391507d05d038005089710af730fa383559b93c80&b=2ba7b2ed4a4d44ae8870cd8391507d05d038005089710af730fa383559b93c80&u=Cheek&v=Cheek&l=fine&r=obliqueFine) crosses into the fold beside the nose in the second photograph. [The other side](http://127.0.0.1:5204/references/?person=orla&a=63f45fa9618360a515a545c46cdb13f8f3f1c45a01eaed7a7eed108f1ccfaca1&b=63f45fa9618360a515a545c46cdb13f8f3f1c45a01eaed7a7eed108f1ccfaca1&u=Cheek&v=Cheek&l=fine&r=obliqueFine) also fails to confirm pore placement. Misregistration alone can destroy this signal. The experiment cannot tell which individual marks were invented.

### Face and neck lighting

The [light tent and frontal fill](http://127.0.0.1:5204/references/?person=orla&a=ddae4b30b4a7e0502bc399b553c797bf83c270c30b5aae0611d47bd09912de54&b=ddae4b30b4a7e0502bc399b553c797bf83c270c30b5aae0611d47bd09912de54&region=Face&u=Tent&v=Fill&free=1) both have less than 0.07 stops difference between facial halves. The darkest neck window relative to cheeks reads −0.25 and −3.41 stops. The tent introduces visible rim lighting and a backdrop seam. Frontal fill has a clearer silhouette but a shadow under the chin. Exclude these regions from direct albedo claims.

## Replay

Start the [shared server](../81-sculpt/HANDOFF.md#inspect-saved-work-first). Use the private archive, including the original receipts and derived guides, under `.cache/body83/turn`. From the repository root run `.venv/bin/python proof/83-body/h3_replay.py` for the latest series. Add `--plan` for the list of work, `--check` to validate the current review without rebuilding or `--history` for the earlier controls as well. These commands do not call a model. Private bytes are required even when a prompt and seed are known.

To inspect individual steps, run

```sh
export THRUM_OFFLINE=1
.venv/bin/python proof/83-body/h3_publish.py
.venv/bin/python proof/83-body/h3_quality.py
.venv/bin/python proof/83-body/h3_light.py
.venv/bin/python proof/83-body/h3_feather.py
.venv/bin/python proof/83-body/h3_sensitivity.py
.venv/bin/python proof/83-body/h3_surfaces.py --validate direct blend volume mixed pilot final
.venv/bin/python proof/83-body/h3_material.py native4 native oppositeSkin
.venv/bin/python proof/83-body/h3_sources.py
.venv/bin/python proof/83-body/h3_rear.py
.venv/bin/python proof/83-body/h3_report.py
.venv/bin/python proof/83-body/pod_spend.py --closed
```

[The index](h3-turns.json) pins originals, graphs, predictions and camera groups. The viewer keeps the original defect link as well as the new independent depth and normal comparisons. Click a channel, mark the pixel and copy the link. Prompt, seed, guide order, source and field hashes are below the comparison. The same seed cannot restore a missing original. Restore its private bytes before replay. See the [session procedure](../../.agents/skills/thrum-runpod/SKILL.md) for GPU work and the [operating limits](H3-IMAGE.md) before considering new images.

The surface replay checks the matching `.zip` under the same private directory, restores the content-addressed GLBs and reprojects them. For a fresh fit from pinned images and arrays use `.venv/bin/python proof/83-body/h3_body.py blend --plan` first, then omit `--plan` in the designated solve environment. A revised adapter can produce new build IDs. Keep the original ZIPs for older links.
