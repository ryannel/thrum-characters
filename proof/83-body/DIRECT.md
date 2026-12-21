# Orla from the direct turn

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

### Measuring real samples

[Three 64 px windows from the first sheet](http://127.0.0.1:5204/references/?person=orla&a=45d77dd2f284886b7e7f4af4b750b59efca33d35bf6a6dc7919dfc54f2e43823&b=45d77dd2f284886b7e7f4af4b750b59efca33d35bf6a6dc7919dfc54f2e43823&u=Thigh&v=Thigh&l=fine&r=obliqueFine) use the reloaded depth-assisted GLB. The oblique was withheld. Of nine attempted sites, three gave distinct windows close to their proposed centres. Clavicle, waist and thigh fine correlations were −0.010, −0.013 and −0.055. Passing the same samples through both cameras and back gave 0.915, 0.928 and 0.932. Geometry, pose and lighting remain confounds. There is no positive evidence of surviving pores here.

The projected thigh includes a dark transition near the edge. Treat that location as an occlusion risk and inspect the waist separately. The [waist round trip](http://127.0.0.1:5204/references/?person=orla&a=45d77dd2f284886b7e7f4af4b750b59efca33d35bf6a6dc7919dfc54f2e43823&b=45d77dd2f284886b7e7f4af4b750b59efca33d35bf6a6dc7919dfc54f2e43823&u=Waist&v=Waist&l=fine&r=returnFine) is a control for the resampling cost alone.

## Replay

Start the [shared server](../81-sculpt/HANDOFF.md#inspect-saved-work-first). Use the private archive, including the original receipts and derived guides, under `.cache/body83/turn`. From the repository root run

```sh
export THRUM_OFFLINE=1
.venv/bin/python proof/83-body/h3_publish.py
.venv/bin/python proof/83-body/h3_quality.py
.venv/bin/python proof/83-body/h3_sensitivity.py
.venv/bin/python proof/83-body/h3_surfaces.py --validate direct blend volume
.venv/bin/python proof/83-body/h3_material.py native4
.venv/bin/python proof/83-body/pod_spend.py
```

[The index](h3-turns.json) pins originals, graphs, predictions and camera groups. The viewer keeps the original defect link as well as the new independent depth and normal comparisons. Click a channel, mark the pixel and copy the link. Prompt, seed, guide order, source and field hashes are below the comparison. The same seed cannot restore a missing original. Restore its private bytes before replay. See the [session procedure](../../.agents/skills/thrum-runpod/SKILL.md) for GPU work and the [operating limits](H3-IMAGE.md) before considering new images.

The surface replay checks the matching `.zip` under the same private directory, restores the content-addressed GLBs and reprojects them. For a fresh fit from pinned images and arrays use `.venv/bin/python proof/83-body/h3_body.py blend --plan` first, then omit `--plan` in the designated solve environment. A revised adapter can produce new build IDs. Keep the original ZIPs for older links.
