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

Prefer the gradual transition for further tests. It reduces the visible border without a clear loss in unused overlap. The original seed extrudes the arms across the torso, the fingers and face have little useful shape and the feet disagree. No stage is approved.

## Replay

Start the [shared server](../81-sculpt/HANDOFF.md#inspect-saved-work-first). Use the private archive, including the original receipts and derived guides, under `.cache/body83/turn`. From the repository root run

```sh
export THRUM_OFFLINE=1
.venv/bin/python proof/83-body/h3_publish.py --only direct4 primary orbit4 active16 active48 turn16_left spin48_left
.venv/bin/python proof/83-body/h3_surfaces.py --validate direct blend
.venv/bin/python proof/83-body/pod_spend.py
```

[The index](h3-turns.json) pins originals, graphs, predictions and camera groups. The viewer keeps the original defect link as well as the new independent depth and normal comparisons. Click a channel, mark the pixel and copy the link. Prompt, seed, guide order, source and field hashes are below the comparison. The same seed cannot restore a missing original. Restore its private bytes before replay. See the [session procedure](../../.agents/skills/thrum-runpod/SKILL.md) for GPU work and the [operating limits](H3-IMAGE.md) before considering new images.

The surface replay checks the matching `.zip` under the same private directory, restores the content-addressed GLBs and reprojects them. For a fresh fit from pinned images and arrays use `.venv/bin/python proof/83-body/h3_body.py blend --plan` first, then omit `--plan` in the designated solve environment. A revised adapter can produce new build IDs. Keep the original ZIPs for older links.
