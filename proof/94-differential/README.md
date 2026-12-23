# 94 · Recovering editable form without breaking contact

The rig can carry a correction that is visible in bare clay. This study compares directions from a registered frontal observation, the study 91 automatic TRELLIS.2 clay, and a 64/36 mix, then tests how to keep the surviving shape compatible with the existing normal map. These remain private research assets. The rig, texture and capture provenance of 84–93 applies. No extra inference, service calls or rented GPUs. The selected build never opens a TRELLIS.2 file.

## Why this experiment

[Poisson mesh editing](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/02/poisson.pdf) motivates integrating a differential field while retaining boundary conditions. [High-Fidelity Single Image Head Modeling with Industry Grade Topology](https://arxiv.org/abs/2605.04524) highlights the treatment of surface normals and deformation regularity. [MeshLAM](https://meshlam.github.io/) and [PercHead](https://openaccess.thecvf.com/content/CVPR2026/papers/Oroz_PercHead_Perceptual_Head_Model_for_Single-Image_3D_Head_Reconstruction__CVPR_2026_paper.pdf) suggest alternative learned priors. [MeGA](https://openaccess.thecvf.com/content/CVPR2025/papers/Wang_MeGA_Hybrid_Mesh-Gaussian_Head_Avatar_for_High-Fidelity_Rendering_and_Head_Editing_CVPR_2025_paper.pdf) separates surface geometry from appearance. The question here is whether the detail contributes to contact-safe geometry on a complete moving human with fixed correspondences. No third-party model implementation from these papers is used.

## Method and failure history

1. Recover the exact one-level Catmull–Clark limit stencil on the 87 body with 85 Profile active. The unknowns are depth offsets on 1,239–1,375 movable authored points in the development set. Use one frontal 90 direction observation or the first 91 clay hit after a 156-point smooth image registration, depth smoothing at 1.18 mm and validity weighting. Match each midpoint normal to a local tangent plane by setting the dot with its new edge to zero. Use robust iterations, Laplacian and displacement regularization, and taper corrections near holes, the profile and contact areas.
2. The first solution looked strong in the angular score (17.42° to 13.02°) but flipped 19 limit triangles on Arun and five on Ren. It also worsened Orla's opposite profile from 1.94 to 3.17 mm. Protect the current sagittal maximum without reading another reference. Use ADMM to project two tangential derivatives into a disk on each touched triangle of both the cage and the limit surface. Check all gradients after the active-set steps. Uniform contraction makes any remaining violation feasible. The bound is 0.36. Increasing it to 0.52 recovered 0.12° on average at the price of up to 45% edge length growth. This protects the rest surface locally. It cannot certify pose quality, untested diagonals or global self-intersections.
3. Hard-pin the coefficient supports of 132 limit vertices on the eyelids and lip margins. This passed speech, blink and ribbon intersection checks on Mara yet moved a root by 0.839 mm. Add the common union of 1,671 limit corners carrying the five development cuts and swaps, recovered on the unposed body. This leaves 1,803 locked limit vertices on every subject. The initial result lives under unlocked/ locally. Replay the old solve using --unlocked with --raw, no further flag, or --radius 0.52. All three are comparison controls.
4. Save the selected frontal displacement in Sculpt, a new unkeyed Blender control independent of the Profile and expression keys. Reopen, verify the saved displacement, export on a copy and keep both static values in every clip. Read back the actual split geometry, normals, tangent signs and UVs. Recompute the 72% directional residual against this surface with the prior fine detail. Keep both original textures in the master. An unmodified stacked normal texture overstates relief. For a diagnostic clay A/B, use the Sculpt toggle with Relief off. For a textured comparison, switch between the two separate packages. The residual is calibrated to Sculpt at one.
5. The generated left and right 45° observations are evaluation only. Both are correlated with the input and have uncertain calibration. Use the same directions, valid mask and pose per person across reloaded files. Also check the independent right profile from 85. These are agreement scores with generated observations. They cannot establish real surface accuracy. Validate the read-back oriented positions, static layers, motion, root offsets, blink exposure, oral margins, and apparel and ribbon contact using the earlier independent probes.

## Development evidence at freeze

| Subject | Bare before / after, degrees | With prior skin / stacked / residual, degrees | Worst hair root error, mm | Largest lip gap, mm |
| --- | --- | --- | ---: | ---: |
| Mara | 15.17 / 13.15 | 8.19 / 8.49 / 7.99 | .094 | .039 |
| Ivar | 18.15 / 17.04 | 14.20 / 14.43 / 14.12 | .134 | .039 |
| Orla | 18.77 / 16.65 | 9.17 / 9.18 / 8.85 | .081 | .038 |
| Arun | 18.73 / 17.07 | 11.56 / 11.94 / 11.52 | .188 | .035 |
| Ren | 16.21 / 14.25 | 8.04 / 8.30 / 7.80 | .105 | .036 |

The analytic clay comparison averaged 17.424° before, 16.617° for the solid, 15.891° for the mix and 15.637° for frontal alone. Frontal won on every development subject, zero triangle inversions and mean opposite profile 1.585 to 1.583 mm. The independent reloaded geometry test changed from 17.404° to 15.634°. The textured score changed from 10.233° to 10.056° after residual baking, versus 10.468° stacked. The 95th percentile still worsens slightly on Ivar and Arun. These small textured gains are secondary to the new editable clay. There are still major limitations in the shape of the ears, expression lines, bright eyes, upper eyelid pigment, beard and transitions near the temples.

Visually inspected both earlier controls, the three-way clay, the reloaded moving light and skin comparison, and the complete 210-frame decoded take for all five. Clay detail is most apparent in the nose wings and folds at the sides of the mouth. The stacked map can make the side of the nose look pinched. Changing the mesh does little for the overall frontal likeness. The broad expression and the walk still look mechanical. The clean Godot import experiment in 95 revealed severe lid texture stretch despite blink closure.

On an M2 Pro under concurrent inference the selected solve took .36–.79 s, preliminary export 13–46 s, new bake 1.5–3 s, final publication 17–36 s, texture readback 2.4–4.6 s, contact audit 19–42 s, browser sheet 4–7 s and encoded film 8–10 s each. All five final GLBs passed the prior numerical contact limits, zero sampled exposed globe area at peak blink and no sampled ribbon crossings. Four analytic tests and 180 JavaScript tests passed. No provider spend.

## Replay

Run in bash from the repository root with the approved private study caches and 93 dependencies. The five 93 development grooms, their swaps and bind receipts define the common lock set. The test solve requires both 91 and 90. The publishing solve --front-only requires 90 and the common authored bind data. It does not read the generated oblique, profile comparison or solid observation files. Readback requires the benchmark cage to verify bitwise equality of the selected field.

```sh
export THRUM_OFFLINE=1
s=proof/94-differential
p=.venv/bin/python
dev="mara ivar orla arun ren"
$p $s/tests.py
$p $s/solve.py --front-only $dev
$p $s/solve.py $dev
$p $s/master.py $dev
$p $s/residual.py $dev
$p $s/master.py --final $dev
$p $s/readback.py $dev
$p $s/contact.py $dev
$p $s/view.py   # separate terminal, loopback only
$p $s/review.py --gpu $dev
$p proof/90-relief/movie.py --gpu --root .cache/diff94 --audio-root .cache/speech92 --port 5294 --asset sculpt --rate 30 --clip Approach $dev
```

[Review sculpt](http://127.0.0.1:5294/?asset=sculpt&person=mara&room&clay) · [Prior groom](http://127.0.0.1:5294/?asset=groom&person=mara&room) · [Naive stacked skin](http://127.0.0.1:5294/?asset=combined&person=mara&room). Local outputs under .cache/diff94/NAME include take.blend, roundtrip.glb, form.jpg, comparison.jpg, Approach.mp4, original texture control under combined/, fit, contact and readback JSON. Repeat unchanged on Sanaa and Lev only after the freeze. Test Pickup on the reserved pair as well.
