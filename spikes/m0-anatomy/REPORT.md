# M0-B · Anatomy foundation decision

**Take USC ICT-FaceKit Light for the head and NVIDIA SOMA-X for the body into M0-C.** Use [Mara’s joined GLB](../../workspace/m0-anatomy/portable/mara.glb) for interchange work and the separate Blender cages for authoring. Keep HM08 as the CC0 body fallback.

## What decided the comparison

**Head.** ICT gave the clearest lip roll from smile into AA, a readable rounded opening before seal and a distinct tongue in the low view. Its fitted outer face has 14,062 vertices and 14,034 quads. Splitting the original welded interior retained a 451-vertex articulated tongue, separate gums and teeth, and a skinned oral floor. MHR LOD 0 gave strong eyelid and smile motion, but both MHR levels needed new oral anatomy and lining. LOD 1 also softened the ears and faceted the profile. The incumbent carried less of the asymmetric smile into the cheeks. ICT offers the best starting point for editing speech and expression together.

**Body.** SOMA-X kept a smooth shoulder-to-neck transition during elevation and the most consistent finger curl and web spacing during twist. Its 18,056 vertices and 18,054 quads give a practical editing cage. MHR showed more kneecap detail but looked shrugged. Studio retained a shelf at the raised shoulder. HM08 had the lowest uncorrected reach stretch, but its squared fingertips and tighter outer fingers were visible on both builds.

**Risks for M0-C.** Establish permanent neck loops and UV continuity before treating the temporary collar as a master. Preserve the shared jaw hinge and glide, rigid arches, oral attachments and 24 mm single-shell eyes. Recheck grazing lip and lid closure when compressing the 65-target outer mesh. The corrective shapes are fitted to these takes. A replacement action shows that the channels can be recombined, while novel motion still needs a general corrective model. The seated volume loss and soft clavicle and scapula relief are the largest body concerns. No muscle simulation, texture proof, holdout transfer or engine approval is implied.

## Head measurements

Ivar and Mara shared the same five transitions, jaw trajectory, lighting and cameras. Each reopened study supplied bind plus 365 samples at 60 Hz. The table gives the worst corrected values across the two identities. All 34,404 regional deformation checks passed with zero inverted triangles and zero strict crossings on the tested pairs. The eight studies also passed all 2,880 within-take half-frames with zero strict crossings.

| Foundation | Max stretch | Min stretch | Min area ratio | Min normal dot |
| --- | ---: | ---: | ---: | ---: |
| **ICT Light** | **1.7697** | **0.3789** | **0.2748** | **0.0673** |
| MHR LOD 0 | 1.7695 | 0.3805 | 0.2699 | 0.0670 |
| MHR LOD 1 | 1.7384 | 0.3807 | 0.2810 | 0.0675 |
| Incumbent | 1.7693 | 0.3776 | 0.2706 | 0.0474 |

ICT preserved the opposite smile leads. Left/right mouth-corner lift was 6.47/2.80 mm on Ivar and 3.82/7.72 mm on Mara. These differences were authored for the two characters. They establish control fidelity, without independent performance capture. At FF the upper bounds on incisor-to-lip separation were 0.0275 and 0.0248 mm. Peak oral cut-edge separation was 0.000040 mm. These distances measure proximity only.

The head and portable crossing counts cover nonadjacent self-intersections of the skin, floor and tongue, skin against oral parts and eyes, and selected internal pairs. The test excludes tangency, coplanar overlap, submicrometre contacts and intentional tooth–gum attachments.

## Body comparison

Both builds (1.64 m and 1.85 m) used the same 70-joint hierarchy, one segment per bone, explicit twists, four linear weights, common weight rules and the same five kinematic tasks. Native pose networks were off. Each study has 85 inverse-skin corrective shapes in addition to Basis. Native proportions and registration still differ.

The first two columns compare peak stretch at three **uncorrected reach** samples. The remaining columns cover **all five corrected takes** at 60 Hz, using the worse result across both builds and both quad diagonals.

| Cage | Raw reach, small | Raw reach, large | Corrected max stretch | Min stretch | Min area ratio | Min normal dot |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MHR | 11.5024 | 11.6585 | 2.0123 | 0.3278 | 0.3256 | 0.1715 |
| **SOMA-X** | **4.8036** | **4.1967** | **2.0271** | **0.3723** | **0.3662** | **0.6249** |
| Studio | 4.5473 | 11.6822 | 2.3376 | 0.3804 | 0.3377 | 0.2604 |
| HM08 | 3.1712 | 3.1468 | 1.9091 | 0.3846 | 0.3854 | 0.6263 |

All eight uncorrected reaches exceeded the 2.5× body limit. All corrected studies passed at 2,440 keyed poses and 2,400 intervening half-frames, with zero inverted triangles, nonadjacent body crossings or seat intersections. All eight outer shells were closed with positive signed volume. SOMA-X still lost **8.87% / 9.61%** of bind volume in chair rise. [Body measurements and replay](body/BODY.md) include the per-build numbers and Blender knot comparisons.

## Portable handoff

The coordinator’s input to `thrum_pipeline.verify.audit_glb()` is [workspace/m0-anatomy/portable/mara.glb](../../workspace/m0-anatomy/portable/mara.glb). SHA-256 `2544460fce09903623b9bc5b55514c3fc18b8c124e49e204ef410434277d9e56`. The saved structural audit and Khronos validator passed with zero errors or warnings. The coordinator’s Blender–Three.js audit remains open.

The GLB joins Mara’s ICT head and the smaller SOMA-X body. It has 78 joints, at most four influences, one UV set in [0,1]², nine primitives, 38,144 split vertices and 69,532 triangles. The joined outer shell has 26,356 vertices before UV splits, 52,708 triangles and Euler characteristic 2. A temporary three-row collar connects the cuts. **65 morphs on `Body` and 20 on `OralFloor`** give 85 total and a maximum of 65 on one primitive. The file is 26.07 MiB, with estimated dense morph storage of 42.41 MiB.

Blender 5.3.1 imported two 60 Hz actions. [Recast](../../workspace/m0-anatomy/portable/recast.blend) replaces the motion after import using the twist, reversed vowel and a new 9° head turn. The table gives the worst per-frame p99 and the single largest vertex discrepancy against the source reference across all 61 samples of each action, including UV splits.

| Action | Reload p99 (mm) | Reload peak (mm) |
| --- | ---: | ---: |
| Reach_AA | 0.009611 | 0.155138 |
| Twist_Blink | 0.006345 | 0.014371 |
| Recast | 0.010977 | 0.133734 |

All 183 samples passed `evaluate_reload_gate` and the source and runtime `evaluate_deformation_gate` checks across 14 canonical region IDs. Runtime extrema (max stretch / min stretch / min area ratio / min normal dot) were **1.7792 / 0.3589 / 0.2809 / 0.0397** for facial regions and **2.0025 / 0.3968 / 0.4011 / 0.8482** for body regions. No strict crossings were recorded. Both pupils were visible frontally after reopening and neither globe was visible at full blink from any of the four views.

Use [portable/inventory.json](../../workspace/m0-anatomy/portable/inventory.json) as the proposed starting point for M0-C’s `schema.json`. It lists joint names, parents, bind pivots, part and UV hashes, region counts and named morphs. Keep the 70 body joints including `Head`, then add `Jaw`, `Gaze.L`, `Gaze.R` and `Tongue.01` through `Tongue.05`. [Verification](../../workspace/m0-anatomy/portable/verification.json), [structure](../../workspace/m0-anatomy/portable/structure.json) and [validator output](../../workspace/m0-anatomy/portable/khronos.json) belong to the hash above.

## Evidence map

All paths below are relative to [workspace/m0-anatomy/](../../workspace/m0-anatomy/). Braces indicate alternatives.

| Evidence | Path |
| --- | --- |
| Five head films, each with four angles | [Smile → AA](../../workspace/m0-anatomy/face/smile-aa.mp4) · [OO → seal](../../workspace/m0-anatomy/face/oo-seal.mp4) · [FF/VV](../../workspace/m0-anatomy/face/ff.mp4) · [Gaze and blink](../../workspace/m0-anatomy/face/gaze-blink.mp4) · [Phrase](../../workspace/m0-anatomy/face/phrase.mp4) |
| Side-by-side heads at start, midpoint and end | `face/{smile-aa,oo-seal,ff,gaze-blink,phrase}/{ivar,mara}-{front,oblique,profile,low}.jpg` |
| Neutral, contact details and internal sections | [Neutral views](../../workspace/m0-anatomy/face/neutral/) · [Lip, tongue and lid details](../../workspace/m0-anatomy/face/detail/) · [ICT sections](../../workspace/m0-anatomy/ict/sections.mp4) |
| Head studies and measurements | `heads/{ivar,mara}-{ict,mhr0,mhr1,incumbent}/trial.blend` with `playback.json`, `audit.json`, `contact.json` and `interleaved.json` alongside |
| Body motion and turnarounds | [Small motion](../../workspace/m0-anatomy/body/small_motion.mp4) · [Large motion](../../workspace/m0-anatomy/body/large_motion.mp4) · [Small turntable](../../workspace/m0-anatomy/body/small_turntable.mp4) · [Large turntable](../../workspace/m0-anatomy/body/large_turntable.mp4) |
| Body sheets | `body/{small,large}_{front,back,collar,shoulder,posterior,forearm,hand,hip,knee,stride}.jpg` and `body/{small,large}_{rise,reach,twist,walk,sit}_poses.jpg` |
| Body studies | `body/{soma,mhr,studio,hm08}_{small,large}.blend` with matching `*_audit.json` and `*_midpoints.json` |

The face renders and GLB precede the last head interpolation pass. They remain the frozen comparison and interchange evidence. The head table uses the completed Blender studies. Visual review covered the body sheets and selected motion and head views. Full playback review of every final film was incomplete at the freeze.

Input pins and notices are recorded in [trial.py](trial.py), [ict_source.py](ict_source.py), [mhr_assets.py](mhr_assets.py), [body/inputs.json](body/inputs.json) and the cached `upstream/` and `body/upstream/` directories. ICT is MIT, SOMA-X and MHR are Apache-2.0, and Studio and MPFB inputs are CC0. Keep the local development fittings private.
