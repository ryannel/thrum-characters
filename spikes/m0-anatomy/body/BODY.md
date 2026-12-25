# M0-B body trial

**Use SOMA-X as the editable body master.** Its shoulder flows into the neck in both builds, the hand stays readable through rotation and the bent knee rounds off cleanly with one subdivision. Its 18,054 all-quad faces leave room for a head graft and a compact cage. Keep HM08 as the CC0 fallback and MHR as the native-resolution comparison.

## Replay

Run from the repository root in the existing Mac environment with bpy 5.3.1, NumPy, SciPy, Pillow, Xcode command line tools, Avenir Next and FFmpeg with libx264.

```sh
export THRUM_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
.venv/bin/python spikes/m0-anatomy/body/inputs.py
.venv/bin/python spikes/m0-anatomy/body/build.py
.venv/bin/python spikes/m0-anatomy/body/audit.py
.venv/bin/python spikes/m0-anatomy/body/audit.py --interleave
.venv/bin/python spikes/m0-anatomy/body/render.py --sheets --movie --spin
```

All outputs are in `workspace/m0-anatomy/body/`. Limit the first build and audit to `--candidate soma --build small` for a smoke test. Rendering compares all four candidates, with optional `--build small`. Offline replay uses the existing caches. For a fresh copy missing only the two SOMA upstream files, run `.venv/bin/python spikes/m0-anatomy/body/inputs.py --fetch` with `THRUM_OFFLINE` unset. This is the only network path.

## What to inspect

Compare `small_motion.mp4` with `large_motion.mp4` and the corresponding `*_turntable.mp4` films. Each motion film contains five independent 61-frame takes at 60 Hz. Each turntable rotates through 360° as pairs of static detail poses receive a moving key. The 30 sheets use the same four columns throughout. `*_front.jpg` and `*_back.jpg` show six bearings. `*_{rise,reach,twist,walk,sit}_poses.jpg` show starts, half-seconds and ends. The eight detail sheets per build compare the original cage under opposing rakes with one level of Blender Catmull–Clark evaluated **after** skinning. The subdivision row is a visual control only.

The images come from actual Blender evaluations after reopening the files. A CPU rasterizer uses the same orthographic span, smooth normals, directional shadows and grey review material across columns. A darker top and shorts soften shading on covered areas. This affects the pictures only. The hand and forearm crops isolate the left arm. The body-only heads keep their source eye sockets or sealed lids without separate eyes. Facial anatomy is evaluated separately.

### Visual judgement

- **Shoulder and collarbone** — See `small_collar.jpg` at 83, both `*_shoulder.jpg` and `*_posterior.jpg` at 122. The Studio shoulder forms a shelf at full elevation, especially on the smaller build. A softer shelf survives subdivision. MHR is smooth but looks shrugged near the ear. SOMA and HM08 have a clearer neck transition. All four understate clavicle and scapula relief.
- **Hand and forearm** — Compare `large_hand.jpg` at 153 and `small_forearm.jpg` at 183. SOMA gives the most even finger curl and web spacing across builds. MHR is smoother at native density but its fingers look more extended at the same curl command. Studio splays the fifth finger. HM08 has a blockier index tip and tighter ring and little finger bends, even after smoothing. The forearms rotate without a sharp wrist constriction.
- **Knee, stride and seat** — Compare `*_knee.jpg` at 1, `*_stride.jpg` at 201 and `*_hip.jpg` at 299. MHR gives the clearest native kneecap contour. SOMA loses some of that definition but avoids a hard crease. Studio shows coarse facets in the loaded knee and hip before subdivision. Each build visibly flattens against the seat. The moving shoulder crop uses a rear view to avoid a hand crossing the collar at half-reach. The seated shot reverses the rake so the chair rail shadow moves away from contact.

## Test controls and inventory

These are two development builds, 1.64 m and 1.85 m, with different trunk and limb proportions. Each template keeps its own shape at those heights. Equal timing, joint targets and weight rules control the comparison. Differences in registration and native proportions remain possible confounds. This is a comparison of source cages under one method. Native skins, pose networks, sculpt modifiers, facial controls, muscles and bone proxies are off.

| Input | Body vertices | Quads | Triangles | Occupied UV tiles → atlas grid | Build controls and guide |
| --- | ---: | ---: | ---: | --- | --- |
| MHR LOD 0 | 73,639 | 0 | 147,274 | 1 → 1×1 | First 5 identity coefficients, 127-joint inverse binds |
| SOMA-X | 18,056 | 18,054 | 0 | 3 → 2×2 | First 8 of 128 standardized PCA coordinates, 110-joint USDA guide, `st` |
| Studio v1.4.1 | 10,582 | 10,570 | 20 | 24 in 9×4 → 5×5 | Realistic female and male cages, fixed cross-section centres |
| HM08 | 13,380 | 13,378 | 0 | 1 → 1×1 | MPFB BodySpace at 35 years, mass, muscle, shoulder span and data joint regressor |

The exact input paths and SHA-256 values are in [inputs.json](inputs.json), including the archives, extracted data, license inputs, HM08 rig and 82 MPFB deltas. MHR and Studio use `.cache/sculpt98/library/`. SOMA uses that cache's `SOMA_neutral.npz` plus `upstream/SOMA_template_rig.usda` from [NVIDIA revision 75acbe8](https://huggingface.co/nvidia/SOMA-X/tree/75acbe89a5082d2d36f1150bde8fb7d7b8d77f42). HM08 comes directly from `thrum_pipeline.body.mpfb_space` with `templates/` and `.cache/mpfb2/` data. The local `upstream/` folder holds Apache-2.0 notices for MHR and SOMA, `MPFB_CC0.txt`, and `Blender_Studio_README.txt` with the bundle's CC0 statement. A separate Studio text block names a Rain Rig that this trial never uses.

Every `{candidate}_{build}.json` records coefficients, exact occupied tiles, packed UV bounds, joint parents, geometry checks, seat dimensions and corrective names. Studio face loop starts and their corresponding UV corners rotate together. The atlas retains seams and uses one UV layer inside [0,1]².

**Blender handoff.** Open e.g. `soma_small.blend` with scripts disabled. The two objects are `Body` and `Deform`, in metres. The latter is a 70-bone deform armature with one root, one segment per bone, up to four linear influences per vertex and no control hierarchy. There are six axial bones (`Hips`, `Spine`, `Spine1`, `Spine2`, `Neck`, `Head`) and 32 per side. Each side has shoulder, arm, forearm, hand, 15 phalanges, thigh, shin, foot, toe, four ordinary bend helpers and five twists. Two forearm twists carry 34% and 72% of axial motion. The leg twist helpers follow their shafts in these takes. Bone and corrective actions are `Body test` and `Body response`. No embedded scripts or native drivers run.

The bind is frame 0. Original kinematic controls drive chair rise 1–61, overhead reach 62–122 (159° arm and 33° clavicle controls), forearm rotation 123–183 (−50° through +71° with partial curl), two steps 184–244, then a different seated descent 245–305. Support is left then right in the walk, both feet elsewhere. The walk keeps level soles, with simplified heel and toe mechanics.

- Shared geodesic weights and screened diffusion in physical units avoid per-template weight painting. A rotated-edge solve in [differential.py](differential.py) corrects shoulder spikes and excessive bending strain. The pressure term lifts the seated surface by up to 13.30–19.64 mm depending on build. The chair follows leg length and has a 40 mm front bevel. The proof prop appears only in the renderer and contact checks.
- Each file has Basis plus 85 inverse-skin residuals, 26 each for rise and sit and 11 for each other motion. Cubic weights are sampled at 60 Hz. Support is sampled densely near contact. Widening the slider range to ±2 fixed a brief shoulder jump at frames 20–22 and 284–286. The audit checks that coefficients sum to one on every sample. These weights are tied to the five takes. Recompute `EdgeResponse` and applicable pressure for a replacement motion.
- `body.replay.Replay("soma_small")` opens the file and exposes `body`, `arm`, `rig`, `tri`, `evaluate(frame)` and `pivots()`. Array coordinates are +Y up, +Z forward. `body.inputs.Y_TO_Z` converts them to Blender. `body.replay.regions(rig, triangles)` partitions faces into explicit `arm`, `body`, `face`, `foot`, `hand`, `hip`, `leg`, `neck`, `shoulder` and `torso` IDs.

## Geometry and reload measurements

Each original source contained non-adjacent triangle crossings around the mouth, eye bags or toes. [integrity.py](integrity.py) moves only the neutral surface, preserving vertex and face order. Across the eight cages, 32–906 overlapping pairs per source fell to zero, with peak displacement 0.728–2.045 mm. Up to 64 previously folded triangles changed facing during this repair. The reference for the motion gates is the repaired bind. Every `Body` is one connected, consistently wound shell with no boundary edges, Euler characteristic 2 and positive signed volume.

Each row below summarizes 305 native cage ticks. `thrum_pipeline.verify.evaluate_deformation_gate` tests both possible diagonals of every quad, with expected normals transported by the shared bone quaternion field. `evaluate_reload_gate` compares the independently recomputed analytical surface to the reopened Blender surface at bind and all 85 authored knots. The p99 and peak columns are maxima across the animated knots in mm. The final column disables the entire corrective response and takes maximum stretch at 0, 0.5 and 1 s of the reach. These are Blender measurements. See the parent report for the separate glTF check.

| Candidate | Max stretch | Min stretch | Min area ratio | Min normal dot | Reload p99 | Reload peak | Reach, linear skin only |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MHR small | 2.0123 | .3592 | .3500 | .4619 | .000557 | .000809 | 11.5024 |
| MHR large | 2.0028 | .3278 | .3256 | .1715 | .000583 | .000820 | 11.6585 |
| SOMA small | 2.0271 | .3969 | .4009 | .6249 | .000556 | .000686 | 4.8036 |
| SOMA large | 1.9080 | .3723 | .3662 | .6927 | .000598 | .000864 | 4.1967 |
| Studio small | 2.0879 | .3804 | .3767 | .2604 | .000404 | .000674 | 4.5473 |
| Studio large | 2.3376 | .4052 | .3377 | .3126 | .000705 | .001049 | 11.6822 |
| HM08 small | 1.8384 | .4190 | .4051 | .6795 | .000880 | .000893 | 3.1712 |
| HM08 large | 1.9091 | .3846 | .3854 | .6263 | .002303 | .002331 | 3.1468 |

All corrected cages passed at 60 Hz. Every linear-only control exceeded the 2.5× body stretch limit on reach. Peak planted sole drift was .002526 mm and bone origin error .002224 mm. Blender BVH found zero non-adjacent body crossings and zero body/prop crossings. The stool check includes triangle interiors because checking vertices alone missed crossings at an earlier square front edge.

All eight also passed at 300 intervening half-ticks each. The 4,840 sampled poses across both checks showed zero inverted triangles, body crossings and chair intersections. Peak half-tick sole drift reached .2831 mm. Bone origins at those half-ticks differed by up to 3.4531 mm from the continuous kinematic curve because Blender interpolates the 60 Hz keys. This difference is separate from the reload measurements.

Signed volume remained positive, with losses of up to 8.87% and 9.61% relative to bind in the small and large SOMA builds during chair rise. MHR, Studio and HM08 lost up to 13.58%, 11.48% and 13.11% respectively. The edge correction does not conserve volume. The numerical gates cover the original topology at sampled instants. A subdivided or grafted master needs another audit before volumetric work.

Each `*_audit.json` contains the exact Blender SHA-256, geometry inventory, extrema by region and motion, failures and raw controls. Corresponding `*_audit_frames.jsonl` logs provide every tick. `*_midpoints.json` and `*_midpoints_frames.jsonl` cover Blender’s actual half-tick interpolation between successive frames **within** a take. The four movies decode at 60 Hz, with 305 frames per motion film and 240 per turntable. Selected full-size frames from those movies are under `inspected/`.
