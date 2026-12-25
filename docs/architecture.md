# Thrum Characters — Canonical Architecture Contract

This document is the technical contract implementing [vision.md](../vision.md) for complete, editable, animatable digital humans. It replaces the ad-hoc portrait-head stack and `proof/100–116` micro-patching loops with a clean, evidence-driven pipeline.

*(Incorporates independent reviews by **Carbon High** and **GPT-6.3 Astra High**, grounded in upstream asset inspections, `web/`, `docs/provenance.md`, `docs/provider-terms.md`, and `proof/84–116`.)*

---

## 1. Strategic Principle: Prove the Quality Ceiling First

Prior studies proved we can build precise measurement harnesses, geometry solvers, and accurate runtime exports (`proof/84–98`, `106`), while exposing two traps:

1. **Observation/coupling failure (`proof/100–116`):** Study 100 already added a pose-driven jaw bone and independent dental arches; what failed was optimizing unconstrained vertex warps against contradictory 2D AI mouth edits (`102-bearings`), wrong tooth-to-lip coupling (`115-profile`: lower profile regressed `1.15 → 4.73 mm`), and component-only checks that passed 2.96× stretch and inverted normals (`116-envelope`).
2. **Artistic ceiling gap (`proof/95-engine`):** Reloading Ivar in Godot proved a working seated-to-speaking rig, while visually showing how far skin, eye life, hairline integration, clothing, and face-to-head transitions remain from contemporary AAA craft.

Therefore, we do **not** lock a massive generic rig specification before proving it can produce a convincing person:

> **Order of proof:**
> 1. Run focused **competitive foundation trials** (M0) on real development identities to pick the winning head and body topologies on evidence.
> 2. Build **one extraordinary, fully editable, convincingly performing hero character** (M1) to establish the visual and motion ceiling—allowing recorded specialist craft on the reusable foundation.
> 3. Turn every winning piece of craft into **automated transfer** across 3+ varied development characters (M2).
> 4. Complete **3-tier production portability** and modular wardrobe/edit propagation (M3), then freeze and prove **blind transfer** on sealed holdouts (M4).

---

## 2. Anatomical Foundation & Competitive M0 Trials

### 2.1 Facial Foundation — ICT-FaceKit Light (Leading Candidate, Must Earn the Job)
**USC ICT-FaceKit Light (MIT)** is our leading facial foundation (26,719 head verts: 9,408 face, 4,412 teeth, 2,977 gums/tongue, 2,045 mouth socket, eyeballs, lacrimal/caruncle; 100 identity PCA modes + 53 Light Stage FACS shapes). Before committing to full body fusion, M0 tests ICT-FaceKit **as a head** on two contrasting dev identities against our best existing head baseline, with two mandatory upstream fixes verified from the raw kit:

- **Oral surgery & pure-quad tongue:** Upstream `#5 Gums and tongue` (`[14062:17038]`) is one welded mesh containing triangles, and ICT-FaceKit omits `tongueOut` (while splitting `browInnerUp_L/R` and `cheekPuff_L/R`). Split into rigid `UpperGums` (`Head`), rigid `LowerGums` (`Jaw`), a **skinned retromolar / oral-floor sleeve** so openings never tear holes, and a retopologized pure-quad `Tongue` with authored `tongueOut`/speech shapes. Restrict `4^L` quad-UV Catmull-Clark Multires stencils strictly to pure-quad skin (`Body`), never to triangulated oral/ocular sub-meshes.
- **Portable eyes (replacing Unreal dual-shell occlusion):** Upstream `Sclera` sits ~1.36 mm in front of `Iris` (rendering solid white in standard metallic-roughness glTF). Ship a **single opaque-safe portable glTF eye primitive** (textured iris + limbus + sclera in `[0,1]²` UVs) plus an **optional refractive cornea overlay** (`KHR_materials_transmission` / companion cornea shader) and separate wet tear-line/caruncle strip (`_WETLINE`).

### 2.2 Body Foundation — Head-to-Head Trial & 4-Layer Anatomy (Keep Topology Provisional Until M0 Decides)
Rather than discarding our existing CC0 adult body parameter space or betting upfront on 8–12 speculative wrapped archetypes, M0 runs a head-to-head trial on two contrasting body builds performing chair-rise, reach, twist, walk, and sitting:

- **Candidate A — Evolved HM08/MPFB parametric body:** Retains `pipeline/harness/space.py`'s pinned CC0 MPFB adult shape + coupled landmark space (plus **Anny [Apache 2.0]** differentiable MakeHuman-based body fitting as an optional solver accelerator), adding selective retopology and proper anatomical joints (forearm/upperarm/thigh twist, clavicle/scapula, toe roll, joint correctives).
- **Candidate B — Blender Studio v1.4.1 (CC0) realistic body:** Uses one unified Blender Studio CC0 quad body topology (excluding Rain rig) with `pipeline/harness/space.py`'s parameter space transferred onto it via registered correspondence, supplemented incrementally by original anatomical sculpts only where demonstrated deficiencies appear.

Both candidates are paired with a **four-layer anatomical body structure** assembled from verified open-source assets (never sculpted from scratch in Python) that elevates grey clay today and lines up directly for real-time body physics in Thrum later:
1. **Rigid bone proxies & sliding bony landmarks:** Start directly from the **144 individual CC0 anatomical bone meshes** already cached in `.cache/sculpt98/library/human-base.blend` (`GEO-skeletion.shoulder_scapula.L/R`, `leg_patella.L/R`, `clavicle.L/R`, `hip`, `leg_femur/fibula`, `arm_humerus/radius/ulna`, vertebrae, hands, feet, `Skull - Realistic`, `Jaw - Realistic`), plus `Eye - Realistic` (946 verts), `Hand - Realistic`, and `Foot - Realistic`.
2. **Control rig & biomechanical joint limits:** Generate twist bones (forearm, upper arm, thigh), clavicle/shoulder mechanics, heel/ball/toe foot roll, and IK/FK controls using **Blender Rigify** (built into Blender 5.3.1; GPL tool → 100% unencumbered outputs), constrained by **MyoSuite / OpenSim (Apache 2.0)** biomechanical joint arcs.
3. **~15–25 major surface-shaping muscle & tendon volumes:** Anchor/loft clean parametric muscle-tendon volumes along **MyoSuite (`MyoHub/myosuite`) / OpenSim (Apache 2.0)** 3D origin/insertion/wrapping paths (`myoArm`, `myoLeg`, `myoTorso`, `myoFullBody`) between the CC0 bones and skin — then **generate pose-space correctives via offline physics simulation (NVIDIA Newton `VBD`/`MPM` or Blender soft-body/collision over bones + muscles + teeth)** rather than guessing organic folds with Python heuristics.
4. **Subcutaneous fat & soft-tissue layer:** Per-vertex thickness, stiffness, damping, and skin-sliding maps separating tight bone-backed skin from compliant tissue (also anchoring the fat/muscle variation stretch goal in `vision.md`).

*Licensing note:* Do **not** ship derived meshes from **Z-Anatomy / BodyParts3D** (CC BY-SA ShareAlike copyleft) or **SKEL / OSSO** (noncommercial MPI/SMPL).

Whichever candidate wins on shoulder elevation, scapular motion, forearm twist, thigh-to-pelvis deformation, sitting compression, hands, and body-identity preservation becomes the single unified cast topology bridged cleanly at the neck to the winning head.

### 2.3 Three-Layer Facial Rig Architecture
Do **not** treat 52 ARKit blendshapes as the internal deformation model. Separate facial motion into three distinct layers:

1. **Animator controls:** Stable semantic actions (jaw opening/lateral/protrusion, lip compression/rounding, independent left/right corners, cheek recruitment, gaze, blink, tongue articulation). Expose **52 ARKit controls** via a clean public adapter.
2. **Anatomical motion:** Character-specific TMJ jaw hinge + anterior glide trajectory, rigid upper arch (`Head`) and rigid lower arch (`Jaw`), optical globe rotation, eyelid tracking over the corneal dome, tongue cavity support, and **bounded, anatomically plausible lip-to-tooth tissue pressure transmission** (fixing the broken coupling from `proof/115` without suppressing real outer-lip pressure response). Preserve asymmetric controls internally.
3. **Deformation response:** Joint-driven skinning + **inverse-jaw-space decomposed FACS deltas** (handling ICT's embedded 25.33° jaw rotation in `jawOpen`, plus `mouthClose`, `mouthFunnel`, `mouthPucker`, and `jawOpen = 0.5` midpoint arcs) + nonlinear compound combinations + pose-space corrective sculpts + moving folds and strain-dependent material response.

Author per-vertex **soft-tissue region & stiffness weight maps** (cheeks, neck, chest, abdomen, glutes, thighs) on the unified `Body` topology to deliver the asset-side physics contract in `vision.md` §5.

---

## 3. Decoupled Editable Master vs. Runtime Representation

### 3.1 Editable Master (`.blend`)
- Continuous, watertight quad `Body` underneath all clothing (never permanently deleting hidden body skin in the master).
- Non-destructive modifier and edit stack (`Armature` before `Multires`, layered `Identity` / `Sculpt` / `Detail` rest layers, reversible `Under outfit` mask, editable Blender hair curves, draped garment rest meshes + sim cages).
- **Authoring textures are unconstrained in Blender** (high-resolution / multi-tile allowed during authoring and look-dev); portable `[0,1]²` UV constraints are enforced during baking and runtime packaging.

### 3.2 Independently Optimized Runtime Meshes & LODs
Uniform global subdivision of a high-density head+body breaks real-time budgets (ICT-FaceKit's outer head/face/mouth/eye sockets alone are 14,034 quads → ~112k triangles at Subdiv 1). Therefore, runtime LODs are **independently region-optimized** with stable correspondence back to the continuous master:

- **Regional density:** High vertex density around lips, eyelids, nostrils, ears, and knuckles; lighter density across the torso, back, and limbs.
- **Zero UDIMs in glTF:** All exported runtime materials bake to non-overlapping **`[0,1]²` UV sheets** with welded normals/tangents across slot seams (`HeadSkin`, `BodySkin`, `Oral`, `Eyes`, plus dedicated hair/garment sheets).
- **Target LOD tiers:**
  - **LOD 0 (Cinematic / Hero close-up):** ~80k–140k total tris (regionally allocated), full skeleton (4-weight joint-lever reduced), full facial controls + pose correctives, full cards + optional GPU strands.
  - **LOD 1 (Gameplay hero):** ~35k–60k tris, <= 65 bones, 52 ARKit controls, mid cards + simplified garments.
  - **LOD 2 (Background):** ~12k–20k tris, <= 55 bones, core visemes + blink, low cards + merged skinned outfit.
  - **LOD 3+ (Crowd / Distant hook):** <= 4k tris / impostor billboard, <= 30 bones.

### 3.3 Three-Tier Runtime Portability & Modular Wardrobe
Standard glTF 2.0 evaluates morphs before skinning and does not execute Blender's pose-driver graphs or tissue projections. We separate and test **three explicit runtime capabilities**:

| Tier | Capability | Requirement |
| --- | --- | --- |
| **Tier 1** | **Portable playback** | Supplied 60 Hz baked performances (muted NLA multi-action clips, GLB-hashed `custom_aabb`) reproduce cleanly in Blender, Three.js, Godot, Unity, Unreal, and Thrum with zero custom code. |
| **Tier 2** | **Portable animation** | An independent animator replaces walk/dialogue animations using the standard humanoid skeleton + documented morph controls and gets acceptable deformation without proprietary tooling. |
| **Tier 3** | **Enhanced animation** | A documented, redistributable companion evaluator restores full nonlinear corrective logic, contact response, dynamic wrinkle/strain/blink/labial drivers, refractive cornea (`_WETLINE`), jaw-aware oral aperture shading, GPU `strands.bin`, and cloth/soft-tissue sim metadata. |

- **Modular body under wardrobe:** Never silently discard body geometry that an outfit swap might expose (`pipeline/take_export.py` caveat). Runtime exports provide explicit modular visibility regions or a complete fallback body so swapping a coat for a sleeveless garment works cleanly in external engines.
- **Mandatory `web/` & companion upgrades:**
  1. Update `web/oral.js` to evaluate lip contours **post-jaw-skinning** (not pre-skinning morph deltas alone).
  2. Upgrade `roots.bin` / `web/strands.js` from `Uint16` (65,535-tri cap) to **`Uint32`**, with attachment mapping resilient across remeshing, material splits, and LOD transitions.
  3. Rewrite `web/cornea.js` for the `[0,1]²` eye UV spec and move companion shader metadata into versioned `schema.json`.
  4. Expand `web/` camera/shadow frustums and lighting rigs from head-only busts to full-body + intimate close-up inspection.

---

## 4. AI Generator Strategy, Reconstruction & Known-Geometry Control

We use commercial generators aggressively where they raise the ceiling and gate every generative prior on measurable evidence:

| Stage | Preferred Method | Rule / Guardrail |
| --- | --- | --- |
| **1. Design & Sign-off (`01_design/`)** | **Modular capture provider:** Start with **Nano Banana (Gemini)** + **OpenAI ImageGen** using **non-compressive, feathered-edge matte blue body pigment** over sensitive areas (rendering flat on depth/normal estimators with zero straps or bra compression while complying with no-nude policies). Automatic modular fallback to **MiniMax H3-Image** (native 16–48 MP or prediction-space tiled → downscaled) if Nano Banana rejects too often, with **Qwen-Image / Z-Image-Turbo (Apache 2.0)** as a swappable open-weight provider | Original fictional adults only; bare hairless unstrained figure turnaround + dedicated close-up face/ear/hand/foot crops + separate wardrobe sheet; SHA-256 receipts, provider tag in `provenance.json`, and offline replay. |
| **2. Conditioned Views & Neutral Sculpt (`02_sculpt/`)** | **Feed-forward multi-view geometry + parametric fit + studio wrapping:** Use **VGGT-1B-Commercial** (joint multi-view cameras, depth & 3D point tracks in one pass) + **DSINE** normals / **Depth-Anything-V2-Small** + parametric body/head fit (`space.py` / **Anny [Apache 2.0]** / ICT-FaceKit 100-mode PCA), then wrap with **Blender `Shrinkwrap`/`Surface Deform`/`Data Transfer`**, **`libigl` (MPL-2.0)**, or optional paid **Faceform Wrap (`WrapCmd` CLI)** (100% owned output meshes) | **Tripo is optional, not mandatory:** keep a complete Tripo-free production path; accept Tripo only as a masked low-frequency volume prior where it measurably improves independent views. Never fit bare skin to supportive/compressive clothing. |
| **3. Rig, Motion & Performance (`03_rig/`)** | **Blender Rigify** + transferred 3-layer facial rig + 4-layer body anatomy + **physics-baked pose-space correctives** (Newton `VBD`/`MPM` or Blender collision over bones/muscles/teeth) + **Blender auto-weights / `Data Transfer` / `Preserve Volume`** + `reduction.py` for glTF. Drive speech with **NVIDIA Audio2Face-3D** (open model, free commercial ARKit 52 + jaw + tongue) and locomotion tests with **Quaternius (CC0)** / **CMU MoCap** (avoiding stiff procedural Python walks) | Never run unconstrained per-vertex optimization against contradictory 2D expression photos; never hand-paint skin weights or organic folds in raw Python when physics/built-in tools solve it cleanly. |
| **4. Surface Appearance (`04_materials/`)** | Separate **macro identity pigment** (from flat-lit multi-view captures + delighting) from **calibrated micro-skin tile maps** (regional pore normal/roughness/SSS masks for T-zone, cheeks, lips, ears) + **`xatlas` (MIT)** / Blender `SLIM` UV packing | Synthetic light-invariance tests alone are insufficient (`proof/87`); verify visually under midday sun, overcast, raking, and dim warm light. Do not rely on LLM-authored procedural noise for realistic skin pores. |
| **5. Groom, Wardrobe & Physics (`05_accessories/`)** | **Blender 5.3.1 native Hair Curves + Geometry Nodes Hair Assets (CC0)** feeding our `Uint32` scalp-pin & runtime card/`strands.bin` exporter; **pattern-based stitched clothing** (**GarmentCode [MIT]** parametric 2D→3D panels + custom pattern edits) draped onto the bare continuous body using **NVIDIA Newton / Warp (`VBD + OGC`, SIGGRAPH 2025, Apache 2.0)** for penetration-free, zero-clipping multi-layer drape + sim cage, pin weights, collision proxies, skinned fallback & modular body visibility | Real stitched cloth drape over the bare body (never sculpted onto skin); Newton's `VBD + OGC` also serves as the clean Apache-2.0 algorithmic blueprint for Thrum's runtime cloth/soft-body solver. Must support clean outfit/hair swaps and post-wardrobe neutral sculpt edit propagation. |

### 4.1 Leverage-First Policy (Where Not to Use Blind LLM Code)
Do not ask agents to invent in raw Python what existing tools, physics solvers, or 30 minutes of one-time human Blender craft solve far better:
- **One-time M0 master topology seams & UV layouts** (neck stitch between ICT-FaceKit and body, 4 clean UV seam cuts): prefer quick interactive Blender GUI polish or `xatlas` (MIT) / Blender `SLIM` over hours of brittle `bmesh` index guessing.
- **Organic corrective sculpts** (`tongueOut`, `lipRoll`, `smile + jawOpen`, shoulder/hip volume): bake from **physics simulation over real bones/muscles/teeth** first, and if the reusable M0 base master still needs artistic finish on ~6–8 hero shapes, commission/author one clean work-for-hire CC0 sculpt pass once rather than iterating LLM vertex warps.
- **Skin weighting, hair styling, cloth draping, speech & walk clips:** always leverage **Rigify + Blender weights/Data Transfer**, **Blender 5.3 Hair Geometry Nodes**, **GarmentCode + Newton `VBD + OGC`**, **NVIDIA Audio2Face-3D**, and **Quaternius CC0 / CMU MoCap**.
- **Visual taste checkpoints:** schedule brief 30-second human visual reviews on clay turnarounds, 5-second motion takes, and 4-light shaded sheets before locking any milestone.
| **6. Runtime Export & Verify (`06_export/`)** | 60 Hz glTF 2.0 (`lod0`–`lod2`) + `asset.json` companion package + `provenance.json` + Blender/Three.js/Godot/Thrum reload gates | All-vertex dense readback appropriate to each LOD + hard-seek `custom_aabb` visibility checks. |

- **Known-Geometry Control Set:** Render several rights-cleared 3D characters through known cameras and lights and feed *only* those rendered views into the reconstruction pipeline. Comparing outputs to exact ground-truth geometry, materials, and motion separates reconstruction error from contradictory AI imagery.
- **Private workspaces:** Character working folders live under `workspace/characters/<id>/` (gitignored via `workspace/.gitignore`) with immutable SHA-256 `stage.json` receipts.

---

## 5. Selective Reuse vs. Retirement

We create a clean production package `thrum_pipeline/` with an enforced import-boundary test, **extracting proven isolated routines** rather than discarding code purely by directory name:

- **Extract & preserve (with unit tests and clean interfaces):**
  - Capture/receipts/offline planning/atomic publish: `pipeline/capture_set.py`, `pipeline/workflow.py`, `pipeline/glb.py`, `pipeline/mesh.py`, `pipeline/take_master.py`, `pipeline/take_export.py`.
  - Parametric body & rig/motion algorithms: `pipeline/harness/space.py` (CC0 MPFB body space + landmarks), `pipeline/harness/reduction.py`, `pipeline/harness/articulated_clip.py`, plus proven speech timing, plantar foot locking, groom dressing, and engine verification (`proof/84–95`, `98`, `106`).
  - Inspection & native kernels: `pipeline/inspection/cohort.py`, `pipeline/inspection/control_attribution.py`, and C++ `swept.cpp`, `projector.cpp`, `hair_segments.cpp` packaged under `thrum_pipeline/native/`.
  - Viewer shading/inspection modules (`web/`), updated for the new geometry/jaw/UV contract.
- **Retire from production (keep intact in `proof/` as read-only baselines & regression fixtures):**
  - HM08-index-hardcoded facial micro-patches (`anatomy.py`, `conform.py`, `character_fit.py`, ~180 portrait patch scripts).
  - Unconstrained optimization against generated expression photos (`proof/100–116`); preserve `proof/116`'s rejected 2.96× stretch candidate as an automated regression fixture.
  - Portrait-only viewer assumptions and component-only acceptance metrics.

---

## 6. Licensing, Provenance & Privacy Guardrails

Follow the rigorous separation in [docs/provenance.md](provenance.md) and [docs/provider-terms.md](provider-terms.md): distinguish **tool/checkpoint rights**, **input rights**, **derived asset rights**, **packaged runtime content**, and **replay archives**. Every released character ships a machine-readable `provenance.json` and an explicit recipient grant covering modification, standalone redistribution, extraction, and commercial reuse.

| Component | Verified Licence Status | Policy |
| --- | --- | --- |
| **Thrum pipeline code** | **MIT** | Open source |
| **ICT-FaceKit Light** | **MIT** (preserve full USC copyright/permission notice) | Approved candidate; head-bearing derivatives carry USC-ICT MIT notice (not pure CC0) |
| **Blender Studio Human Base Meshes v1.4.1** | **CC0 1.0** (excluding Rain rig) | Approved candidate; pin archive hash |
| **MakeHuman / MPFB asset data** | **CC0 1.0** (data distinct from add-on code) | Approved candidate |
| **Anny (NAVER Labs)** | **Apache 2.0** (built on MakeHuman CC0 data) | Approved differentiable body fitting accelerator |
| **GarmentCode / `pygarment` (ETH Zurich)** | **MIT** | Approved parametric sewing-pattern generator |
| **NVIDIA Newton & Warp (`VBD + OGC`)** | **Apache 2.0** (Linux Foundation) | Approved build-time cloth draping / soft-tissue & corrective baking solver + Thrum algorithmic blueprint |
| **MyoSuite (`myo_sim`) & OpenSim** | **Apache 2.0** | Approved biomechanical muscle-tendon origin/insertion/wrapping paths & joint limits |
| **Blender 5.3.1 Rigify & Hair Geometry Nodes** | **GPL tool / CC0 assets** (100% unencumbered outputs) | Approved full-body control rig generation, twist bones, skin weight transfer & native hair grooming |
| **libigl / Open3D / xatlas** | **MPL-2.0 / MIT / MIT** | Approved mesh processing, correspondence & zero-overlap UV packing |
| **Faceform Wrap (Paid Indie/Pro)** | Paid tool → **100% owned output meshes** | Optional studio-grade CLI (`WrapCmd`) for non-rigid topology wrapping (never use Student/Trial for commercial outputs) |
| **NVIDIA Audio2Face-3D** | **NVIDIA Open Model License** (free commercial, zero royalties; MIT/Apache SDKs) | Approved speech-to-ARKit-52 + jaw + tongue performance driver |
| **Quaternius / CMU MoCap** | **CC0** (Quaternius) / **Free commercial use in projects** (CMU; no raw BVH resale) | Approved realistic walk/sit/rise test clips (avoid LAFAN1 — CC BY-NC-ND) |
| **Meta `VGGT-1B-Commercial`** | **Commercial-use licence** (non-military restriction; terms acceptance required) | Approved candidate for feed-forward multi-view camera/depth/3D reconstruction |
| **DSINE (`baegwangbin/DSINE`)** | Permissive open-source *(verify checkpoint licence file on fetch)* | Candidate monocular normal estimator alongside Apache-2.0 `Depth-Anything-V2-Small` |
| **Qwen-Image / Z-Image-Turbo / Ming-Image** | **Apache 2.0 / MIT** | Approved swappable open-weight capture providers |
| **Depth Anything V2 Small** | **Apache 2.0** (relative depth only) | Approved build-time estimator (`DA2-Base/Large` are CC-BY-NC — banned) |
| **Marigold Normals v1.1** | Code Apache 2.0; **checkpoint is CreativeML Open RAIL++-M** *(addresses output use)* | **Conditional / review required** — do not label Apache 2.0; keep modular so clean alternatives can drop in |
| **OpenAI ImageGen** | Services Agreement §4.1 assigns output rights to customer for original fictional inputs | Approved for design/reference capture (retain receipts & account scope) |
| **Google Gemini / Nano Banana** | No Google ownership claim; check attribution & Google APIs §5(e) terms | Primary Stage 1 capture provider (feathered blue pigment); retain receipts & attribution |
| **MiniMax H3-Image** | Community licence excludes US/UK/EU/South Korea & caps >\$1M without written grant | **Modular fallback / R&D unblocker** if Nano Banana rejects bare-pigment prompts; flagged conditional in `provenance.json` until written commercial clearance or open-weight swap |
| **Tripo (Studio & Developer API)** | Both agreements contain **competition clauses** and AI-identifier rules relevant to a general-purpose asset generator | **Optional / conditional** — maintain a complete Tripo-free production path until §3.2 / Developer competition terms are resolved |
| **Noncommercial, ShareAlike, or restricted assets/weights** (`MetaHuman`, `CC4`, `HumGen3D`, `3DScanStore`, `Z-Anatomy`/`BodyParts3D` [CC BY-SA], `SKEL`/`OSSO`, `MoGe`, `RMBG-2.0`, `DINOv3`, `DA2-Base/Large`, `Hunyuan3D 2.1`, `MARCUS`, `Sapiens2`) | Noncommercial, ShareAlike copyleft, territorial, or anti-redistribution restrictions | **Banned from shipping assets** (visual study / private R&D benchmark only) |

---

## 7. Verification & Holdout Rules

1. **Whole-character visual veto:** A milestone **cannot pass** if reviewers can reliably identify a disturbing defect in the full moving character, even when every subsystem passes its numerical target.
2. **Precise geometric & reload checks:**
   - Tangent stretch checks must specify reference surface, region, and deformation stage (initial targets: facial skin `<= 1.8×`, body joints `<= 2.5×`, validated against human motion aesthetics).
   - Contact tests distinguish intended contact (lip seal, plantar load), anatomical insertions, actual penetration, uncertainty, and continuous temporal sweeps (preventing `proof/106` subframe crossings).
   - Automated regression fixture: `proof/116`'s rejected 2.96× stretch / orientation-failure candidate must always be flagged and rejected.
   - All-vertex dense reload readback matched appropriately per independently reduced LOD (`p99 <= 0.4 mm`, `peak <= 2.0 mm`, bone error `< 0.01 mm`), planted foot drift `<= 0.5 mm`, and hard-seek first-frame `custom_aabb` visibility checks.
3. **Comprehensive Blind Holdouts:** Reserve **Sanaa** and **Lev** (with newly pre-locked full-body + wardrobe `01_design/` packs, noting their earlier portrait-only use in `proof/84–95`), **plus at least 2 completely unseen identities** with contrasting facial and body builds, **plus a reserved unseen dialogue clip, locomotion clip, and wardrobe combination** untouched until M4.
