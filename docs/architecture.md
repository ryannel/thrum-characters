# Thrum Characters — Canonical Architecture Contract

This document is the technical contract implementing [vision.md](../vision.md) for complete, editable, animatable digital humans. It reflects two rounds of independent critical reviews by **Carbon High** and **GPT-6.3 Astra High**, verified directly against local assets, `bpy 5.3.1`, and upstream licences.

---

## 1. Strategic Principle: Generic Surface Backbone + People Specialist Fork

Following [vision.md](../vision.md) §3 (*"One shared backbone, specialist craft per asset class — proven on people first"*), `thrum_pipeline/` separates **asset-agnostic surface craft** from **human-specific anatomy**:

- **Generic Surface Backbone (works on a house, car, prop, creature, or human):** *(See [docs/sculpt-architecture.md](sculpt-architecture.md) for the full two-layer multi-level `spsolve` + `Armature → Multires` technical contract.)*
  - Calibrated multi-view cameras (telephoto/orthographic and pinhole) and exact foreground SDF / normal / relative-depth decoding (`thrum_pipeline/sculpt/normal_depth.py`).
  - Progressive multi-level sparse normal-offset surface refinement (`thrum_pipeline/sculpt/sparse_multires.py` + `thrum_pipeline/sculpt/multires_transfer.py`) unifying our Dec 18–24 proven methods (`proof/98-sculpt`, `proof/100-cast`): 1-DOF smooth-carrier normal motion, linear Poisson edge-normal tangency, sub-pixel contour SDF, IRLS-calibrated depth, oriented-area backtracking, and exact Catmull-Clark quad-UV transfer onto Blender's `Armature → Multires` stack — requiring **zero human landmarks** inside the core solver.
  - **Sculpt Fidelity Test Suite** (`thrum_pipeline/verify/sculpt_fidelity/`): asset-agnostic sub-pixel contour error (`mm`), camera-space normal error (`°` + per-pixel error heatmap), calibrated depth error (`mm`), mesh health (`0` inverted triangles, `max_stretch`, reload parity), and held-out camera / 3D ground-truth checks.
  - Interactive multi-stage **Sculpt Inspector** (`web/sculpt.html`) and portable multi-LOD glTF + **Thrum** runtime packager (`thrum_pipeline/export/`).
- **People Specialist Fork (our current production focus):**
  - **Primary Rig — Google `GNM Body v4` (Apache 2.0):** `37,105` verts, `89` 1-segment deform joints (`88` GNM + rigid `jaw`), unified watertight head + 5-finger hands + body + separate eyes/teeth/tongue, `352` identity PCA modes, `165` FACS expressions, `638` exact `GLR vit_large` vertex correspondences (plus a planned one-time 5-toe foot graft for barefoot heroes).
  - Human-specific locks layered cleanly *around* the generic solver: `GLR vit_large` facial & ear landmarks, exact eyelid-aperture & lip-seam fitting over the eyeball, oral arch/tongue clearance, multi-camera delit skin + 4-channel dynamic wrinkles, scalp-pinned hair grooms, and layered cloth rest drapes over the continuous bare body.
- **Read-Only Historical Archive:** `pipeline/`, `proof/`, and git tags (`archive/dec18-head-poc` at `a77f71c`, `archive/dec20-ten-view-heads`, `archive/dec20-portable-plan`) remain preserved untouched for learning and benchmarking, never imported by `thrum_pipeline/`.

Prior studies proved we can build precise measurement harnesses, geometry solvers, and accurate runtime exports (`proof/84–98`, `106`), while exposing two traps:

1. **Observation/coupling failure (`proof/100–116`):** Unconstrained vertex warps against contradictory 2D AI mouth edits (`102-bearings`), wrong tooth-to-lip coupling (`115-profile`: lower profile regressed `1.15 → 4.73 mm`), and component-only checks that passed 2.96× stretch and inverted normals (`116-envelope`).
2. **Artistic ceiling gap (`proof/95-engine`):** Reloading Ivar in Godot proved a working seated-to-speaking rig while exposing how far skin, eye life, hairline integration, clothing, and face-to-head transitions remain from contemporary AAA craft.

We avoid both traps—and avoid Frankenstack tool bloat—with a **lean Mac-first Core Stack** and strict evidence gates:

> **Order of proof:**
> 1. **M0-A (Trustworthy measurements):** Fix geometry/manifest/capture gates, extract proven core utilities (`mpfb_space`, `reduction`), and set up known-geometry controls + sealed holdouts.
> 2. **M0-B (Independent foundation trials):** Compare our best Apache-2.0 / MIT / CC0 head & body candidates on 2 contrasting dev identities with equal deform skeletons, plus 1 early face-to-neck appearance & eye check.
> 3. **M0-C (First integrated vertical slice):** Assemble 1 provisional character (continuous neck, separate animator & 1-segment deform rigs, calibrated skin/eye, simple garment, 4-weight GLB) and test both authored and replacement motion in **Thrum** (primary engine target) alongside **Blender**, **Three.js**, and **Godot 4.8** (portability checks), logging any Thrum engine gaps as concrete feature requests in [docs/thrum-engine-requests.md](thrum-engine-requests.md).
> 4. **M0-D (Bounded admission experiments):** Optional advanced tools (`VGGT`, `Anny`, `Genesis`, `Newton`, `Audio2Face-3D`, `GarmentCode` patterns, shoulder muscle experiment) stay *outside* the core until they measurably beat the M0-C baseline.
> 5. **M1 (Hero ceiling) → M2 (Transfer across 3+ dev cast) → M3 (Production portability) → M4 (Blind holdout release).**

---

## 2. Core Mac Stack vs. Bounded Optional Experiments

| Tier | Components | Notes |
| --- | --- | --- |
| **Core Mac Stack (M0-D → M4)** | **Blender 5.3.1**, **Google `GNM Body v4` + `GNM Prediction`** (`GLR` 729-landmark detector, `GMR` 3D regressor, `FirstOrderFitter` with eyelid/lip collision, `OpenXRConversion`, Apache 2.0, cached locally in `.cache/gnm/`), **clean 89-joint 1-segment Deform Rig** (`88` GNM swing-twist joints + `1` rigid TMJ `jaw` bone, Rigify authoring isolated from shipped assets), **`NumPy`/`SciPy`**, extracted **`reduction.py`**, Blender UV tools, **Thrum** (`ryannel/Thrum`, primary engine target), **Three.js** + **Godot 4.8** (portability checks). *(M0-C baseline `ICT-FaceKit Light` [MIT] + `SOMA-X` [Apache 2.0] + Blender Studio 24 mm eyes [CC0] remains archived as our benchmarked baseline.)* | 100% locally runnable on Apple Silicon Mac + Python 3.13, zero CUDA requirement, clean commercial output licences |
| **Design Acquisition (Stage 1)** | **OpenAI ImageGen** & **Google Gemini / Nano Banana** (original fictional adults, compliant coverage, retained receipts & attribution) | Never silently mix providers or auto-fallback on policy refusal; treat covered regions as **uncertainty masks** (not geometrically neutral) |
| **Optional Local Experiments (M0-D+)** | **`Depth-Anything-V2-Small`** (Apache 2.0, relative depth), **`Anny`** (Apache 2.0, pinned `topology="makehuman"`), **`xatlas`** (MIT, UV packing only with preserved vertex map), **`libigl`** (MPL-2.0), **`Genesis World`** (Apache 2.0, native Apple Silicon Metal + CUDA multi-physics: FEM/MPM/PBD/cloth/muscles) | Admitted only after passing an M0-D benchmark against the M0-C baseline |
| **Optional RunPod CUDA Experiments (M0-D+ / M1+)** | **Meta `VGGT-1B-Commercial`** (commercial licence, non-military + AUP), **NVIDIA `Audio2Face-3D`** (Open Model Licence, batch-cached ARKit-52/jaw/tongue JSON curves), **NVIDIA `Newton` + `Warp`** (Apache 2.0, `VBD + OGC` cloth & soft-body contact), **standalone `GarmentCode`** (`pygarment` MIT patterns *only* — never its noncommercial Warp fork) | Batched on warm CUDA pods and shut down immediately after each block; cached outputs replay offline on Mac |
| **Banned / Excluded Pending Written Clearance** | **`DSINE`** (noncommercial §2(b)), **`GarmentCode` custom Warp fork** (§3.3 noncommercial), **`MiniMax H3-Image`** (territorial ban on US/UK/EU/KR outputs; private historical R&D only unless written worldwide grant covers redistribution), **`MyoSuite/myo_sim` & OpenSim MoBL-ARMS** (upstream academic/noncommercial model terms), **`Z-Anatomy`** (CC BY-SA ShareAlike), **`SKEL`/`OSSO`/`SMPL`/`LAFAN1`** (noncommercial), **`MetaHuman`/`CC4`/`HumGen3D`/`3DScanStore`** (anti-redistribution), **`MoGe`/`RMBG-2.0`/`DINOv3`/`DA2-Base,Large`/`Sapiens2`/`Hunyuan3D 2.1`/`MARCUS`**, **`Marigold-Normals`** (OpenRAIL++-M, conditional only) | Never enter the production dependency graph; note official **`BodyParts3D`** was corrected to **CC BY 4.0** and remains an eligible attributed reference if needed |

---

## 3. Anatomical Foundations (Verified Local Assets)

### 3.1 Primary Production Foundation (M0-D → M4): Google `GNM Body v4` + `GNM Prediction` (Apache 2.0)
- **Google `GNM Body v4` (Apache 2.0, `.cache/gnm/models/gnm_body_v4.npz`, SHA-256 `262c7a3f...`):**
  - **37,105 verts / 37,000 pure quads / 74,000 tris**, with a **single watertight `SKIN` shell** (`31,750` verts / `31,748` quads, Euler characteristic `2`, `0` boundary edges, `0` nonmanifold edges — **zero neck seam forever**).
  - Native `[0, 1]²` UVs per component matching our part contract (`SKIN`, `LEFT_EYE_INTERIOR`, `LEFT_EYE_EXTERIOR`, `RIGHT_EYE_INTERIOR`, `RIGHT_EYE_EXTERIOR`, `TEETH_AND_GUMS` [1,440 upper + 1,440 lower], `TONGUE` [933 v / 912 quads]), plus **53 anatomical vertex groups** (forehead/brow/orbital/nose/cheek/lip/chin/ear/iris/pupil/sclera/mouth-sock).
  - **352 decoupled identity dims** (`61` skeletal bone-length + `291` soft-tissue/face/teeth/hand/eye), **383 facial expression dims**, and **88 swing-twist deform joints** (`max 5` weights, only 480 verts > 4 weights; `-1.24%` raw seated volume loss).
  - **Contract extensions locked in `assets/contract/gnm_schema.json`:** add **1 rigid TMJ `jaw` bone** driving `lower_teeth_and_gums` (`89` 1-segment deform joints total, `0.000 mm` non-rigid tooth shear) with inverse-jaw expression factorization; reduce to 4 weights via `thrum_pipeline/export/reduction.py`; add general pose-space body correctives (fixing raw 159° armpit/hip stretch); and keep `eye_interiors` opaque-safe for Tier 1a with `eye_exteriors` as optional clearcoat corneas.
- **Google `GNM Prediction` (Apache 2.0, `.cache/gnm/gnm/prediction/`):**
  - `GLR` (729 dense facial + intraoral 2D landmarks with uncertainty `sigma`), `GMR` (feed-forward 3D head identity/expression/pose regressor), `FirstOrderFitter` (multi-view shared-identity optimizer with `eyeball_collision.py` and `sticky_lips.py`), and `OpenXRConversion` (bidirectional `383 PCA <-> 68 OpenXR blendshapes` + tongue/wink postprocessors).

### 3.2 Prior M0-B / M0-C Foundation Archive (Verified Apache 2.0 / MIT / CC0)
1. **Meta `MHR` (Momentum Human Rig — Apache 2.0, `.cache/sculpt98/library/mhr-assets-v1-{common,lod0}.zip`):**
   - Verified `Apache License 2.0` (`LICENSE.txt` inside archives).
   - **127 anatomical joints** (`c_jaw`, `c_teeth`, 5-joint tongue `c_tongue0`–`4`, `l_eye`/`r_eye`, clavicles, multi-segment twist bones on upper/lower arms, wrists, legs, and neck, plus 3-joint anatomical ankles `talocrural`/`subtalar`/`transversetarsal` + `ball`), **198 joint limits**, **45 identity parameters**, **72 artist-sculpted FACS-following expressions**, **built-in sparse neural pose correctives** (`posedirs_sparse_mask (3000, 750)`), **7 built-in LODs (`LOD 0`–`6`)**, differentiable PyTorch on Apple Silicon, and built-in `.glb` export.
2. **NVIDIA `SOMA-X` (Apache 2.0, `.cache/sculpt98/library/SOMA_neutral.npz`):**
   - **18,056 verts / 18,054 pure quads** trained on 9,326 SizeUSA + 303 Triplegangers scans, **128 identity PCA modes**, clean UVs & mirror symmetry, built-in **neural pose correctives (`correctives_model.pt`)**, `SOMA_template_rig.usda`, and pre-computed wraps bridging **SOMA-X ↔ MHR (`MHR/SOMA_wrap_lod1.obj`)** and **Anny**.
3. **USC `ICT-FaceKit` Light (MIT — fetch & hash-pin):**
   - 26,719 head verts (`9,409` face, `2,046` mouth socket, `4,412` teeth, `2,977` welded gums/tongue, eyeballs, lacrimal/caruncle), 100 identity PCA modes, 53 Light Stage FACS shapes (no `tongueOut`; preserve USC MIT notice). Requires M0-B oral surgery (splitting welded gums/tongue cleanly with a skinned oral-floor sleeve) and portable single-shell eyes.
4. **Blender Studio Human Base Meshes v1.4.1 (CC0 1.0, `.cache/sculpt98/library/human-base.blend`):**
   - `GEO-body_female_realistic` and `GEO-body_male_realistic`: 10,582 verts, 10,590 faces (matching face connectivity; 20 head triangles removed on neck cut; 9×4 UDIMs; 2,669 rotated polygon loop starts to normalize before loop-indexed transfer), Level-3 Multires anatomy.
   - `Skeleton - Realistic`: **135** CC0 mesh objects (68 unique datablocks, unapplied `SUBSURF`/`MIRROR`; **3 right-side bones `leg_femur.R`, `shoulder_scapula.R`, `clavicle.R` carry negative scale `(-1, 1, 1)`** and must have transforms applied & normals recalculated before any collision use).
   - `Eye - Realistic` is 33.7 mm (1.4× oversized), untextured, and dual-shell—do **not** drop in raw; extract the 24 mm single-shell body eyeball (546 verts) as the portable opaque-safe eye base + separate optional refractive cornea (`CorneaLeft/Right`).
5. **HM08 / MPFB2 CC0 Incumbent (`thrum_pipeline/body/mpfb_space.py`):**
   - 13,380-vert continuous quad body with 29+ adult parametric axes and coupled skeletal landmarks.

### 3.3 Three-Layer Facial Architecture & Three-Rig Body Separation
- **Three facial layers:** (1) Animator controls (semantic actions + ARKit-52 adapter—never treat ARKit as the internal deformation model), (2) Anatomical motion (single authoritative TMJ jaw trajectory, rigid upper/lower dental arches, optical globe/lid tracking, tongue articulation, bounded anatomically plausible lip-to-tooth tissue pressure, preserving asymmetry), (3) Deformation response (joint skinning + inverse-jaw-space FACS + authored/calibrated compound correctives + moving folds/strain).
- **Three distinct body rigs (preventing Rigify Bendy Bone / glTF / GPL traps):**
  1. **Animator rig:** Optional Rigify / facial control board inside authoring sessions (keep Rigify's GPL UI Python scripts cleanly separated from redistributable masters).
  2. **Deform rig:** Explicit, stable 1-segment bone hierarchy (`bbone_segments = 1`, no `ORG-`/`MCH-` parenting, explicit twist bones) with linear portable deformation + documented corrective channels.
  3. **Runtime rigs:** Independently region-optimized LOD meshes and 4-weight joint-lever reduced skins (`thrum_pipeline/export/reduction.py`) validated against the evaluated master.

---

## 4. Decoupled Master, 4-Tier Portability & Physics-Ready Companion Data

### 4.1 Editable Master vs. Runtime LODs
- **Editable Master (`.blend`):** Continuous watertight `Body` underneath clothing (`Armature` before `Multires`; `4^L` quad-UV stencils restricted strictly to pure-quad skin), unconstrained authoring texture resolution/tiles, editable Blender 5.3 Hair Curves (`procedural_hair_node_assets.blend` CC0 groups), draped garment rest meshes + sim cages.
- **Runtime LODs (`lod0`–`lod2` + LOD 3+ crowd hook):** Independently region-optimized meshes (dense lips/lids/face, lighter torso/back), strict **`[0,1]²` UVs (zero UDIMs in glTF)**, 60 Hz animation sampling, muted NLA multi-action export, modular body-under-wardrobe visibility (or complete fallback body so outfit swaps never expose deleted skin), and canonical-scalp hair attachment tables mapped per LOD (not brittle `Uint16` primitive indices).

### 4.2 Four Operational Portability Tiers (Thrum-First + Portability Checks)
**Thrum** ([`ryannel/Thrum`](https://github.com/ryannel/Thrum)) is our **primary target engine**; **Three.js** and **Godot 4.8** serve as independent third-party portability checks so we prove our packages never become a walled garden. Every gap uncovered while cooking, animating, shading, or simulating real digital humans in Thrum is recorded as a concrete, reproducible engine feature request in [docs/thrum-engine-requests.md](thrum-engine-requests.md) to drive Thrum's maturity directly.

| Tier | Capability | Required Proof |
| --- | --- | --- |
| **Tier 1a** | **Stock playback** | Ordinary GLB import in **Thrum** (primary) plus **Blender**, **Three.js**, and **Godot 4.8** (portability checks) with zero companion code and documented stock import settings |
| **Tier 1b** | **Configured playback** | Reproducible 60 Hz cook/import + GLB-hashed `custom_aabb` installation path eliminating hard-seek culling (`proof/95-engine`) |
| **Tier 2** | **Portable animation** | Independent animator replaces walk & dialogue clips using the exported deform rig + documented morphs and retains acceptable deformation in Thrum and portability targets |
| **Tier 3** | **Enhanced animation** | Redistributable companion evaluator restores nonlinear pose correctives (e.g., sparse neural pose correctives / ML Deformer), jaw-aware oral shading, `[0,1]²` cornea/eye shading, GPU strand hair, and cloth/soft-tissue simulation — piloted first in **Thrum** and our `web/` lab |

### 4.3 Asset-Side Physics Companion Data (Solver-Agnostic: NeDO / Newton / Genesis / Chaos / Thrum)
Following [vision.md](../vision.md) §5, the **engine** owns the runtime solver (e.g., **NVIDIA NeDO** 110K-param physics-energy GNN, **NVIDIA Newton `VBD + OGC`**, **Genesis World** Metal/CUDA FEM/MPM, or Thrum's Rust solver), and **the asset** ships clean, solver-agnostic physical companion data plus a skinned fallback:
- **Garments:** Non-intersecting rest-drape sim cage, explicit seam/fold edges, per-panel physical energy parameters (`density_kg_m2`, `stretch_stiffness`, `poisson_ratio`, `bend_stiffness`, `thickness_mm`, `friction`), `pin_weights`, **`layer_index`** (`0`=skin/adipose, `1`=base/tight, `2`=mid, `3`=outer), and **`coupling_mode`** (`tight_coupled_compression` vs. `loose_draped`).
- **Soft tissue & volumetric flesh readiness:** Keep outer `Body` watertight and internal bone collision proxies closed with positive outward normals (fixing negative-scale bones) + per-vertex regional `thickness`, `stiffness`, `damping`, and `sliding` maps (`bone_pinned`, `muscle`, `adipose`, `skin`), so downstream M3/Thrum packaging can deterministically generate closed tetrahedral/prism flesh cages (`fTetWild`/`Gmsh`) for volumetric FEM/NDG/NeDO/Chaos Flesh solvers.

---

## 5. Appearance, Capture & Verification Policy

### 5.1 Solving the Skin & Eye Ceiling Early (Nano Banana Hybrid)
Direct multi-view AI photo projection blurs pores (`r = 0.009` cross-view pore correlation in `proof/83-body/HANDOFF.md`) and leaves neck/ear transitions jarring (`.cache/engine95/ivar/bounded/sheet.jpg`). Instead:
- **Macro + Meso identity:** Project and delight approved reference views for base complexion, undertones, freckles, moles, lip tone, and unique facial marks.
- **Micro-skin & iris:** Generate **orthogonal, flat/cross-polarized macro swatches** of that character's forehead, cheek, nose, lip, and body skin + straight-on macro iris via Nano Banana / OpenAI (or use one rights-cleared CC0/owned micro-skin library), convert into calibrated physical-mm-scale **tileable micro-normal + cavity + roughness maps**, and blend across face, ears, neck, hands, and body via regional masks.
- **Covered body zones:** `proof/83-body/FRONT.md:109–128` proved feathered blue pigment shifts predicted normals (`1.47°–3.99°`) and depth (`1.5–2.0 mm`) and `proof/82` showed chest/hip albedo voids. Treat covered regions honestly as **uncertainty masks** infilled by the anatomical model + matched bare-skin albedo completion.

### 5.2 Strict Verification, Provenance & Holdouts
- **Whole-character visual veto:** No milestone passes if reviewers can reliably identify a disturbing defect in the full moving character, even when every numerical gate passes.
- **Mandatory geometric & reload gates (`thrum_pipeline/verify/geometry.py`):** Reject `NaN`/`Inf`, improper rotations, inverted normals, extreme stretch (`> 1.8×` facial, `> 2.5×` body), **extreme compression / area collapse** (`min_stretch < 0.35` or `min_area_ratio < 0.25` facial), explicit validated region IDs (no prefix fallbacks), continuous swept contacts, all-vertex dense reload (`p99 <= 0.4 mm`, `peak <= 2.0 mm`, bone `< 0.01 mm`), and the real archived `proof/116` `band1` regression test.
- **Honest provenance (`provenance.json`):** Enforce strict relative paths and 64-char hex SHA-256 digests; record distinct rights for development use, editable delivery, runtime delivery, and replay distribution.
- **Blind holdouts:** Reserve **Sanaa**, **Lev**, **2 completely unseen identities**, plus a **reserved unseen dialogue, walk, and wardrobe combination** untouched until frozen M4 evaluation (enforced in code by `assert_not_holdout`).
