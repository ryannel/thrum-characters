# Thrum Characters — Canonical Architecture Contract

This document is the single technical contract implementing [vision.md](../vision.md) for complete, editable, animatable digital humans. It replaces the ad-hoc portrait-head stack and `proof/100–116` micro-patching loops with one clean, repeatable pipeline.

*(Revised after independent review by Carbon High; incorporates upstream `USC-ICT/ICT-FaceKit`, `web/`, `sources/`, and `proof/84–116` findings.)*

---

## 1. Core Architectural Decisions

### 1.1 Why we are resetting
Prior studies (`proof/01` through `proof/116`) established both real engineering wins and three structural dead ends:

1. **Coarse base cage & incomplete skeleton:** `templates/base.obj` (HM08) has only 13,380 body vertices (1,405 torso/hip verts, 418 inner-mouth verts at 7.53 mm median edge length, 13/8 half-lip verts) and `rig.mixamo.json` has 52 bones with **no jaw bone, no forearm/upperarm/thigh twist bones, no scapula/clavicle split, and no tongue/lid joints**. Driving close-up speech and lip roll purely with linear MakeHuman `faceunits01` morphs forced dozens of brittle correctives.
2. **Chasing inconsistent 2D AI expression photos:** Optimizing unconstrained per-vertex deltas to fit multi-view AI mouth edits (`proof/100–116`) caused profile collapse (`1.15 → 4.73 mm`), 2.96× tangent stretch, and normal inversions while passing component-only silhouette metrics.
3. **Codebase sprawl:** `pipeline/` grew to 702 `.py` files (~120k LOC), with 382 unreachable from `thrum.py` and 211 transitive imports triggered by `anatomy.py`.

### 1.2 The new foundation (Option 1 — Hybrid Open Master)
We combine **permissively licensed, studio-grade anatomical base assets** with **commercial & open AI generators** (OpenAI, Google Gemini / Nano Banana, Tripo paid API) where AI excels:

| Layer | Canonical Choice | Licence / Attribution | Role |
| --- | --- | --- | --- |
| **Head, Oral Cavity & FACS Prior** | **USC ICT-FaceKit Light** (26,719 head verts: 9,408 face, 4,412 teeth, 2,977 welded gums/tongue surgically split in M0, 2,045 mouth socket, eyeballs, lacrimal/caruncle; 53 Light Stage FACS blendshapes + 100 identity PCA modes) | **MIT** *(preserve USC-ICT copyright notice)* | High-craft quad facial topology, dense lip/mouth/lid loops, realistic teeth/gums/tongue/eye geometry, and real Light Stage facial deformation prior |
| **Body Base Mesh** | **One unified canonical quad body topology** derived from **Blender Studio Human Base Meshes v1.4.1** (excluding Rain rig), with opposite sex + 8–12 sculpted/CC0 body archetypes wrapped onto the **identical vertex/UV topology** as parametric body macro basis shapes | **CC0 1.0** | Continuous watertight body beneath clothing, shared UVs/weights/masks across the entire cast, parametric body fitting, and cross-cast wardrobe swaps |
| **Anatomical Deformation Rig** | **Unified Full-Body + Oral Skeleton + Inverse-Jaw-Space Hybrid FACS** | **MIT + CC0** | Adds rotational **Jaw** (TMJ hinge + anterior glide), **EyeLeft/EyeRight**, **Tongue** (3–4 joints), **Forearm/UpperArm/Thigh Twist**, **Clavicle/Scapula**, **Toe roll**, soft-tissue stiffness maps, and a canonical retarget map (Mixamo / glTF Humanoid / Unity / Godot / Unreal / Thrum) |
| **Design, Neutral 3D & Texture Generation** | **OpenAI ImageGen**, **Gemini / Nano Banana**, **Tripo Paid API** (modular provider interface), plus Apache-2.0 local normal/depth estimators (**`Marigold-Normals-v1.1`**, **`Depth-Anything-V2-Small`**) | Broad commercial output rights on paid tiers *(per-character release tier recorded in `provenance.json`; see §5)* | Concept turnaround sign-off, guarded low-frequency neutral 3D guide volume, multi-view close-up relief & flat-lit skin capture, optional macro expression calibration & wrinkle texture evidence |
| **Editable Master & Runtime Package** | **Blender `.blend`** + **glTF 2.0 (`.glb`)** + **Companion JSON/PNG/BIN** | **MIT-encumbered head + CC0 body + per-character release tier** *(standalone commercial use, editing & redistribution; see §5)* | Non-destructive layered master + portable baseline + advanced shading/physics companion data |

> **Hard Rule on AI vs. Rig:**
> - **Neutral identity geometry** is fitted in three stages: articulated pose + M0 head/body PCA fit → guarded low-frequency Tripo volume prior (masked out on hands, feet, ears, facial apertures, and garment zones) → close-up crop + Apache-2.0 consensus normal relief.
> - **Facial & body motion** comes from the **anatomical rig + inverse-jaw-space FACS transfer + posed-space inner-mucosa sliding contact projection** first. 2D AI expression references are used *only* for low-DOF macro scalar calibration and dynamic wrinkle/strain texture baking — **never** for unconstrained per-vertex mouth warping.

---

## 2. Reusable Wins Carried Forward vs. Quarantined Legacy

### 2.1 Keep & Port into the Clean Trunk
The clean trunk lives in a new top-level package `thrum_pipeline/` (zero imports from legacy micro-patch modules, enforced by unit test). We reuse and generalize these proven designs:

1. **Non-destructive Blender master & export** (`pipeline/take_master.py`, `pipeline/take_export.py`, `pipeline/glb.py`, `pipeline/mesh.py`, `proof/98-sculpt/SECONDARY.md`, `REDUCTION.md`):
   - Continuous quad `Body` with reversible `MASK` ("Under outfit"), **`Armature` before `Multires`** modifier order, layered rest edits (`Identity`, `Sculpt`, `Detail`), and exact Catmull-Clark limit-stencil / `4^L` quad-UV hierarchy (**restricted strictly to pure-quad `Body`**, never applied to triangulated oral/ocular sub-meshes).
   - Joint-lever 4-weight glTF skinning reduction + canonical swing correctives for portable exports.
2. **Cross-engine playback hygiene** (`proof/84-take`, `88-eyes`, `92-speech`, `93-groom`, `95-engine`):
   - 60 Hz animation sampling, muted NLA multi-action export, GLB-hashed `custom_aabb` companion bounds (`pipeline/take_bounds.mjs`), coupled 2-joint leg IK with plantar pad locking, and automated Blender + Three.js + Godot/Thrum reload verification with **all-vertex dense readback** and **hard-seek first-frame visibility checks**.
3. **Runtime companion-data & shader contract** (`web/materials.js`, `cornea.js`, `oral.js`, `hair.js`, `strands.js`, `beard.js`):
   - RGB wrap SSS + `_TISSUE` thinness transmission, dual-lobe specular, morph-driven `wrinkles`/`strain`/`blink`/`labial` atlases, corneal dome refraction + `_WETLINE` tear meniscus, dynamic head-space oral aperture lighting, dual-representation hair (Blender curves → LOD cards + `strands.bin`/`roots.bin` with 3D optical-depth self-shadowing & scalp triangle pins), and `beard.bin`.
   - **Mandatory M0/Viewer upgrades:** Upgrade `roots.bin` triangle indices in `web/strands.js` from `Uint16` (65,535-tri cap) to **`Uint32`**; rewrite `web/cornea.js` for the M0 `[0,1]²` eye UV spec; replace HM08-specific `__lining_*`/`__lid_*` private hooks in `web/oral.js` and `web/cornea.js` with explicit companion metadata declared in `schema.json`.
4. **Offline-first caching, receipts & native C++ kernels** (`pipeline/capture_set.py`, `workflow.py`, `swept.cpp`, `projector.cpp`, `hair_segments.cpp`):
   - SHA-256 input fingerprinting, `--plan` cost/work dry-run, `--offline` strict replay, atomic build-before-publish, and cleanly packaged C++ contact/projection kernels under `thrum_pipeline/native/`.

### 2.2 Quarantined Legacy (Read-Only Baselines)
Do not delete `sources/` or `proof/`, and **do not import** any of the following into `thrum_pipeline/`:
- `pipeline/{anatomy,conform,character_fit,articulation}.py` and the ~180 HM08-index-hardcoded portrait patch scripts.
- `pipeline/{harness,inspection,depth,clay,turnaround,sculpt}/` (proof-only experimental code; algorithms may be cleanly re-implemented if needed, never imported directly).
- `proof/83-body/krea*.py` and `proof/100-cast` through `proof/116-envelope`.

---

## 3. Canonical Base Master Specification (M0 Contract)

Every downstream stage and parallel worker depends on the frozen Day-0 `schema.json` v0 interface spec and the M0 base master (`assets/master/base_master.blend` + `assets/master/schema.json`):

### 3.1 Topology, Oral Surgery & Unified Cast Mesh
- **Coordinate system:** Right-handed, Y-up in glTF (+Z forward, 1 unit = 1 metre); Blender Z-up converted deterministically on export. Standing heel-to-crown reference heights calibrated in metres.
- **Single Unified Body Topology:**
  - `Body` fuses **ICT-FaceKit outer skin** (`[0:14061]`, pure quads, 54-vert lower-neck loop) onto **one** canonical CC0 quad body derived from **Blender Studio v1.4.1** via a clean quad neck bridge, producing a single continuous watertight skin mesh beneath clothing.
  - **Parametric Body Macro Basis (M0):** Non-rigidly wrap the opposite Blender Studio v1.4.1 sex mesh plus **8–12 sculpted/CC0 archetypes** (male/female, tall, petite, heavy/curvy, lean, muscular, older) onto this **exact same `Body` vertex/UV topology**, paired with coupled joint-center regressors. Every character in the cast shares identical body + head vertex indices, UVs, `_TISSUE`/stiffness masks, and `Under outfit` mask groups.
- **Explicit M0 Oral Surgery on ICT-FaceKit:**
  - Upstream ICT-FaceKit `#5 Gums and tongue` (`[14062:17038]`, 2,977 verts) is **one welded mesh** containing triangles, and ICT-FaceKit omits `tongueOut`.
  - In M0, surgically separate and clean the oral interior into:
    1. `UpperTeeth` & `UpperGums` — Rigidly parented to `Head` (with recessed root skirt tucked cleanly inside `MouthSocket`).
    2. `LowerTeeth` & `LowerGums` — Rigidly parented to `Jaw`, joined to the upper mouth socket by a **skinned retromolar / oral-floor sleeve** so wide openings never tear oral-floor holes.
    3. `Tongue` — Retopologized pure-quad cage driven by 3–4 tongue bones + authored `tongueOut` and speech shapes (bounded cleanly inside the oral cavity).
  - Keep `4^L` Catmull-Clark quad-UV Multires stencils restricted strictly to pure-quad `Body` (never run on triangulated teeth/gums/eyes).
- **Portable Eyes (No Dual-Shell Opaque Occlusion):**
  - Do **not** ship ICT-FaceKit's Unreal dual-shell opaque sclera sitting 1.36 mm in front of a separate iris mesh (which renders solid white in standard glTF metallic-roughness).
  - Ship `EyeLeft` / `EyeRight` as a **single portable glTF eye primitive** (textured iris + limbus + sclera in `[0,1]²` UV space that renders faithfully with zero custom code) plus an **optional refractive cornea overlay** (`KHR_materials_transmission` / companion `cornea.js` shader) and separate wet tear-line / caruncle strip (`_WETLINE`).
- **Eyelashes / Eyebrows:** Separate groom/card layers anchored via `Uint32` lid/brow triangle pins (never baked into skin albedo).

### 3.2 UV Layout (Zero UDIMs in Runtime Exports)
- **UDIMs (`u > 1`) are forbidden in exported glTFs** (upstream ICT-FaceKit uses UDIMs 1001–1007, which wrap/tile in glTF 2.0).
- Every material slot uses clean, non-overlapping **`[0,1]²` UVs** with welded normals/tangents across slot seams:
  - `HeadSkin` (4K — unifies ICT `M_Face` + `M_BackHead` onto one sheet with seam placed outside face/front-neck, avoiding temple/ear material splits).
  - `BodySkin` (4K — torso, arms, hands, legs, feet).
  - `Oral` (2K — upper/lower teeth, gums, oral floor, tongue).
  - `Eyes` (2K — iris, sclera, tear meniscus).
- Hair and garments carry dedicated `[0,1]²` material atlases.

### 3.3 Skeleton, Inverse-Jaw-Space Hybrid FACS & Soft-Tissue Data
- **Body skeleton (~70–80 deform bones):** Standard humanoid spine/neck/head/limbs/5-finger hands + **forearm twist, upper-arm twist, thigh twist**, **clavicle/scapula**, **toe roll**, and **heel/ball pivot helpers** — with a lossless retarget config mapping to Mixamo / glTF Humanoid / Unity / Godot / Unreal / Thrum.
- **Facial & Oral skeleton:**
  - `Jaw` bone at the anatomical TMJ with coupled rotational hinge + anterior glide.
  - `EyeLeft`, `EyeRight` at optical globe centers.
  - `Tongue0`–`Tongue3` articulated chain.
- **Inverse-Jaw-Space Hybrid FACS (52 Public ARKit Controls):**
  - Map ICT-FaceKit's 53 Light Stage shapes (recombining split `browInnerUp_L/R` and `cheekPuff_L/R` where ARKit is unified, and adding the authored `tongueOut` shape) to the **52 public ARKit control names**.
  - Because ICT-FaceKit `jawOpen.obj` already encodes `25.33°` tooth rotation + `[-2.24, -2.08]` cm translation, decompose `jawOpen`, `mouthClose`, `mouthFunnel`, and `mouthPucker` in **inverse-jaw-skinned local space** with an explicit **`jawOpen = 0.5` midpoint arc corrective** — ensuring mid-opening chords and `mouthClose` track true TMJ rotation without lip collapse.
  - Author explicit arc/contact correctives for `mouthRollUpper/Lower` (preserving vermilion thickness over teeth), `eyeBlinkLeft/Right` (curved lid over corneal dome, zero sclera poke-through), and compound `smile + jawOpen` / `blink + smile` states.
  - Declare all companion shader drivers (33-station head-space lip contours for `oral.js`, lid-curve profiles for `cornea.js`) explicitly in `schema.json`.
- **Body Correctives & Soft-Tissue Maps:**
  - 12+ quaternion-driven pose-space correctives (shoulder, elbow, hip, knee, ankle) keeping peak strain bounded.
  - Per-vertex **soft-tissue region & stiffness weight maps** (cheeks, neck, chest, abdomen, glutes, thighs) authored on the unified `Body` topology and exported in companion data to satisfy `vision.md` §5.

### 3.4 LOD & Performance Budgets
| Tier | Target Use | Total Triangles (`Body` + Oral + Eyes) | Skeleton | Facial Morphs | Hair / Garments |
| --- | --- | ---: | --- | --- | --- |
| **LOD 0** | Cinematic / Hero close-up | ~80k–140k tris (Subdiv 1 `Body`) | Full (~75–85 bones, 4-weight reduced) | 52 ARKit + pose correctives | Full cards + optional GPU `strands.bin` + full garments |
| **LOD 1** | Gameplay hero | ~35k–60k tris (Subdiv 0 `Body`) | Full humanoid + jaw/eyes (<= 65 bones) | 52 ARKit | Mid-density cards + simplified garments |
| **LOD 2** | Mid/Background | ~12k–20k tris | Core humanoid + jaw (<= 55 bones) | Core visemes + blink (16–20) | Low cards + merged skinned outfit |
| **LOD 3+** | Crowd / Distant *(hook)* | <= 4k tris / impostor billboard | Core 24–30 bones | None / baked | Baked shell / impostor |

---

## 4. Six-Stage Pipeline & Data Contract

Each character lives under `workspace/characters/<id>/` (private inputs/caches stay out of git) with immutable stage manifests (`stage.json` with SHA-256 input/output digests):

| Stage | Directory | Inputs | Outputs | Provider / Compute |
| --- | --- | --- | --- | --- |
| **1. Design Sign-off** | `01_design/` | Text brief / inspiration notes + likeness-hygiene check | Approved neutral full-body turnaround (front, 3/4, profile, rear in minimal fitted attire), dedicated **close-up portrait, ear, hand & foot crops**, separate wardrobe sheet, `design.json` receipts | OpenAI ImageGen / Gemini (interactive with creator) |
| **2. Neutral Sculpt** | `02_sculpt/` | `01_design/` + `base_master.blend` | **3-step neutral solve:** (1) joint camera + skeleton stance + M0 head/body PCA fit to turnaround; (2) posed Tripo paid 3D guide used **only as a low-frequency volume prior masked out on hands, feet, ears, facial apertures, and garment zones** (smooth M0 body PCA infills covered torso/chest/pelvis skin cleanly); (3) high-res close-up crop + Apache-2.0 consensus normal (`Marigold-Normals-v1.1` / `Depth-Anything-V2-Small`) clay relief → `neutral_master.blend` | Tripo Paid API + local Apache-2.0 normal/depth + CPU/GPU wrap |
| **3. Rig & Motion Transfer** | `03_rig/` | `02_sculpt/` + `base_master.blend` (+ optional 2–3 expression calibration sheets) | Joint repositioning via coupled regressors, rigid upper/lower dental arch + TMJ seating **first**, skin-weight + soft-tissue map transfer, inverse-jaw-space FACS deformation transfer, **posed-space inner-mucosa sliding contact projection** (clears crowns without moving outer lip profiles), optional low-DOF scalar expression calibration → `rigged_master.blend` | Deterministic local Python/Blender (optional Gemini expression refs for scalar calibration only) |
| **4. Delit Surfaces & Eyes** | `04_materials/` | `03_rig/` + flat-lit multi-view captures | Delit PBR maps (`albedo`, `roughness`, `normal`, `micro_normal`, `_TISSUE`), calibrated `[0,1]²` iris/sclera/cornea maps, morph-driven `wrinkles` / `strain` / `blink` / `labial` atlases (verified by synthetic relighting invariance test) | Gemini / OpenAI flat-lit views + local projection & delighting |
| **5. Groom, Wardrobe & Physics** | `05_accessories/` | `03_rig/` + `04_materials/` + wardrobe sheet | Editable Blender hair curves → runtime LOD cards + `Uint32` `roots.bin`/`strands.bin` + collision envelope; optional `beard.bin`; separate draped garments with sim cage, pin weights, collision proxies, skinned fallback & reversible body `MASK` (`hero_master.blend`) | Local Blender curves/cloth + optional Tripo/Gemini outfit/hair shape guides |
| **6. Runtime Export & Verify** | `06_export/` | `05_accessories/` | `lod0.glb`–`lod2.glb` (60 Hz, 4-weight reduced, `[0,1]²` UVs, Khronos-valid), `asset.json` companion manifest, `custom_aabb`, sockets, physical surface tags, `provenance.json`, Blender/Three.js/Godot/Thrum dense verification report | Deterministic local export + headless visual/metric checks |

### 4.1 Runtime Package Contract (Portable + Companion)
Every exported character delivers:
1. **Editable Master (`hero_master.blend`):** Layered, non-destructive Blender file with packed textures, continuous unmasked `Body`, editable groom curves, wardrobe, soft-tissue masks, and rig controls.
2. **Portable Baseline (`lod0.glb`, `lod1.glb`, `lod2.glb`):** Standard glTF 2.0 (rig + 52 ARKit morphs + 60 Hz clips + `[0,1]²` PBR metallic-roughness + single-mesh opaque-safe eyes + skinned clothing/hair fallbacks) that loads cleanly with zero custom code in Blender, Three.js, Godot, Unity, Unreal, and Thrum.
3. **Companion Data (`asset.json` + companion PNGs/BINs):** Unlocks advanced skin SSS (`_TISSUE`), dynamic wrinkle/strain/blink/labial atlases, refractive cornea/tear line (`_WETLINE`), head-space oral lighting contours, `Uint32` GPU strands (`strands.bin`), cloth & soft-tissue stiffness/sim metadata, collision proxies, sockets, physical surface tags, and GLB-hashed `custom_aabb`.

---

## 5. Licensing, Provenance & Privacy Guardrails

1. **Honest Per-Character Release Tiers (No Over-Claiming CC0):**
   - Pipeline implementation is **MIT**. Base master combines **MIT** (USC ICT-FaceKit head — copyright notice preserved) and **CC0 1.0** (Blender Studio body). Therefore, head-bearing characters carry the USC-ICT MIT notice and are **not** labelled pure CC0.
   - Every character ships a machine-readable `provenance.json` declaring every file's source, digest, and verified release tier:
     - `MIT-Open` (pure MIT/CC0 local & Apache-2.0 estimators)
     - `Permissive-Commercial` (original fictional OpenAI/Gemini paid inputs + MIT/CC0 base)
     - `Pending-Tripo-3.2-Review` (until Tripo §3.2 competitive-tool & AI-marker clauses are confirmed for standalone redistribution; Stage 2's guide interface stays swappable so a pure multi-view Apache-2.0 path can drop in without redesign)
2. **Banned from the shipping pipeline (R&D/benchmark only if ever needed):** Noncommercial or redistribution-restricted models/bases (`MetaHuman`, `CC4`, `HumGen3D`, `3DScanStore`, `MoGe`, `RMBG-2.0`, `DINOv3`, `Depth-Anything-V2-Base/Large` [CC-BY-NC], `Hunyuan3D 2.1`, `MARCUS`, `Sapiens2`, `MiniMax H3`).
3. **Likeness & Privacy:** Original fictional designs only; private captures, receipts, credentials, and `.blend` caches stay out of git.

---

## 6. Verification & Holdout Rules

1. **Visual gates override component metrics.** No single mask IoU or landmark RMS passes a milestone. Every stage review inspects whole-subject renders (plain grey clay and shaded) from **unfamiliar angles, under moving light, through motion midpoints, and after clean reload**.
2. **Hard geometric & reload checks:**
   - Zero inverted normals, zero sclera/dental/garment/hair interpenetration, facial tangent stretch `<= 1.8×`, body joint stretch `<= 2.5×`, planted foot drift `<= 0.5 mm`.
   - **All-vertex dense readback** after glTF reload (`p99 <= 0.4 mm`, `peak <= 2.0 mm`, bone error `< 0.01 mm`) plus **hard camera/time-seek first-frame visibility checks** confirming `custom_aabb` prevents frustum culling.
3. **Pre-Locked Blind Holdouts:** Because existing `sources/sanaa` and `sources/lev` contain portrait fronts only and were evaluated in head-only `proof/84–95`, we pre-generate and hash-lock sealed full-body + wardrobe `01_design/` packages for **Sanaa**, **Lev**, and a **third unseen non-standard body build** *before* Stage 2–6 code begins, keeping all three completely untouched until the frozen M4 blind transfer run.
