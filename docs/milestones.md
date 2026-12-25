# Thrum Characters — Milestone Plan & Teamwork Contract

This document defines the Day-0 interface freeze, ordered milestones (`M0`–`M4`), and parallel `/teamwork` execution lanes for [docs/architecture.md](architecture.md). Every milestone has a hard visual and technical exit gate. Do not advance until the current gate passes.

---

## 0. Day-0 Gate (Mandatory Before Parallel Lanes Start Implementation)

Before Lanes 2–4 write concrete stage I/O or shaders, freeze two lightweight artifacts on `main`:

1. **`assets/master/schema.json` (v0 contract):** Exact mesh object names, `[0,1]²` material/UV slot names (`HeadSkin`, `BodySkin`, `Oral`, `Eyes`), skeleton bone names/parenting/axes + retarget table, the 52 public ARKit morph names + companion shader metadata (33-station lip contour & lid curve specs), soft-tissue vertex-group names, `Uint32` `roots.bin` binary header, and `asset.json` / `provenance.json` schemas.
2. **Sealed Blind Holdout Designs (`01_design/`):** Pre-generate, approve, and SHA-256 lock full-body + wardrobe design sheets for **Sanaa**, **Lev**, and a **third unseen non-standard body build** (stored locally in private `sources/`, hash-locked in a manifest) *before* Stage 2–6 code begins, so M4 tests genuine blind transfer with zero human design-tuning leakage.

---

## 1. Milestone Ladder

### M0 — Clean Base Master & Anatomical Rig (Foundation Gate)
**Goal:** Build and visually verify the Option 1 unified open anatomical master (`assets/master/base_master.blend` + `schema.json`) on a generic neutral human before fitting any AI character.

- **Deliverables:**
  - `thrum_pipeline/` clean package skeleton + import-boundary unit test forbidding imports from quarantined legacy modules (`anatomy.py`, `conform.py`, `pipeline/{harness,inspection,depth,clay,turnaround,sculpt}`).
  - Unified `Body` quad mesh (**USC ICT-FaceKit Light [MIT]** outer skin fused to **one** canonical **Blender Studio v1.4.1 [CC0]** quad body via clean neck seam) + **8–12 parametric body macro archetypes** (including opposite sex, tall, petite, curvy/heavy, muscular, elder) wrapped onto the **identical vertex/UV topology** with coupled joint-center regressors.
  - **Oral surgery & portable eyes:** Welded ICT-FaceKit `GumsTongue` split into rigid `UpperGums` (`Head`), rigid `LowerGums` (`Jaw`), skinned retromolar/oral-floor sleeve, and retopologized pure-quad `Tongue` with authored `tongueOut`/speech shapes; single-primitive `[0,1]²` portable `EyeLeft`/`EyeRight` + optional refractive cornea overlay + `_WETLINE` strip.
  - Full anatomical skeleton (TMJ `Jaw` hinge+glide, `EyeLeft/EyeRight`, `Tongue0–3`, forearm/upperarm/thigh twist, clavicle/scapula, toe roll) + Mixamo/glTF Humanoid retarget map + soft-tissue stiffness weight maps.
  - Inverse-jaw-space hybrid FACS (52 public ARKit controls orthogonalized against `Jaw`, `jawOpen=0.5` arc corrective, lip-roll/blink/compound correctives) + 12+ body joint correctives.
  - Clean non-destructive Blender export (`Armature` before `Multires`, `4^L` quad-UV stencils restricted strictly to `Body`, 60 Hz glTF, 4-weight reduction, `[0,1]²` UVs with zero UDIMs, LOD 0–2, Khronos validator = 0 errors).
- **Exit Gate (all required):**
  1. Plain grey clay turnaround (front, 3/4, profile, rear, low, high) under moving light shows clean anatomy across male, female, and 2 extreme body macro archetypes with zero neck-seam discontinuity.
  2. Whole-mouth & face clay video/contact sheet across `neutral`, `smile`, `AA`, `OO`, `FF/VV`, `tongueOut`, `mouthClose` over open jaw, `blink`, `browUp/Down`, and **midpoints (`0.5`)** shows natural lip thickness/roll, rigid teeth tracking TMJ arc, zero oral-floor tears, zero sclera poke-through, zero inverted normals, and facial stretch `<= 1.8×`.
  3. Full-body clay walk + chair-rise + arm-raise clip shows clean shoulder/forearm twist, zero candy-wrapping, body stretch `<= 2.5×`, and planted foot drift `<= 0.5 mm`.
  4. Reloaded `lod0.glb`–`lod2.glb` pass **all-vertex dense readback** (`p99 <= 0.4 mm`, `peak <= 2.0 mm`, bone error `< 0.01 mm`) and **hard-seek first-frame visibility checks** (`custom_aabb`) in **Blender, Three.js, and Godot 4.8**, with opaque-safe eyes rendering visibly in zero-custom-shader glTF viewers.
- **Non-Goals:** No AI character likeness fitting, no PBR skin textures, no hair, no clothing yet.

---

### M1 — Neutral Identity Transfer in Clay (3 Dev Subjects)
**Goal:** Prove that an approved original design sheet becomes a faithful, editable neutral clay sculpt across **3 varied development subjects** without per-subject hand-tuning.

- **Deliverables:**
  - Stage 1 (`01_design/`): Scripted + interactive design capture (OpenAI ImageGen / Gemini) producing turnaround + dedicated face/ear/hand/foot close-ups + wardrobe sheet, with SHA-256 receipts, `--plan` preflight, and `--offline` replay.
  - Stage 2 (`02_sculpt/`): 3-step neutral solve — (1) joint camera + skeleton stance + M0 head/body PCA fit; (2) posed Tripo paid 3D guide masked out on hands, feet, ears, facial apertures, and garment-covered zones (smooth M0 anatomical PCA infills covered torso/chest/pelvis skin); (3) close-up crop + Apache-2.0 consensus normal (`Marigold-Normals-v1.1` / `Depth-Anything-V2-Small`) clay detail integration → `neutral_master.blend`.
  - Full-body viewer upgrade in `web/` (full-body + portrait camera/shadow frustums, moving light, clay A/B comparison, `Uint32` `roots.bin` support).
- **Exit Gate:**
  1. **3 varied dev subjects** (different builds, ages, sexes, facial structures — keeping sealed holdouts untouched) built with the **exact same frozen Stage 2 code**.
  2. Plain grey clay holds up under moving light from **unfamiliar angles**: recognizable likeness, accurate body proportions, clean ears/eyelids/lips/hands/feet, continuous skin completely free of baked swimsuit/bra/garment ridges.
  3. Editable `neutral_master.blend` preserves identical topology, `[0,1]²` UVs, and non-destructive `Identity`/`Sculpt` layers.
- **Non-Goals:** No facial expression fitting, no PBR albedo, no wardrobe.

---

### M2 — Full-Body & Facial Motion Transfer in Clay (3 Dev Subjects)
**Goal:** Prove that the M0 anatomical rig transfers cleanly onto all 3 M1 dev subjects so every character moves, speaks, blinks, and walks convincingly in grey clay.

- **Deliverables:**
  - Stage 3 (`03_rig/`): Automated joint repositioning via coupled regressors, rigid upper/lower dental arch + TMJ seating **first**, skin-weight & soft-tissue stiffness map transfer, inverse-jaw-space FACS deformation transfer, **posed-space inner-mucosa sliding contact projection** (clears crowns while preserving outer lip profiles), and optional low-DOF scalar expression calibration (zero unconstrained per-vertex mouth warping).
  - Shared performance clip (chair-rise → walk → eye contact → spoken dialogue → smile → fade to neutral) applied identically to all 3 dev characters.
- **Exit Gate:**
  1. Whole-face and whole-body clay renders of all 3 dev characters performing the **exact same** speech + expression + walk take preserve each subject's likeness with natural `AA`/smile lip profiles, rigid teeth, clean tongue/eye clearance, and planted foot drift `<= 0.5 mm`.
  2. Exported `lod0.glb`–`lod2.glb` pass Khronos validation, all-vertex dense readback (`p99 <= 0.4 mm`, `peak <= 2.0 mm`), and hard-seek visibility checks in Blender, Three.js, and Godot 4.8.
  3. **Pre-wardrobe editability check:** Editing the neutral `Sculpt` layer in `rigged_master.blend` and re-exporting preserves the rig and facial motion cleanly.

---

### M3 — Lifelike Surfaces, Eyes, Groom & Removable Wardrobe (3 Dev Subjects)
**Goal:** Deliver AAA delit PBR materials, wet eyes, transferable hair/facial hair, and separate draped clothing over the continuous editable body.

- **Deliverables:**
  - Stage 4 (`04_materials/`): Delit `[0,1]²` PBR maps (`HeadSkin` 4K, `BodySkin` 4K, `Oral` 2K, `Eyes` 2K) passing synthetic relighting invariance checks (`proof/87` protocol), `_TISSUE` thinness map, updated `web/cornea.js` + `_WETLINE`, and morph-driven dynamic wrinkle/strain/blink/labial atlases using `schema.json` drivers.
  - Stage 5 (`05_accessories/`): Dual-target groom (editable Blender curves → runtime LOD cards + `Uint32` `roots.bin`/`strands.bin` + collision envelope), optional `beard.bin`, and separate draped garments with sim cage, pin weights, collision proxies, skinned fallback, and reversible `Under outfit` body `MASK`.
  - Complete companion package (`asset.json` + soft-tissue stiffness maps + sockets + physical surface tags + `custom_aabb` + `provenance.json`).
- **Exit Gate:**
  1. All 3 dev subjects hold up in close-up and full-body under **midday sun, overcast, raking light, and dim warm light** (no baked studio shadows).
  2. Hair and clothing move cleanly in the test performance with **0 clipping/interpenetration**; toggling the `Under outfit` `MASK` off reveals a clean, continuous body underneath.
  3. **Cross-cast swap check:** Swapping hairstyles and outfits between dev characters works without re-rigging or re-baking the body.
  4. **Post-wardrobe editability check:** Editing the neutral `Body` sculpt layer in `hero_master.blend` cleanly propagates to garment clearances, collision proxies, `Under outfit` mask, and hair root pins on re-export without manual re-rigging.

---

### M4 — The Uninterrupted Take, Clean-Engine Swaps & Blind Holdout Proof
**Goal:** Pass the decisive [vision.md](../vision.md) test on the dev cast, freeze the entire pipeline, and prove blind transfer on the pre-locked holdout subjects.

- **Deliverables:**
  - **One uninterrupted take** (chair-rise → walk toward camera → eye contact → speak into intimate close-up until the smile fades) rendered in **Three.js**, **Godot 4.8**, and **Thrum (Rust engine)** (plus a portable baseline import check in Blender and at least one additional standard engine if available).
  - **Clean-project animator test:** Load only the exported runtime package (`lod*.glb` + `asset.json` + companion files) into a fresh project with Thrum authoring tools closed, and swap the walk cycle, dialogue clip, and outfit cleanly.
  - **Frozen blind holdout run** on the pre-locked **Sanaa**, **Lev**, and **third unseen body-build** `01_design/` packs with zero per-subject code changes or hand-tuning.
  - Verified `provenance.json` licence manifest per character (confirming USC-ICT MIT notice, CC0 body, paid OpenAI/Gemini receipts, and Tripo §3.2 release clearance or pure multi-view fallback).
- **Exit Gate:**
  1. All 3 pre-locked holdouts pass the M1–M3 visual, motion, lighting, and dense reload gates on the frozen pipeline.
  2. Clean-project swap test succeeds in Three.js, Godot 4.8, and Thrum with zero broken rigs, clipping, frustum culling, or missing companion data.

---

## 2. Parallel `/teamwork` Lane Map

All four lanes align on the **Day-0 `schema.json` v0 freeze** before writing concrete cross-lane I/O:

| Lane | Owns | Starts On | Shared Contract / Handoff |
| --- | --- | --- | --- |
| **Lane 1: Base Master, Rig & Transfer** | `assets/master/`, `thrum_pipeline/master/`, `thrum_pipeline/rig/`, `thrum_pipeline/rig_transfer/` (Stage 3), `thrum_pipeline/export/` | **Day-0 `schema.json` v0 + M0 immediately** (critical path), then M2 Stage 3 | Publishes frozen `schema.json` v0 on Day 0, then `base_master.blend` + verified M0 GLBs; owns Stage 3 per-character transfer & dental/mucosa contact projection |
| **Lane 2: Design & Neutral Sculpt** | `thrum_pipeline/design/` (Stage 1), `thrum_pipeline/sculpt/` (Stage 2: posed PCA fit, masked Tripo prior, Apache-2.0 consensus normals) | Day-0 sealed holdout design packs + Stage 1/2 prototypes against `schema.json` v0; locks onto M0 `base_master.blend` once M0 passes | Consumes `base_master.blend` + `schema.json`; outputs `neutral_master.blend` matching identical `Body` topology |
| **Lane 3: Full-Body Viewer, Native Kernels & Verification** | `web/` full-body upgrade (`Uint32` `roots.bin`, updated `cornea.js`/`oral.js`), `thrum_pipeline/native/` (packaged `swept.cpp`, `projector.cpp`, `hair_segments.cpp`), `thrum_pipeline/verify/` (Blender/Three.js/Godot/Thrum dense readback, hard-seek `custom_aabb`, stretch/contact/foot-drift/relighting gates) | Immediately against `schema.json` v0 | Runs automated visual & dense-metric exit gates for every lane and packages shared C++ kernels |
| **Lane 4: Materials, Groom & Wardrobe** | `thrum_pipeline/materials/` (Stage 4), `thrum_pipeline/groom/` & `thrum_pipeline/wardrobe/` (Stage 5) | Interface & shader porting against `schema.json` v0 `[0,1]²` UV/scalp/socket spec; full integration on M1/M2 outputs | Consumes `schema.json` UV/scalp/socket spec; outputs `[0,1]²` companion maps, `Uint32` `strands.bin`/`roots.bin`, garments, and `hero_master.blend` |

### Rules for Every Worker
- **Respect the Day-0 `schema.json` contract** — do not invent ad-hoc bone names, UV layouts, or private shader morph names outside `schema.json`.
- **Never import quarantined legacy modules** (`anatomy.py`, `conform.py`, `pipeline/{harness,inspection,depth,clay,turnaround,sculpt}`).
- **Never touch the sealed holdouts** (**Sanaa**, **Lev**, and the 3rd unseen body build) until M4 freeze.
- **Cache paid API calls immediately** with SHA-256 receipts; every build step must replay with `THRUM_OFFLINE=1`.
- **Attach real visual renders** (clay + moving light + unfamiliar angles + motion midpoints + dense reload report) to every milestone handoff.
