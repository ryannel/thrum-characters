# Thrum Characters — Milestone Plan & Execution Sequence

This document defines the lean, evidence-driven milestones (`M0-A` through `M4`) for [docs/architecture.md](architecture.md). Every milestone retires one dominant risk; optional tools stay outside the core stack until they win a bounded M0-D admission test.

---

## M0 — Choose Foundations Without Building the Entire Production System

### M0-A — Trustworthy Measurements & Clean Core (Local Mac, \$0)
- Fix all Day-0 `thrum_pipeline/` validation defects (`NaN`/`Inf` rejection, min-stretch & area-collapse limits, explicit region IDs, strict relative-path & 64-char hex SHA-256 checks, holdout enforcement in capture, remove unsafe MiniMax H3 auto-fallback).
- Add the genuine archived `proof/116` `band1` replay test alongside the synthetic fixture.
- Extract proven core utilities (`thrum_pipeline/body/mpfb_space.py`, `thrum_pipeline/export/reduction.py`) cleanly with zero legacy imports.
- Freeze minimal coordinate, space, landmark, and correspondence conventions in `assets/contract/interchange.json`, assemble 2–3 known-geometry 3D control characters, and seal holdout design packs.

### M0-B — Independent Foundation Trials (2 Contrasting Dev Identities)
Run lean, fair comparisons on real development identities (never Sanaa or Lev) before fusing anything:
1. **Face & Oral Trial:** Compare **Meta `MHR` (LOD 0/1, Apache 2.0)** vs. **USC `ICT-FaceKit` Light (MIT, with oral surgery + 24 mm single-shell portable eyes)** vs. our best existing baseline on **2 contrasting dev heads** across **5 demanding transitions**:
   - Relaxed asymmetric smile → open vowel (`AA`)
   - Rounded lips (`OO`) → complete bilabial seal
   - Lower lip contacting upper incisors (`FF`/`VV`)
   - Downward gaze → full blink → reopening
   - Spoken phrase with visible tongue → relaxed neutral
   *(Note: establish one authoritative internal jaw trajectory and inspect lip thickness, profile, teeth rigidity, oral darkness, and tongue silhouette simultaneously; keep pure-quad tongue optional if a clean skinned tongue articulates better.)*
2. **Body Trial:** Compare **Meta `MHR` (Apache 2.0)** vs. **NVIDIA `SOMA-X` (Apache 2.0)** vs. **Blender Studio v1.4.1 (CC0)** vs. **HM08/MPFB (`mpfb_space.py`)** on **2 contrasting body builds** using an **equal, clean 1-segment deform skeleton** (no 20-muscle physics bloat confounding the topology choice!) performing chair-rise, overhead reach, forearm twist, walking, and sitting compression (using **Quaternius CC0** / internal **CMU MoCap** test clips).
3. **Early Appearance Check (Before M0 Closes):** Run **1 face-to-neck moving-light material comparison + 24 mm portable eye/hairline check** testing the **Nano Banana macro skin-swatch & iris hybrid** (micro-normal/cavity/roughness tiles + delit macro pigment) so we measure the real close-up visual ceiling early.

### M0-C — First Integrated Vertical Slice (Completed — Mara Baseline)
Completed and archived in `spikes/m0c-vertical-slice/` (`mara_m0c.glb` SHA-256 `4fd6c69d...`, `ICT-FaceKit Light + SOMA-X + 24mm eyes`, 78-joint 1-segment deform rig, 7-band welded neck loops, 72 independent pose-space shapes, skinned training suit, 1,571 curl hair cards with 32-bit `hair_roots.npz`, 421-frame `Arrival` + 163-frame replacement `Signal` clips). Passed `audit_blend_file`, `audit_glb` (`p99 = 0.00039 mm` Blender↔Three.js), `audit_godot_glb` (Godot 4.8-stable, `11/11` `custom_aabb`), and `deformation.json` (`0.928%` seated volume loss, 0 crossings). Logged 7 Thrum engine feature requests (`#6`–`#12`) in [docs/thrum-engine-requests.md](thrum-engine-requests.md).

### M0-D — GNM Body v4 Admission & Bounded Experiments (Active)
**Primary M0-D Admission (Approved):** Evaluate **Google `GNM Body v4` + `GNM Prediction`** (`assets/contract/gnm_schema.json`, Apache 2.0) directly against the archived Mara M0-C baseline:
1. **Modeling Track (Astra on Codex — `spikes/m0d-gnm-master/`):** Build `mara_gnm_master.blend` + `mara_gnm.glb` on `GNM Body v4` + 1 rigid `jaw` bone (89 deform joints), eliminating the welded neck seam, fixing raw armpit/hip reach via general pose-space correctives, cutting `Body` morph budget (`<= 96` targets, power-of-two `<= 2048²` textures), upgrading hero hair/eyebrows/eyelashes (eliminating scalp-cap gaps), and replacing the painted-on bodysuit with a real **draped multi-piece cloth garment** carrying solver-agnostic companion physics metadata (`layer_index`, `coupling_mode`, pin weights, sim cage).
2. **Pipeline Track (Coordinator — `thrum_pipeline/gnm/` + `thrum_pipeline/appearance/`):** Build the Stage 2 `GNM Prediction` (`GLR` + `GMR` + `FirstOrderFitter`) head-to-body adapter benchmarked on our CC0 `control_female`/`control_male` known-geometry set, Stage 4 `OpenXRConversion` facial/tongue driver, and upgraded Stage 5 multi-view delit albedo + physical-mm micro-pore/eye appearance pipeline targeting GNM's native `[0,1]²` UVs.

Optional secondary tools remain outside the core until they beat our working baseline:

| Experiment | Where It Runs | Admission Criterion |
| --- | --- | --- |
| **Meta `VGGT-1B-Commercial`** | RunPod CUDA | Improves unseen-view neutral reconstruction on known-geometry controls over fitted cameras |
| **`Anny` (`topology="makehuman"`)** | Local Mac | Improves fit accuracy or speed without breaking correspondence |
| **Regional Shoulder Anatomy (`Genesis` / `Newton` / `BodyParts3D` CC-BY-4.0)** | Mac Metal (`Genesis`) / RunPod CUDA (`Newton`) | Beats a specialist-authored shoulder corrective in motion & transfer across both body builds |
| **`Newton` (`VBD + OGC`) / `Genesis` Cloth + `GarmentCode` (MIT patterns only)** | RunPod CUDA / Mac Metal | Produces demonstrably cleaner multi-layer drape & surviving skinned fallback with `layer_index`/`coupling_mode` metadata |
| **NVIDIA `Audio2Face-3D`** | RunPod CUDA (cached JSON) | Improves speech believability over authored curves without double-applying jaw motion |
| **`xatlas` / `libigl` / rights-cleared `Faceform Wrap`** | Local Mac | Measurably improves UV packing or registration with clean provenance |

---

## M1 — Hero Ceiling (Reopened — Sculpt Fidelity Gate & POC Floor)
> **Status:** Rig, animation, multi-LOD, reload, and crossing plumbing verified in `spikes/m1-hero/` (`mara_m1.glb` SHA-256 `384dd48f...`, `89` 1-segment deform joints, `0/0` Khronos errors/warnings, Blender↔Three.js `p99 = 0.0000075 mm`, `13/13` Godot 4.8 `custom_aabb`, `0/0` crossings across 584 frames). **Reopened under Visual Realism Veto:** bare-clay sculpt likeness must clear the **Sculpt Fidelity Test Suite** (`thrum_pipeline/verify/sculpt_fidelity/`) against the Dec 18 POC floor (`archive/dec18-head-poc`, `web/public/characters/mara/lod0.glb`) **before** moving back to skin, hair, and wardrobe.
- **Step 1 — Sculpt Fidelity Test Suite & Bare-Clay Sculpt Bar (Active):**
  1. Freeze `thrum_pipeline/verify/sculpt_fidelity/` measuring all 6 orthogonal axes on any GLB (head or full body, fitted views + held-out angles): sub-pixel contour (`mm` + IoU), camera-space surface normals (`°` + per-pixel normal-error heatmap), IRLS-calibrated relative depth (`mm` + `r`), anatomical feature & eyelid/lip/ear lock (`mm`), mesh topology health (`0` inverted tris, `min_normal_dot`, `max_stretch`), and known-geometry 3D ground-truth (`whole_body`, `head`, `face`, `ears`, `hands`, `feet`).
  2. Port our proven generic **progressive multi-level 1-DOF sparse normal-offset (`spsolve`/`cg`)** backbone + exact `Armature → Multires` quad-UV transfer (`thrum_pipeline/sculpt/sparse_multires.py`, `multires_transfer.py`; see [docs/sculpt-architecture.md](sculpt-architecture.md)) and layer People-fork `GLR`/ear/eyelid/lip/crease locks (`people_locks.py`) onto **`GNM Body v4`**.
  3. **Exit bar (bare clay, zero textures/grooms):** Match or beat Dec 18 Mara's silky clay (`front contour <= 0.5 mm`, `profile <= 0.6 mm`, `holdout oblique <= 1.2 mm`, `front GLR729 <= 1.0 mm`, `calibrated normals <= 13°`, `0` inverted tris) across `mara`, `ivar`, `arun` AND hit `< 2.0 mm` 3D whole-body / `< 1.2 mm` face on CC0 full-body controls, plus Astra's one-time **5-toe foot graft** onto `GNM Body v4`.
- **Step 2 — Appearance, Groom & Draped Cloth (After Bare-Clay Gate Clears):**
  1. Upgrade to dedicated per-texel `HeadSkin` (`4096²` / `>= 4.5 px/mm`) + `BodySkin` (`2048²`) multi-camera delit baking + physical-mm micro-pore/roughness/SSS maps + wet corneas + 4-channel dynamic wrinkles.
  2. Real strand/layered-card grooms, 3D facial hair, and patterned/simulated draped cloth over the complete bare body.
- **Verified Plumbing Retained:**
  1. Neutral sculpt edit propagation (`+5 mm` deltoid + `+3 mm` cheek/temple/hip) automatically updated 251 hair pins (`0.000154 mm` max error) and garment cages (`0.000008 mm` clearance drift) with `0` crossings.
  2. Clean-project reload in Blender, Three.js, Khronos Validator, and Godot 4.8.

## M2 — Transfer (Reopened — Blocked on M1 Visual Realism Recovery)
> **Status:** Transfer plumbing and cross-character wardrobe swap verified in `spikes/m2-transfer/` across `mara`, `ivar`, `arun`, and `ivar_swapped` (4/4 automated rig/reload/crossing gates green, `0/0` crossings across 584 frames, `sanaa`/`lev` untouched). **Reopened:** must re-run the upgraded M1 visual pipeline (ray-locked fitting + per-texel 4K `HeadSkin` + real hair/beard + draped cloth) frozen across `mara`, `ivar`, and `arun` and clear `thrum_pipeline/verify/likeness/` + visual veto on all 3 dev characters.

## M3 — Production Portability (Plumbing Verified — Final Package Pending M1/M2 Visual Recovery)
Verified in `thrum_pipeline/export/lod_packager.py`, `thrum_pipeline/verify/package_audit.py`, and `thrum_pipeline/verify/likeness/`:
- **Verified Exit Evidence:**
  1. **Clean-project multi-LOD verification:** `lod0`/`lod1`/`lod2` clean-project reload in Blender, Three.js, Khronos Validator (`0/0`), and Godot 4.8 (`13/13` `custom_aabb`), alongside `asset.json`, `provenance.json`, `garment_physics.json`, `soft_tissue.json`, and 32-bit `hair_roots.npz`.
  2. **Automated Likeness & Realism Gate:** `thrum_pipeline/verify/likeness/` enforces whole-body + head + ear contour/landmark/relief/sharpness/texel-density checks with pluggable camera pose solving and calibrated wiggle room against the POC anchor floor.
  3. **Thrum engine integration tracking:** 7 engine feature requests (`#6`–`#12`, `TER-001`–`TER-007`) remain tracked on `ryannel/Thrum` and in [docs/thrum-engine-requests.md](thrum-engine-requests.md) for direct Rust runtime cooking once merged.

## M4 — Blind Holdout Proof & Redistribution Readiness (Blocked Until M1/M2 Clear Visual Realism + POC Floor)
**Goal:** Freeze the entire pipeline and prove blind generalisation and clean commercial redistribution.
- Blind run on sealed **Sanaa**, **Lev**, **2 completely unseen identities**, AND a **reserved unseen dialogue + walk + wardrobe combination**.
- Uninterrupted hero take rendered in **Thrum (primary Rust engine)** and verified for portability in **Three.js** and **Godot 4.8**, with verified `provenance.json`, recipient commercial grants, and offline replay archives.

---

## Team Division (Lean Parallel Execution)

- **Modeling & Anatomy Track (Astra — M0-B):** Owns the M0-B facial trial (`MHR` vs. `ICT-FaceKit` vs. baseline) and body trial (`MHR` vs. `SOMA-X` vs. `Blender Studio` vs. `HM08`) under `spikes/m0-anatomy/` + `workspace/m0-anatomy/`, producing clay contact sheets, 5-transition motion clips, and a clear foundation recommendation.
- **Pipeline, Logic, Appearance & Verification Track (Coordinator / Pipeline — M0-A → M0-C):** Owns `thrum_pipeline/`, `assets/contract/interchange.json`, extracted `mpfb_space` & `reduction`, known-geometry controls, Nano Banana macro skin-swatch / eye prototype, jaw-aware `web/` viewer upgrades, **Thrum-first verification + engine feature-request ledger (`docs/thrum-engine-requests.md`)**, and Blender/Three.js/Godot dense reload & `proof/116` regression gates.
