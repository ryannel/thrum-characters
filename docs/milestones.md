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

## M1 — Hero Ceiling (Completed — Mara GNM Body v4 Hero)
Completed and archived in `spikes/m1-hero/` (`mara_m1.glb` SHA-256 `384dd48f...`, `39.80 MiB`, `89` 1-segment deform joints, `90` Body morphs, `0/0` Khronos errors/warnings, Blender↔Three.js `p99 = 0.0000075 mm` / `peak = 0.000022 mm`, `13/13` Godot 4.8 `custom_aabb`, `1.006%` seated volume loss, `0/0` crossings/inversions across all 584 frames of `Arrival` + `Signal`, `0.000 mm` lower-teeth rigidity).
- **Verified Exit Evidence:**
  1. Uninterrupted `Arrival` take (`Seated → Rise → Stride → Blink → Eye contact → FF/OO/MM/AA+tongue → Smile → Release`) rendered from reloaded GLB under all 4 lights (`midday_sun`, `overcast`, `raking`, `dim_warm`) in `workspace/m1-hero/hero_lighting.png`, fusing Stage 2 `GNM Prediction`, Stage 5 delit photographic skin/eyes, Stage 4 OpenXR speech/blink/gaze, and smoothed draped knit+trousers (`layer_index`/`coupling_mode` passing `audit_runtime_package` with `reasons == []`).
  2. Neutral sculpt edit propagation (`+5 mm` deltoid + `+3 mm` cheek/temple/hip) automatically updated 251 hair pins (`0.000154 mm` max error) and both garment cages (`0.000008 mm` clearance drift) with `0` crossings across bind + 20 reloaded poses.
  3. Multi-LOD clean-project package (`workspace/m3-release/mara/{lod0,lod1,lod2}.glb` = `39.80 / 22.60 / 6.68 MiB`) passed isolated clean-project reload in Blender, Three.js, Khronos Validator, and Godot 4.8 (`reasons == []`).

## M2 — Transfer (Completed — Frozen Cast Transfer Across 3 Contrasting Dev Characters)
Completed and archived in `spikes/m2-transfer/` (frozen builder SHA-256 `ac2e2a54...`) across **`mara` (1.640 m female)**, **`ivar` (1.790 m older fair male)**, and **`arun` (1.740 m South Asian male)** plus a **Mara-to-Ivar cross-character wardrobe swap**, with zero per-character corrective sculpting and zero holdout access (`sanaa`, `lev` untouched):
- **Verified Exit Evidence:**
  1. All 4 builds (`mara_m2.glb`, `ivar_m2.glb`, `arun_m2.glb`, `ivar_swapped.glb`) passed 4/4 automated gates (`audit_blend_file`, `audit_runtime_package` with `reasons == []`, `audit_godot_bounds` `13/13`, `deformation.json` across all 584 frames with `0/0` crossings/inversions, `0.000 mm` lower-teeth rigidity, `< 1.0%` seated volume loss, Blender↔Three.js reload peak `0.000015 mm`).
  2. Binary swap proof confirmed `364` non-clothing animation channels, joints, inverse binds, and body morphs remained bit-identical when refitting Mara's sleeveless knit + cropped trousers onto Ivar's `413.5 mm` male shoulder frame (`0/0` cloth crossings across all 584 frames).
  3. Full visual inspection of `workspace/m2-full/m2_full_cast_sheet.png` and `workspace/m2-full/wardrobe_swap/swap_comparison.png` confirmed distinct identities, male/female proportions, blinks, speech/tongue articulation, and zero clipping.

## M3 — Production Portability (Completed — Multi-LOD Clean-Project Packages & Edit Propagation)
Completed in `thrum_pipeline/export/lod_packager.py`, `thrum_pipeline/verify/package_audit.py`, and `spikes/m1-hero/edit.py`:
- **Verified Exit Evidence:**
  1. **Clean-project multi-LOD verification:** All 12 exported LOD GLBs (`lod0`/`lod1`/`lod2` across `mara`, `ivar`, `arun`, and `ivar_swapped`, plus `workspace/m3-release/mara/` = `39.80 / 22.60 / 6.68 MiB`) passed isolated clean-project reload in Blender, Three.js, Khronos Validator (`0/0`), and Godot 4.8 (`13/13` `custom_aabb`), alongside validated `asset.json`, `provenance.json`, `garment_physics.json`, `soft_tissue.json`, and 32-bit `hair_roots.npz`.
  2. **Post-wardrobe neutral edit propagation:** Proven in `spikes/m1-hero/edit.py` (`+5 mm` deltoid + `+3 mm` cheek/temple/hip clay edit propagated cleanly to 251 hair anchors and both garments with `0` crossings across bind + 20 reloaded poses).
  3. **Thrum engine integration tracking:** 7 engine feature requests (`#6`–`#12`, `TER-001`–`TER-007`) remain tracked on `ryannel/Thrum` and in [docs/thrum-engine-requests.md](thrum-engine-requests.md) for direct Rust runtime cooking once merged.

## M4 — Blind Holdout Proof & Redistribution Readiness (Ready to Unseal on Approval)
**Goal:** Freeze the entire pipeline and prove blind generalisation and clean commercial redistribution.
- Blind run on sealed **Sanaa**, **Lev**, **2 completely unseen identities**, AND a **reserved unseen dialogue + walk + wardrobe combination**.
- Uninterrupted hero take rendered in **Thrum (primary Rust engine)** and verified for portability in **Three.js** and **Godot 4.8**, with verified `provenance.json`, recipient commercial grants, and offline replay archives.

---

## Team Division (Lean Parallel Execution)

- **Modeling & Anatomy Track (Astra — M0-B):** Owns the M0-B facial trial (`MHR` vs. `ICT-FaceKit` vs. baseline) and body trial (`MHR` vs. `SOMA-X` vs. `Blender Studio` vs. `HM08`) under `spikes/m0-anatomy/` + `workspace/m0-anatomy/`, producing clay contact sheets, 5-transition motion clips, and a clear foundation recommendation.
- **Pipeline, Logic, Appearance & Verification Track (Coordinator / Pipeline — M0-A → M0-C):** Owns `thrum_pipeline/`, `assets/contract/interchange.json`, extracted `mpfb_space` & `reduction`, known-geometry controls, Nano Banana macro skin-swatch / eye prototype, jaw-aware `web/` viewer upgrades, **Thrum-first verification + engine feature-request ledger (`docs/thrum-engine-requests.md`)**, and Blender/Three.js/Godot dense reload & `proof/116` regression gates.
