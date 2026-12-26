# Thrum Sculpting Architecture — Generic Backbone & People Fork (`GNM Body v4`)

This document locks in the verified sculpting architecture distilled from our entire history (`archive/dec18-head-poc`, `proof/80-surface`, `proof/98-sculpt`, and `proof/100-cast`) and defines how `thrum_pipeline/` delivers AAA editable clay and portable runtime packages under clean commercial licences.

---

## 1. Evidence Summary: What Actually Won

| Historical Era | What Worked | What Failed / Limited It | What We Carry Forward |
| :--- | :--- | :--- | :--- |
| **Dec 18 Head POC** (`archive/dec18-head-poc`, `pipeline/multifit.py`) | Direct sparse Gauss-Newton (`spsolve`) with 1-DOF surface-normal displacement, linear edge-normal tangency `(v_a - v_h) · n_obs = 0`, sub-pixel `0.26 mm` contour SDF, exact eyelid/lip aperture fitting, oral clearance, 52 ARKit controls, dynamic wrinkles, scalp-pinned hair grooms. | Head-only HM08 cage; relied on Tripo `target.glb` as rough 3D shape prior. | Exact `spsolve` 1-DOF normal-offset + edge-tangency math, sub-pixel contour SDF, eyelid/lip aperture fitting, oral/skin/wrinkle/groom craft. |
| **Dec 20 Hollow Surface** (`proof/80-surface`, `pipeline/depth/relief.py`) | 49-line DCT screened Poisson integration of front normal+depth maps + ray-locked multi-angle stamps preserved crisp eyelid/nostril/ear relief (even ear piercing holes) with zero Tripo. | Unstructured patch soup with tiny cross-view seam steps; not directly animatable. | Confirms normal + depth maps carry full micro-relief without needing Tripo or TRELLIS. |
| **Dec 23–24 Full-Body & Macro Multires** (`proof/98-sculpt`, `proof/100-cast`) | Connected quad rig + progressive Catmull-Clark multi-level sparse normal-offset solve (`relief.py` + `layers.py` + `multires.py`) reached **`5.50°` median normal error** and **`.9606` silhouette IoU** on full bodies in **~14 seconds** (with zero TRELLIS/Tripo weight!); Level-4 Multires on `Nessa` (`0.17–0.42 mm` spacing, `Armature` before `Multires`, `ears100.py`, `micro100.py`) delivered editable ZBrush-grade facial clay. | Buried inside 230+ private study scripts wired to MPFB2's 13k mesh and licence-encumbered inputs (`MiniMax H3`, `Krea 2`, `Sapiens 2`); body self-contacts in motion and runtime normal-map baking remained open. | **Core production sculpt recipe**: progressive Catmull-Clark multi-level 1-DOF `spsolve` + exact quad-corner Blender `Multires` transfer + elastic ear alignment + blink-safe lid/lip fitting + registered crease/pore Multires layer. |

---

## 2. Two-Layer Repo Split (`vision.md` §3)

### Layer A — Generic Surface Backbone (Asset-Agnostic: Houses, Cars, Props, Creatures, People)
Lives in `thrum_pipeline/sculpt/` and `thrum_pipeline/verify/sculpt_fidelity/` with **zero human assumptions**:
1. **Calibrated Multi-View Observations (`normal_depth.py`)**: Supports orthographic/telephoto and perspective pinhole cameras; decodes camera-space normal maps (auto-verifying 3-axis sign), rainbow or grayscale depth maps (with outlier-robust IRLS affine calibration), and sub-pixel foreground SDFs.
2. **Progressive Multi-Level Sparse Normal-Offset Solver (`sparse_multires.py`)**:
   - Operates on **any pure-quad or triangle starting mesh `(V, F)`** with 1-DOF scalar displacement `s` along smoothly varying vertex normals `N_ref` (preventing lateral pinching and triangle inversion).
   - At each Catmull-Clark subdivision level (`Level 0 → Level 1 → Level 2+`), solves ONE global sparse linear least-squares system (`scipy.sparse.linalg.spsolve`) combining:
     - **Linear edge-normal tangency**: `((v_a + s_a n_a) - (v_b + s_b n_b)) · n_obs = 0` on all visible, well-facing interior edges (integrates multi-view normal maps directly into crisp 3D relief!).
     - **Sub-pixel silhouette contour SDF**: `(grad_sdf · n_i) s_i = -sdf_err` on external occluding silhouettes.
     - **IRLS-calibrated relative depth**: `(n_i · view_z) s_i = dz` on well-facing interior vertices.
     - **Curvature / Laplacian fairness & drift regularization**: keeps unseen or grazing regions smooth and prevents noise amplification.
     - **Local oriented-area backtracking**: guarantees `0` inverted triangles and clean stretch across every level.
3. **Exact Blender `Multires` Transfer (`multires_transfer.py`)**:
   - Transfers differential Catmull-Clark displacement layers (`Level 1..4`) directly onto a Blender `Armature → Multires` modifier stack via unique per-quad corner UV lookup (`proof/98-sculpt/multires.py`), keeping masters 100% artist-editable while preserving clean rigging and baking seamlessly to runtime LOD normal/displacement maps.
4. **6-Axis Sculpt Fidelity Test Suite (`thrum_pipeline/verify/sculpt_fidelity/`)**:
   - Asset-agnostic offline scorecard + 6-panel visual contact sheets (`Reference | Clay | Locked Outlines | Normal Error Heatmap | Depth Residual Heatmap | Checker Wipe`) explicitly separating `solve` vs. `holdout` angles, plus baseline regression diffing.

### Layer B — People Specialist Fork (Active Production Focus)
Built cleanly *on top of* the Generic Backbone:
1. **Primary Rig — Google `GNM Body v4` (Apache 2.0)**: `37,105` verts / `37,000` pure quads, `89` 1-segment deform joints (`88` GNM + rigid TMJ `jaw`), watertight seamless head + 5-finger hands + full body + separate eyeballs/teeth/tongue, `352` identity PCA dims, `165` FACS expressions, `638` exact `GLR vit_large` vertex correspondences.
   - *Planned one-time topology upgrade (Astra):* Graft clean 5-toe feet onto `GNM Body v4`'s ankle seam for barefoot hero characters.
2. **Stage 1 — Parametric Body/Head + Camera Calibration (`ray_lock_solver.py` Stage A)**: Fits `GNM` identity (`body_`, `skel_`, `face_`, `eyes_`), straight-limb neutral A-pose, and coherent multi-view cameras.
3. **Stage 2 — People Locks + Multi-Level `spsolve` (`people_locks.py` + `sparse_multires.py`)**:
   - `GLR vit_large` 638-landmark anchor equations (soft Huber weighting, excluding grazing/occluded landmarks).
   - **Elastic profile ear alignment** (inspired by `ears100.py`): detects any ear offset in profile normal/contour space before fine sculpting so ear cartilage aligns cleanly instead of smearing onto the temple.
   - **Globe, eyelid-aperture & physical wet-edge meniscus (`eye_locks.py`, recovered from Dec 18 `lids.py`, `lacrimal.py`, `eyelid_fit.py`, `web/cornea.js`, and `proof/100-cast/EYES.md`):**
     - **Bare-clay geometry stage:** (a) Fit the neutral open eyelid aperture directly to the reference eye curves via `GNM`'s `eyeBlink`/`eyeWide`/`eyeSquint` controls (`eyelid_fit.py`), decaying cleanly to `0` at full blink closure so blinks stay collision-free; (b) generate the 3-strip **`LidMargin` physical wet-edge / tear-meniscus mesh** (`outer → ridge → wet → inner`, `lids.py:inner_rim`) spanning the eyelid socket rim onto the fitted 3D eyeball hemisphere with a medial tear lake, eliminating grazing-angle gaps between lid and globe and deforming synchronously with eyelid shape keys; (c) measure physical iris & pupil radii directly from the front photo (`proof/100-cast/EYES.md`, `0.34–0.64 s`).
     - **Appearance & runtime shader stage (Phase 3):** Sample per-eye caruncle and translucent lower tear-line colour (`lacrimal.py:shade_chart`, rejecting lashes/iris/highlights) onto `LidMargin`, pair with recessed refracted iris parallax + registered `tearReflection` wet-edge highlight + gaze/blink-driven `lidProfile` shadows (`web/cornea.js`), and implant staggered double-rank measured eyelashes (`eye_detail.py` + `lids.py`).
   - **Registered crease & micro-pore Multires layer** (inspired by `micro100.py`): separates broad/mid geometry (`Level 0–2`) from fine facial creases and pore micro-relief (`Level 3–4` + baked runtime tangent-space normal maps).
4. **Downstream Stages (Gated Strictly Behind Bare-Clay Pass)**:
   - **Phase 2**: Oral clearance (teeth/gums/tongue arch fit, lip roll, eyelid-on-cornea clearance) + 89-joint body articulation + pose-space correctives + soft-tissue weight maps.
   - **Phase 3**: Multi-camera visible-pixel delit PBR skin (`4096²` `HeadSkin` + `2048²` `BodySkin`), wet cornea, 4-channel dynamic wrinkles, scalp-pinned strand/card groom.
   - **Phase 4**: Layered wardrobe authored *over* the bare body + rest drape + physics companion metadata (`layer_index`, `coupling_mode`, pin weights, sim cage) for **Thrum**.
   - **Phase 5**: Blind holdout evaluation on sealed **Sanaa** and **Lev** + clean reload in **Thrum** (primary), **Blender**, **Three.js**, and **Godot 4.8**.

---

## 3. Exit Gates (Must Clear Before Advancing Phases)

Evaluated offline via `thrum_pipeline/verify/sculpt_fidelity/`:
- **Bare-Clay Head Gate (`mara`, `ivar`, `arun` on cached maps, zero paid spend):**
  - `solve` contour median `<= 1.0 mm` (target `<= 0.5 mm`), `holdout` oblique contour `<= 1.5 mm`
  - Calibrated camera-space normal error **`<= 9.5°`** (driving toward `proof/98-sculpt`'s `5.5–8.5°` tier — cool teal across forehead, nose, cheeks, lips, and ears!)
  - Calibrated depth error `<= 3.5 mm`, front `GLR729 <= 1.5 mm` (`shape <= 1.2 mm`)
  - Mesh health: `0` inverted triangles, `min_normal_dot >= 0.45`, clean Blender Level-2/3 Multires readback
- **Bare-Clay Full-Body Gate (`control_female`, `control_male` CC0 controls):**
  - `solve` and unseen `holdout` (`high35`, `low20`) contour median `<= 2.0 mm`, calibrated normal error **`<= 6.5°`**, 3D surface error `< 2.5 mm` whole body / `< 1.2 mm` face / `< 2.5 mm` hands & feet, `0` inverted triangles.
