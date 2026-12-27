# Mara 10-View MakeHuman Sculpt — Active Handoff (Stage 0 Front-Lock)

Last updated: 2026-12-27 (`GNM v12` live on `MAIN`)

## Current state

- **Leading Stage 0 (`Front`) build:** `GNM v12`, built by [build_mara_gnm_multires_stage0.py](../scripts/build_mara_gnm_multires_stage0.py) on pure-quad Catmull-Clark `GNM Body v4` (`L0 -> L1 -> L2`, `507,970` verts, `0` inverted tris, zero marching-cubes voxels) with flush rigid `EyeLeft`/`EyeRight`.
- **Published viewer asset (`MAIN`):** `web/public/sculpt-inspector/mara_makehuman_10view/steps/step_0_front.glb` + synced `manifest.json` (`default_stage_idx: 0`).
  - Always publish the latest active build straight to `MAIN` (`--publish`) so the operator can inspect progress live in `/sculpt.html` (`?character=mara&subject=mara_makehuman_10view&stage=0&view=front&mode=clay` or `mode=normal`).
- **Cached 10-view inputs (offline, gitignored under `workspace/mara-makehuman-10view/`):**
  - `views/` (`front`, `front_west`, `front_east`, `above`, `below`, `west`, `east`, `back_west`, `back_east`, `back`), `maps/` (`*_mask.png`, `*_normal.png`, `*_depth.png`), `solved_cameras.json`, and `mannequin_pose_fitted.glb` (`31,750` verts, exact `GNM Body v4` `SKIN` quad order).
- **Holdouts:** Keep **Sanaa** and **Lev** untouched as holdouts.

### `GNM v12` Front metrics (`audit_cli.py`)

| Region / Check | Result | Notes |
| --- | --- | --- |
| Overall Front interior median | `4.08°` (`p90 = 8.58°`) | Passes `< 5.0°`; `IoU = 0.970`, `layer_edge_bad = 1.69%`, `webbed_pockets = 0` |
| Full Face (`0.92 mm/px`) | `med = 3.78°`, `p95 = 14.96°`, `IoU = 0.969` | Smooth cheeks/jaw/forehead, flush eyeballs, zero corduroy |
| Lips / Chin / Throat (`0.62 mm/px`) | `med = 3.60°`, `p95 = 13.97°`, `IoU = 0.986` | Clean chin/throat, zero zippering |
| Left / Right Ears (`0.37 mm/px`) | `med = 6.02° / 3.80°`, `IoU = 0.983 / 0.971` | Clean rounded anatomical helix (marching-cubes shredding gone) |
| Left / Right Hands (`0.78 mm/px`) | `med = 4.40° / 4.95°`, `p95 = 13.54° / 13.87°`, `IoU = 0.926 / 0.929` | Open, slender 5-finger hands, zero twist/ballooning/wrist cuff |
| Forearm & Rim (`0.60 mm/px`) | `med = 4.69°`, `p95 = 10.92°`, `IoU = 0.911` | Smooth taper; only bottom-left corner picks up inner-elbow crook |
| Left / Right Armpits (`0.55 mm/px`) | `med = 2.92° / 3.97°`, `p95 = 10.77° / 15.96°` | Clean fold (`20.8 mm` real chest-over-arm depth step) |
| Crotch Arch (`0.55 mm/px`) | **PASS** (`med = 4.55°`, `p95 = 7.67°`, `stripe = 0.26°`) | `IoU = 0.991` |
| Feet & Toes (`1.09 mm/px`) | `med = 8.01°`, `p95 = 24.29°`, `IoU = 0.943` | Clean toes/instep, zero stairsteps or sole fold |

## Open items before locking Stage 0 (`Front`)

`audit_cli.py` currently exits `2` (`12` checks) due to two real minor geometry items and two audit-calibration items:

1. **Inner elbow crook crease (real geometry, minor):** `Hotspots #2 & #3` (`area ~ 400 mm²`) still show a narrow crease inside the 80°-bent elbow crook left over from `mannequin_pose_fitted.glb`'s LBS bend. Do **not** shrink the outer elbow tube with unweighted Laplacian or put a discontinuous `ray_blend` jump at the elbow joint (both regressed in `v11`); fix strictly on the concave inner-crook vertices or re-pose the elbow bend cleanly in GNM before stamping.
2. **Feet instep pitch (low priority):** Visually clean (`IoU = 0.943`, `sm>15 = 0.63%`); operator noted feet are secondary while locking the core 10-view pipeline.
3. **3D self-occlusion depth steps in `audit_cli.py` / `body_diagnostics.py`:** Real 3D occlusion jumps (`> 5 mm/px` in `z_buf` — e.g., `20.8 mm` chest-over-armpit, `12 mm` under-breast overhang, eyelids over eyeballs, nostrils, ear concha) create razor-sharp 1-px normal steps against Lotus-Normal's 3–5 px blur and trip `hf_stripe` / `surface_gouge`. Masking `|grad(z_ren)| > 5 mm/px` in the striping/gouge check (while verifying the old marching-cubes `v9` build still fails every single defect!) will calibrate the gate cleanly for true 3D pure-quad meshes.
4. **Abdomen quad spacing (`4.43 mm` vs. `3.8 mm` limit):** Pure-quad GNM `L2` has `0.96 mm` head and `1.27 mm` hand spacing (both pass `< 1.35 mm`) and `4.43 mm` smooth quads on the broad abdomen/pelvis. Confirm abdominal/navel detail visually before adjusting `max_body_edge_mm` for pure-quad GNM.

## Next milestone once Stage 0 is green & locked

1. Lock Stage 0 (`Front`) with `0.000 mm` drift (`--locked-mesh step_0_front.glb --locked-views front` in `audit_cli.py`).
2. Add the remaining 9 MakeHuman views **one stage at a time** spiraling backward (`front_west`, `front_east`, `above`, `below`, `west`, `east`, `back_west`, `back_east`, `back`) using `thrum_pipeline/sculpt/sparse_multires.py` (`run_sequential_perspective_lock_sculpt` / cumulative perspective locks), auditing locked-view drift and unseen views at each stage.
3. Keep high-res local crops (head/ears + hands, per `proof/98-sculpt/`) ready if full-body resolution caps ear/lid/finger fidelity.

## Commands to resume

```sh
# 1. Start Sculpt Inspector viewer (if not already running on :5173)
npm run dev -- --port 5173 --strictPort

# 2. Run audit CLI unit tests
THRUM_OFFLINE=1 .venv/bin/python -m unittest tests/test_sculpt_audit_cli.py

# 3. Rebuild Stage 0 (GNM pure-quad L2) and publish straight to MAIN
THRUM_OFFLINE=1 PYTHONPATH=. .venv/bin/python -P scripts/build_mara_gnm_multires_stage0.py \
  --work-res 1800 --levels 2 --trace-dir workspace/mara-makehuman-10view/s0_gnm_v13 --publish

# 4. Run zoomed 11-region empirical audit + sub-step trace
THRUM_OFFLINE=1 .venv/bin/python -m thrum_pipeline.verify.sculpt_fidelity.audit_cli \
  --mesh web/public/sculpt-inspector/mara_makehuman_10view/steps/step_0_front.glb \
  --cameras workspace/mara-makehuman-10view/solved_cameras.json \
  --views-dir workspace/mara-makehuman-10view/views \
  --maps-dir workspace/mara-makehuman-10view/maps \
  --views front --skip-contacts \
  --trace-dir workspace/mara-makehuman-10view/s0_gnm_v12 \
  --out-dir workspace/mara-makehuman-10view/audit_latest
```

## Ruled-out pitfalls (do not repeat)

- **`solid.remesh` (`3.4 mm` marching cubes) on full bodies:** Bakes rectilinear corduroy stripes into cheeks/chin/forearms/insteps, shreds 5 mm ears into 2-voxel blobs, pinches the crotch arch, and facets fingertips. Stay on pure-quad Catmull-Clark `GNM Body v4`.
- **Accidental `pin = 25 * (1 - free)^2` lock:** `compute_people_freedom_mask` (`0.45` on hands) + `opposed_surface_clearance` on meshes containing interior `mouth_sock`/`eye_sockets` dropped `freedom` to `0.25–0.32` (`pin = 11–14`), completely freezing hands, ears, nose, and face. Keep all exterior skin at `freedom = 1.0`, feathering only `cavity_mask` (`rings=3, decay=0.72`).
- **Hard `0 -> 1` cavity freedom cliff:** Zippers eyelids, nostrils, and the lip slit (`v6`). Always use smooth 3-ring feathering on `cavity_mask`.
- **`limit_m = 26 mm` hard saturation at `L0`:** Clipped the entire front belly flat at `+26.0 mm`, locking in the base mannequin's linea alba groove (`v8`). Keep `L0` `limit_m >= 0.065 m`.
- **Wrong wrist joint axis (`hand.ry`):** In GNM, `hand.ry` is palmar flexion (folds hands edge-on, `hand IoU = 0.44`). `align_palms_along_camera_ray` tilts palms cleanly along Blender `Y` with `0.000 px` silhouette shift (`hand IoU = 0.93`, `med = 4.4° / 4.95°`).
- **Missing `*_arm_twist_*` joints:** Filtering `jn.endswith("_arm")` matched `0` elbow-bend vertices; include `"_arm" in jn and "elbow" not in jn`.
- **Unscaled `GLR` head crop:** Running `detect_glr_landmarks` directly on an `800 px` crop inflated `sigmas` past `3.5` and dropped all 534 anchors; normalize head crops to `512 px` long edge first.
- **Discontinuous `ray_blend_l0` at the elbow or wrist:** Ramping `ray_blend_l0` across a 2 cm wrist band creates a wrist cuff (`v5`); jumping `0 -> 1` at the `left_forearm` boundary creates an elbow band (`v11`). Keep `ray_blend_l0 = 0.0` across upper arm & elbow, ramping smoothly across mid-forearm `t = 0.35..0.95`.
- **Viewer query param:** `/sculpt.html` uses singular `mode=normal` (not `mode=normals`).
