# Thrum Engine Feature Requests (Driven by Digital Human Assets)

**Primary runtime target:** [`ryannel/Thrum`](https://github.com/ryannel/Thrum) (native-first Rust 3D engine with WebGPU tier, cooked asset pipeline, and `thrum mcp`).  
**Portability benchmark pair:** **Three.js** (`web/` + headless Node `GLTFLoader`) and **Godot 4.8** (`.cache/engine95/Godot.app`).

This ledger tracks concrete capabilities that **Thrum-Characters** needs from **Thrum** to ship AAA digital humans at Tier 1–3 quality. Whenever a real character export hits a missing feature, cook refusal/note, shading ceiling, or physics limitation in Thrum, we record a reproducible `TER-NNN` entry here (with exact crate/file pointers, repro asset/cook JSON, and acceptance criteria) so character production directly drives engine maturity.

---

## Verified Baseline in `ryannel/Thrum` (`main`, audited 2026-12-25)

Capabilities already present in Thrum that align directly with our interchange contract (`assets/contract/interchange.json`):

| Area | Verified Thrum Implementation | Alignment with `Thrum-Characters` |
| --- | --- | --- |
| **Cooker CLI & Diagnostics** | `crates/thrum-cook` (`thrum-cook cook <src> <store> [--final] --json`) emitting `{status, failed, refused, notes, published}` | Clean machine-readable contract; `notes` explicitly reports unsupported glTF features |
| **Skeleton & GPU Skinning** | `crates/thrum-asset/src/animation.rs` (`MAX_JOINTS = 256`, `MIN_JOINT_SCALE = 0.0001`), `crates/thrum-asset-gpu/src/skin/compute.wgsl` (4-weight compute-once GPU skinning + motion vectors `old_pos`/`clip_delta`) | Matches our 4-weight reduction (`reduction.py`), <256 bone budget, and positive-scale `.blend` hygiene check |
| **Face Morphs & Correctives** | `crates/thrum-cook/src/face.rs`, `crates/thrum-asset/src/animation/face.rs` (`MAX_SHAPES = 1024`, sparse `ShapeOffset`, `extras.targetNames`, `extras.correctives`) | Sparse morph storage is ideal for hero face blendshapes |
| **Locomotion & Footing** | `crates/thrum-cook/src/figure.rs`, `crates/thrum-animation` (gaits, inertialisation, analytical leg IK / planted feet, look-at, ragdoll) | Directly supports our chair-rise / walk / planted-foot (`<= 0.5 mm` drift) verification goals |
| **Cloth Simulation** | `crates/thrum-deformables`, `crates/thrum-cook/src/cloth.rs` (deterministic point-net cloth, capsule `Limb` collision, 240/480 Hz substeps) | Great deterministic foundation for garment simulation |
| **PBR Material Maps** | `crates/thrum-cook/src/material.rs` (`Colour` sRGB + alpha cutoff, `Normal` tangent-space, `Surface` ORM, `Emissive`) | Covers opaque Tier 1a base PBR cleanly |
| **Agent Inspection** | `thrum view --offscreen`, `thrum inspect --json`, `thrum mcp` (offscreen renders, `Appraisal` findings, scene stepping & photography) | Directly aligns with visual verification & automated regression checks |

---

## Active Feature Requests (`TER-001` – `TER-007`)

### `TER-001` — Unified Multi-Mesh Full-Body + Face Character Cooking
- **GitHub Issue:** [ryannel/Thrum#6](https://github.com/ryannel/Thrum/issues/6)
- **Priority / Milestone:** P0 (blocks **M0-C** first vertical slice in Thrum)
- **Observed Gap in Thrum:** `crates/thrum-cook/src/face.rs` requires a `*.face.glb` filename convention and assumes `"The scene holds one skinned mesh"`, keeping facial morph cooking separate from full-body locomotion (`crates/thrum-cook/src/figure.rs`) and multi-part character assemblies.
- **Why Digital Humans Need It:** A single hero character `.glb` contains multiple semantic meshes sharing one skeleton (`Body`, rigid `UpperTeeth` / `UpperGums` / `LowerTeeth` / `LowerGums`, deformable `Tongue`, `EyeLeft` / `EyeRight`, optional `CorneaLeft` / `CorneaRight`, `Hair`, and `Garment` layers) plus both body locomotion clips and facial morph targets.
- **Requested Capability:** Support cooking a unified multi-mesh skinned+morph character `.glb` (auto-detected or explicit `*.character.glb`) into one coherent cooked bundle preserving per-submesh material slots, rigid-attached submeshes (teeth/eyes), body locomotion, and facial morph targets without requiring separate `face` vs. `figure` glTF files.
- **Acceptance Criterion:** Cooking our M0-C vertical slice `.glb` exits `0` via `thrum-cook cook --json` with all character submeshes, skeleton joints, morph targets, and clips preserved and zero `failed` entries.

---

### `TER-002` — GPU Sparse Morph Target Evaluation in `skin/compute.wgsl`
- **GitHub Issue:** [ryannel/Thrum#7](https://github.com/ryannel/Thrum/issues/7)
- **Priority / Milestone:** P0 (blocks **M0-C** / **M1** real-time speech & facial animation in Thrum)
- **Observed Gap in Thrum:** `crates/thrum-asset/src/animation/face.rs` and `crates/thrum-animation/src/face.rs` evaluate sparse `ShapeOffset` deltas on CPU, while `crates/thrum-asset-gpu/src/skin/compute.wgsl` skins `SourceSkinVertex` directly without accumulating morph position/normal deltas on GPU prior to skeletal skinning.
- **Why Digital Humans Need It:** Simultaneous facial speech + expressions (50–150 active shapes) + pose-space correctives across a hero head/body must compose in **pre-skinning bind space** before bone matrix skinning, updating both deformed positions, vertex normals, and previous-frame motion vectors (`old_pos`).
- **Requested Capability:** Add GPU sparse morph accumulation before skinning in `thrum-asset-gpu/src/skin/compute.wgsl` (or a documented zero-stall preskinned upload path with exact normal/tangent updates and motion-vector parity).
- **Acceptance Criterion:** Reloading a talking + head-turning `.glb` in Thrum matches Blender and Three.js all-vertex evaluated positions within `p99 <= 0.4 mm` and `peak <= 2.0 mm` with clean motion vectors and shadow casting.

---

### `TER-003` — Pose-Space Correctives Driven by Joint Rotations (Not Only Morph Products)
- **GitHub Issue:** [ryannel/Thrum#8](https://github.com/ryannel/Thrum/issues/8)
- **Priority / Milestone:** P0 (blocks **M1** anatomical shoulder/elbow/hip/jaw deformation in Thrum)
- **Observed Gap in Thrum:** `crates/thrum-cook/src/face.rs` currently evaluates `extras.correctives` strictly as the product of named morph driver weights (`{"shape": "smileJawOpen", "drivers": ["smile", "jawOpen"]}`).
- **Why Digital Humans Need It:** Realistic anatomy (shoulder/clavicle elevation, deltoid/pectoral volume, elbow/knee creasing, forearm twist, and jaw-open lip-corner tension) requires **joint-rotation / swing-twist pose-space corrective drivers** (both linear/RBF pose-space shapes and Tier 3 sparse neural pose correctives such as MHR/SOMA-X).
- **Requested Capability:** Extend the cooked corrective descriptor so corrective shapes can be driven by bone local rotation angles/swing-twist cones (and compound bone × morph terms), alongside a Tier 3 hook for external/companion pose-corrective weight evaluators.
- **Acceptance Criterion:** Overhead arm reach and chair-rise clips on our M1 hero character trigger shoulder/hip pose-space correctives identically in Thrum and Blender without baking them into per-frame vertex caches.

---

### `TER-004` — Human PBR Material Extensions (Skin SSS, Wet Cornea Clearcoat, Alpha-Blended Anisotropic Hair, Wrinkle/Strain Maps)
- **GitHub Issue:** [ryannel/Thrum#9](https://github.com/ryannel/Thrum/issues/9)
- **Priority / Milestone:** P1 (blocks **M1** AAA close-up visual ceiling in Thrum)
- **Observed Gap in Thrum:** `crates/thrum-cook/src/material.rs` currently cooks only 4 roles (`Colour` with alpha cutoff, `Normal`, `Surface` ORM, `Emissive`) and `crates/thrum-cook/README.md` notes that `"blended alpha"` is left out. No dedicated skin SSS, clearcoat/wetness, anisotropic hair, or dynamic wrinkle/strain normal blending exists yet.
- **Why Digital Humans Need It:** Close-up realism under moving light breaks immediately without translucent skin shading (especially ears, nostrils, lips, eyelids), wet reflective corneas (`KHR_materials_clearcoat` / separate cornea refraction), smooth alpha-to-coverage / alpha-blended anisotropic hair cards & strands, and expression-driven dynamic wrinkle/strain micro-normal blending.
- **Requested Capability:**
  1. **Skin shader tier:** Subsurface scattering (pre-integrated or screen-space diffusion) with regional thickness/curvature mask + micro-normal detail tiling + expression-driven wrinkle/strain normal-map blending.
  2. **Eye/Cornea & Oral tier:** `KHR_materials_clearcoat` (or dedicated wet specular/refraction coat) for corneas/tear lines, plus oral cavity occlusion/wetness tint support.
  3. **Hair tier:** Alpha-to-coverage + sorted alpha-blended hair cards/strands with Marschner/Kajiya-Kay dual-lobe anisotropic specular and deep opacity / self-shadowing.
- **Acceptance Criterion:** Side-by-side moving-light renders of the M1 hero character in Thrum match or exceed our calibrated Three.js `web/` lab across midday sun, raking light, overcast, and warm dim light with zero opaque-cutout hair stair-stepping or plastic skin response.

---

### `TER-005` — Layered Cloth-on-Cloth & Coupled Soft-Tissue Support in `thrum-deformables`
- **GitHub Issue:** [ryannel/Thrum#10](https://github.com/ryannel/Thrum/issues/10)
- **Priority / Milestone:** P1 (blocks **M1/M3** layered wardrobe & soft-tissue realism in Thrum)
- **Observed Gap in Thrum:** `crates/thrum-deformables` currently steps a single point-net `Cloth` (`6–10 cm` point spacing) colliding against rigid capsule `Limb` proxies.
- **Why Digital Humans Need It:** Hero wardrobes require finer drape resolution (`< 1 cm`), multi-layer garment stacking (shirt under jacket, tight activewear over soft tissue) without interpenetration, and soft-tissue/cloth coupling so adipose/muscle deformation pushes fabric rather than clipping through it.
- **Requested Capability:**
  1. Consume our solver-agnostic garment companion fields (`layer_index`, `coupling_mode`, `density_kg_m2`, `stretch_stiffness`, `poisson_ratio`, `bend_stiffness`, `thickness_mm`, `friction`, `pin_weights`, `seam_edges`) from `assets/contract/interchange.json`.
  2. Support multi-layer garment ordering (`layer_index`) and mesh/capsule collision proxies (with optional volumetric `SoftTissueVolume` / NeDO-style coupled collision path for Tier 3).
- **Acceptance Criterion:** Layered shirt + jacket and tight activewear survive the M1 uninterrupted take (chair-rise → walk → turn → sit) in Thrum with zero visible skin-through-cloth or layer-through-layer clipping, and degrade cleanly to skinned fallback when sim is disabled.

---

### `TER-006` — Extend `thrum view` / `thrum inspect` for Contract Camera Renders & Posed Vertex/Joint Readback
- **GitHub Issue:** [ryannel/Thrum#11](https://github.com/ryannel/Thrum/issues/11)
- **Priority / Milestone:** P1 (accelerates **M0-C → M4** automated CI & dense reload checks)
- **Observed Gap in Thrum:** `tools/thrum-cli/src/view.rs` (`thrum view --offscreen`) and `tools/thrum-cli/src/inspect.rs` (`thrum inspect --json`) already render fixed preview panels and report `Appraisal` findings, but neither accepts caller-specified pinhole cameras (`cameras.json`) or dumps evaluated world-space vertex positions (`.f32`) and joint transforms at a specified `(clip, time)` for quantitative reload parity.
- **Why Digital Humans Need It:** Our automated verification harness (`thrum_pipeline/verify/glb_audit.py`) checks every exported `.glb` offline for dense vertex/joint reload parity (`p99 <= 0.4 mm`, `peak <= 2.0 mm`, bone `< 0.01 mm`) and deterministic pixel-aligned camera renders across lighting presets (`cameras.json`).
- **Requested Capability:** Extend `thrum view` / `thrum inspect` to accept a contract camera/light JSON list (`cameras.json`) and export evaluated world-space vertex buffers (`.f32`) and named bone transforms at specified `(clip, time)` or morph weight states, completely offscreen.
- **Acceptance Criterion:** `thrum_pipeline/verify/glb_audit.py` can invoke Thrum headlessly on macOS in `< 5 s` per character to verify dense reload parity and generate visual inspection contact sheets alongside Three.js and Godot 4.8.

---

### `TER-007` — Explicit Animated Bounds (`custom_aabb`) & `Uint32` Scalp Root Attachments
- **GitHub Issue:** [ryannel/Thrum#12](https://github.com/ryannel/Thrum/issues/12)
- **Priority / Milestone:** P2 (**M2–M3** production portability & full-body hero hair)
- **Observed Gap in Thrum:** Large locomotion displacements or hard-seek animation jumps can clip against rest-pose culling bounds (as seen in `proof/95-engine`), and hero full-body meshes exceed `65,535` triangles so hair root attachments require 32-bit triangle indices (`Uint32`).
- **Requested Capability:** Consume GLB-hashed `custom_aabb` per-mesh envelopes (or compute conservative animated skin+morph bounds during `thrum-cook`) so hard-seek / first-frame visibility never pops, and support `Uint32` barycentric scalp triangle attachments (`format v2` in `web/strands.js`) for hero hair.
- **Acceptance Criterion:** Hard-seek animation jumps from frame 0 to peak walk/turn frames show zero frustum/shadow culling drops in Thrum, and hair stays locked to a `> 70,000`-triangle body mesh under speech and locomotion.

---

## Filing Workflow for New Requests

When a new gap appears during M0-C, M1, M2, M3, or M4:
1. Reproduce it on the smallest non-holdout asset (never attach Sanaa/Lev holdout captures).
2. Capture the exact `thrum-cook cook --json` output (especially `failed`, `refused`, and `notes`) or screenshot from `thrum mcp` vs. Three.js/Blender.
3. Add a numbered `TER-NNN` entry above with: **Priority/Milestone**, **Observed Gap (exact crate/file)**, **Why Digital Humans Need It**, **Requested Capability**, and **Acceptance Criterion**.
4. Keep the character asset compliant with **Tier 1a/1b/2** portability in Three.js and Godot 4.8 while the Thrum feature is implemented, then close the `TER-NNN` item once verified against a pinned Thrum commit.
