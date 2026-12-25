# Thrum Characters — Milestone Plan & Teamwork Contract

This document defines the minimal Day-0 interchange contract, the ordered milestones (`M0`–`M4`), and the balanced 4-lane `/teamwork` structure for [docs/architecture.md](architecture.md).

---

## 0. Minimal Day-0 Contract (Fast Start Without Premature Freeze)

Before the four parallel lanes start M0, freeze **only** the minimal shared interchange contract (avoid prematurely locking final vertex indices, exact bone hierarchies, 33-point lip layouts, or binary pin formats until M0 trials pick the winning topologies):

1. **Interchange basics (`assets/contract/interchange.json` v0):** Units (metres), coordinate conventions (Blender Z-up ↔ glTF Y-up +Z forward), semantic anatomical landmark names, canonical part IDs (`Body`, `UpperTeeth`, `UpperGums`, `LowerTeeth`, `LowerGums`, `Tongue`, `EyeLeft`, `EyeRight`, `Hair`, `Garment`), immutable `stage.json` / `provenance.json` schemas, explicit topology version tags, and the initial evaluation fixtures (including `proof/116`'s rejected stretch failure as a mandatory negative regression test).
2. **Known-Geometry Control Set & Sealed Holdouts:** Assemble 2–3 rights-cleared 3D control characters (rendered through known cameras/lights) for objective reconstruction benchmarking, and pre-generate/SHA-256-lock sealed full-body + wardrobe `01_design/` packs for **Sanaa**, **Lev**, and **2 completely unseen identities**, plus a reserved unseen dialogue/walk/wardrobe combo kept untouched until M4.

---

## 1. Milestone Ladder

### M0 — Foundation Trials (Pick Winners on Evidence)
**Goal:** Run head-to-head facial and body candidate trials on real development identities, establish acquisition/licensing clarity, and verify a minimal end-to-end master-to-runtime export.

- **Workstreams:**
  - **Facial trial (ICT-FaceKit Light [MIT] vs. best existing baseline):** Perform oral surgery (rigid `UpperGums`/`LowerGums`, skinned retromolar/oral-floor sleeve, pure-quad `Tongue` + `tongueOut`) and opaque-safe portable eyes (leveraging CC0 `Eye - Realistic` from `human-base.blend`); build the 3-layer facial rig prototype (animator controls + ARKit adapter, TMJ jaw + bounded lip-to-tooth pressure, inverse-jaw-space FACS + physics-baked/authored correctives); fit **2 contrasting dev heads** and drive demanding motion (relaxed asymmetric smile, smile → `AA`, `OO` → lip seal, lower-lip-on-upper-incisors, speech with visible tongue via **NVIDIA Audio2Face-3D** or real dialogue audio, look-down blink, neutral return).
  - **Body trial (Evolved HM08/MPFB via `pipeline/harness/space.py` vs. Blender Studio v1.4.1 CC0 with transferred parameter space):** Assemble the 4-layer anatomy using existing open-source assets—**144 CC0 skeleton bones** in `.cache/sculpt98/library/human-base.blend`, **Blender Rigify** (twist bones, clavicle/shoulder, foot roll, IK/FK), **MyoSuite/OpenSim (Apache 2.0)** muscle-tendon paths & joint limits, and physics-baked pose-space correctives—and compare on **2 contrasting body builds** performing real **Quaternius (CC0) / CMU MoCap** chair-rise, overhead reach, forearm twist, walking, and sitting compression.
  - **Minimal end-to-end vertical slice:** Assemble one provisional character in Blender, export one portable glTF (`[0,1]²` UVs via Blender `SLIM`/`xatlas`, 60 Hz, `custom_aabb`), and verify independent reload in Blender, Three.js, and Godot 4.8 alongside the automated `proof/116` stretch-rejection test.
  - **Human checkpoint:** Plan a brief visual review (and optional 30-minute interactive Blender GUI pass for the one-time neck seam / master UV seams if headless `bmesh` stitching shows twist or UV distortion).
- **Decisive Exit Evidence:**
  1. Direct side-by-side clay & motion evidence on 2 contrasting heads and 2 contrasting bodies selecting the winning facial and body topologies (confirming each person keeps *their own* characteristic way of moving).
  2. Verified upstream provenance & archive hashes for the chosen bases.
  3. One editable master + one working runtime export reloading cleanly in Blender, Three.js, and Godot 4.8.
- **Non-Goals:** Do not build 8–12 speculative archetypes, full 3-LOD baking, or finished wardrobe before picking the winning face and body foundations.

---

### M1 — Hero Ceiling (One Extraordinary Complete Character)
**Goal:** Build the single best complete, editable, convincingly performing digital human the team can produce—establishing the true AAA quality bar in clay, surfaces, eyes, groom, wardrobe, and motion.

- **Deliverables:**
  - Fuse the winning M0 head and body into one unified continuous quad master (`assets/master/base_master.blend` + versioned `schema.json`).
  - Complete **one approved development hero character** end-to-end: neutral clay sculpt (verified against the known-geometry control benchmark), 3-layer facial + full-body motion, delit physically calibrated skin/roughness/pore microdetail, wet eyes (`cornea.js` + `_WETLINE`), jaw-aware oral aperture shading (`oral.js`), editable Blender hair curves + `Uint32` runtime cards/strands, and a real draped garment over the continuous hidden body.
  - **Specialist craft rule:** Meticulously recorded specialist sculpts/correctives on the *reusable foundation* are explicitly allowed here to discover the true quality ceiling (and logged cleanly so M2 turns them into reusable/automated assets).
- **Decisive Exit Evidence:**
  1. **One uninterrupted moving-light take** (chair-rise → walk → eye contact → speech → smile → fade to neutral) with believable speech, eyes, skin, groom, and cloth under midday sun, overcast, raking, and dim warm lighting.
  2. Independent visual review against a declared contemporary AAA reference bar — passes the whole-character visual veto (no disturbing defects in clay or shaded motion).
  3. Plain grey clay holds up under moving light from unfamiliar angles with zero garment imprints on the bare body underneath.

---

### M2 — Transfer (Repeatable Across a Varied Development Cast)
**Goal:** Convert every M1 craft win into repeatable, automated construction across **3+ substantially different development characters** with zero per-character corrective sculpting.

- **Deliverables:**
  - Frozen, scripted Stages 1–5 (`01_design/` → `05_accessories/`) with `--plan` cost dry-runs, SHA-256 receipts, and `THRUM_OFFLINE=1` replay.
  - Complete Tripo-free production path benchmarked alongside optional masked Tripo prior (accepted only where it measurably beats independent views on the known-geometry control set and dev cast).
  - Shared performance clip applied identically to all 3+ varied dev characters (different sexes, ages, facial structures, builds, complexions).
- **Decisive Exit Evidence:**
  1. All 3+ contrasting dev characters built by the same frozen code pass the M1 whole-character visual, clay, lighting, and motion bars without per-character hand-sculpted correctives.
  2. Every remaining manual intervention is explicitly documented and bounded to creative sign-off only.
  3. Swapping hairstyles and outfits across the dev cast works cleanly without re-rigging or re-baking the body.

---

### M3 — Production Portability (3-Tier Runtime, Decoupled LODs & Edit Propagation)
**Goal:** Make exported packages genuinely portable for external animators and engines while protecting artist editability in Blender.

- **Deliverables:**
  - Region-optimized decoupled runtime LODs (`lod0.glb`–`lod2.glb` + LOD 3+ crowd/impostor hook) baked to strict `[0,1]²` UVs (zero UDIMs) with 4-weight joint-lever reduction and `Uint32` topology-resilient hair pins.
  - **All 3 portability tiers** verified:
    - **Tier 1 (Portable playback):** Baked 60 Hz clips match master (`p99 <= 0.4 mm`, `peak <= 2.0 mm`, bone error `< 0.01 mm`, planted foot drift `<= 0.5 mm`, zero hard-seek frustum culling).
    - **Tier 2 (Portable animation):** Replacement walk and dialogue clips driven via standard humanoid skeleton + documented morph controls deform acceptably without Thrum tooling.
    - **Tier 3 (Enhanced animation):** Redistributable companion evaluator restores nonlinear correctives, contact response, dynamic wrinkle/strain/blink/labial maps, cornea/oral shaders, strands, and soft-tissue/cloth sim data.
  - Modular body-under-wardrobe runtime strategy (swapping a coat for a sleeveless outfit exposes intact body geometry cleanly).
  - Post-wardrobe edit propagation: editing neutral `Body` clay in `hero_master.blend` automatically updates garment clearances, collision proxies, visibility masks, and hair root pins on re-export.
- **Decisive Exit Evidence:**
  1. Clean-project animator test: open *only* the exported runtime package (`lod*.glb` + `asset.json` + companion files) in a clean project with Thrum authoring tools closed, and swap both motion (walk + dialogue) and wardrobe cleanly.
  2. Verified Tier 1–3 reload in **Blender, Three.js, and Godot 4.8** (plus **Thrum** integration check).
  3. Post-wardrobe sculpt-edit roundtrip succeeds with zero manual re-rigging.

---

### M4 — Blind Holdout Proof & Redistribution Readiness
**Goal:** Freeze the entire pipeline and prove blind generalisation and clean commercial redistribution.

- **Deliverables:**
  - Blind run of the frozen pipeline on the sealed holdout cast (**Sanaa**, **Lev**, and **2 completely unseen identities**) plus the **reserved unseen dialogue, locomotion, and wardrobe combination**.
  - Uninterrupted hero take rendered in **Three.js**, **Godot 4.8**, and **Thrum (Rust engine)**.
  - Complete per-character `provenance.json`, recipient licence grant, and verified `THRUM_OFFLINE=1` replay archive.
- **Decisive Exit Evidence:**
  1. Every held-out identity and unseen motion/outfit combination passes the M1–M3 visual, motion, lighting, and dense reload gates with zero per-subject code changes or hand-tuning.
  2. Clean-project swap test passes in Three.js, Godot 4.8, and Thrum.
  3. Full provenance and licensing audit confirms clean commercial use, modification, and redistribution rights for every shipped file.

---

## 2. Balanced Parallel `/teamwork` Lanes

One lead role owns the **integrated visual result** with explicit veto authority to reject locally metric-passing work that degrades the whole character. Work starts across four balanced lanes (removing any single-lane bottleneck):

| Lane | Owns | First Deliverable (M0) | Subsequent Ownership (M1–M3) |
| --- | --- | --- | --- |
| **Lane 1: Facial Anatomy & Performance** | ICT-FaceKit oral surgery, portable eyes, 3-layer facial rig, inverse-jaw FACS, bounded lip/tooth contact, expression transfer | **2 fitted dev heads** performing the demanding facial/oral motion suite vs. existing baseline | Hero facial polish (M1), automated facial transfer (M2), Tier 2/3 facial portability (M3) |
| **Lane 2: Body Anatomy & Motion** | Evolved HM08/MPFB (`space.py`) vs. Blender Studio v1.4.1 body trial, twist/scapula/toe skeleton, joint correctives, plantar foot lock, soft-tissue stiffness maps | **2 contrasting bodies** performing chair-rise, reach, twist, walk, and sitting | Neck fusion & unified body master (M1), automated body transfer (M2), modular body-under-wardrobe & edit propagation (M3) |
| **Lane 3: Identity & Appearance** | OpenAI/Gemini design & pose-guided captures, known-geometry control set, calibrated neutral reconstruction, optional Tripo ablation, delit PBR skin/eye surface ceiling & relighting | **Known-geometry control benchmark + 1 signed dev identity** reconstructed in clay and shaded under multiple unfamiliar lights | Hero skin/eye/wrinkle/strain ceiling (M1), frozen Stages 1, 2 & 4 across 3+ dev cast (M2), `[0,1]²` runtime baking (M3) |
| **Lane 4: Integration & Independent Verification** | Blender master assembly, decoupled runtime LODs, `thrum_pipeline/native/` C++ kernels (`swept.cpp`, `projector.cpp`, `hair_segments.cpp`), jaw-aware `web/` viewer (`oral.js`, `cornea.js`, `Uint32` `strands.js`), Blender/Three.js/Godot/Thrum dense reload & regression fixtures (`proof/116`) | **Minimal end-to-end exported character** + independent reload comparison + automated `proof/116` stretch-rejection gate | Full-body hero take verification (M1), cross-cast visual/metric gates (M2), 3-tier portability & clean-project swap tests (M3) |

*Grooming & Wardrobe work spins up dedicated tasks as soon as the first provisional integrated body lands at the end of M0/early M1 so hair and cloth are built in continuous contact with the real moving character.*

### Rules for Every Worker
- **Respect the versioned interchange contract** — update `interchange.json` / `schema.json` explicitly rather than inventing private bone, UV, or shader names.
- **No imports from quarantined HM08 patch modules** (`anatomy.py`, `conform.py`, `character_fit.py`); selectively extract and unit-test proven isolated utilities into `thrum_pipeline/`.
- **Never touch the sealed holdouts** (**Sanaa**, **Lev**, 2 unseen identities, and unseen performance/outfit) until M4 freeze.
- **Cache paid API calls immediately** with SHA-256 receipts under `workspace/characters/` (gitignored); every build step must replay with `THRUM_OFFLINE=1`.
- **Whole-character visual proof required** — every milestone handoff includes real clay + shaded moving-light renders from unfamiliar angles, motion midpoints, and independent engine reload reports.
