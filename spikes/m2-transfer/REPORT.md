# M2 Full-Character Transfer

**PASS for the development cast and the Mara-to-Ivar wardrobe swap.** All four builds passed all four gates on the same frozen revision. Native inspection showed distinct identities and builds, continuous scalp coverage and no visible clothing intersections. Fine portrait detail and complete lid and lip closure remain limitations.

| Metric | [Mara](../../workspace/m2-full/mara/) | [Ivar](../../workspace/m2-full/ivar/) | [Arun](../../workspace/m2-full/arun/) | [Ivar in Mara’s outfit](../../workspace/m2-full/wardrobe_swap/) |
|---|---:|---:|---:|---:|
| Stature, m | 1.640 | 1.790 | 1.740 | 1.790 |
| Upper arm pivot span, mm | 330.9 | 413.5 | 385.0 | 413.5 |
| GLB, MiB | 39.7254 | 43.2713 | 43.2691 | 41.3565 |
| Vertices including splits | 165,194 | 183,985 | 183,929 | 181,514 |
| Triangles | 188,906 | 208,888 | 208,860 | 204,166 |
| Deform joints / Body morphs | 89 / 90 | 89 / 90 | 89 / 90 | 89 / 90 |
| Scalp anchors | 5,353 | 5,883 | 5,869 | 5,883 |
| Blend / runtime / bounds / deformation | Pass × 4 | Pass × 4 | Pass × 4 | Pass × 4 |
| Runtime reasons | `[]` | `[]` | `[]` | `[]` |
| Godot custom bounds | 13/13 | 13/13 | 13/13 | 13/13 |
| Frames per stage | 584 | 584 | 584 | 584 |
| Inversions / crossings | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| Lower teeth peak, mm to 3 decimals | 0.000 | 0.000 | 0.000 | 0.000 |
| Seated loss, master | 0.938048% | 0.953446% | 0.948089% | 0.953446% |
| Seated loss, runtime | 0.938069% | 0.953455% | 0.948112% | 0.953455% |
| Peak animated reload delta, mm | 0.001213 | 0.001027 | 0.001288 | 0.001027 |
| Clean project LODs | 3/3 | 3/3 | 3/3 | 3/3 |

[Cast sheet](../../workspace/m2-full/m2_full_cast_sheet.png) · [Wardrobe comparison](../../workspace/m2-full/wardrobe_swap/swap_comparison.png) · [Metrics](../../workspace/m2-full/metrics.json) · [File hashes](../../workspace/m2-full/verified_files.json)

## Verification

Each linked directory contains the editable master, hero GLB, notices, input hashes, both OBJ rest cages and all four companion files. The audit filenames below are relative to each directory.

- `audit_blend_file.json` passed with empty reasons, no GPL text blocks, no negative scales and no bendy deform bones.
- `audit_runtime_package.json` passed with empty reasons for all four GLBs. Khronos reported zero errors and warnings. Blender and Three.js passed dense reload. All 13 embedded images are power of two, at most 2048². Nine Stage 5 maps match the input bytes. Garment physics, soft tissue and 32-bit roots passed.
- `audit_godot_bounds.json` passed independently with the GLB hash bound to `custom_aabb.json` through the installed `bounds_path` argument. No missing meshes.
- `readback.json` and `deformation.json` cover 421 Arrival and 163 replacement Signal samples at 60 Hz. Each build made 16,352 calls to the repository deformation gate across the corrected master and reimported GLB. Zero failures, split separation, inverted triangles, anatomical intersections, garment-to-skin, garment self/layer or groom-to-skin/garment crossings. Per-frame records are in `deformation.jsonl.gz`.
- `package/` comes from `build_m3_runtime_package`. All 12 LOD files passed `verify_clean_project_package`, including Godot and validator checks, with both actions retained. LOD0 hashes match the final exports. See `clean_project.json`. Thrum cook was unavailable. The all-frame deformation result covers the hero level.

| Runtime measurements | Mara | Ivar | Arun | Swap |
|---|---:|---:|---:|---:|
| Arrival peak loss | 1.548153% | 1.544453% | 1.542079% | 1.544453% |
| Signal peak loss | 0.521769% | 0.516240% | 0.517615% | 0.516240% |
| Arrival lower teeth residual, mm | 0.000210506 | 0.000208890 | 0.000207280 | 0.000208890 |
| Signal lower teeth residual, mm | 0.000124428 | 0.000124529 | 0.000123077 | 0.000124529 |

The [binary swap comparison](../../workspace/m2-full/wardrobe_swap/swap_proof.json) verified identical joints, inverse binds, 364 non-clothing animation channels, body weights, positions and morphs. Only Knit and Trousers changed geometry. Floating-point shading tangents differed by at most 1.79 × 10⁻⁷ on Body and 1.20 × 10⁻⁷ on Hair, with unchanged handedness. The eight explicit swap poses and the complete sweep had zero cloth contacts.

## Native inspection

I examined the 2992 × 2560 sheet, original front portraits, [profiles and crowns](../../workspace/m2-full/profiles_and_crowns.png) and matched swap views. Cycles reloaded each final GLB. The key light changes azimuth between views.

- Arrival 226 and 387 show Mara’s warm complexion, rounded cheeks and curls, Ivar’s blue-grey eyes, prominent bridge, creases and swept grey hair, and Arun’s dark brows, beard and shorter crop. Crown and nape views at Signal 95 show continuous coverage. Individual cards remain visible near the temples. The portraits are bald, so the hairstyles are inferred.
- The brow fibres and lash lines follow the expressions. Blink 211 reduces visible eye area by about 97.4%. AA 305 shows both arches and tongue, with 237, 281 and 267 mm² of projected tongue respectively. MM 283 retains 0.56–0.67 mm² of upper arch visibility. See `features.json`. The shared eye and oral interfaces limit individual variation. Freckles, stubble, beard strands and fine wrinkles resolve more softly than the photos. Arun’s beard is texture only.
- Rise 41, Stride 155 and Signal 66 show the narrower and broader builds, stable waist overlap and clear arm and leg openings. I saw no clipping. The sleeveless edge stands slightly proud of the shoulder in profile. The tan waist stripe is trim. The swap preserves Ivar’s silhouette and changes both sleeve and trouser length.

## Frozen method and reversible choices

[Builder](build_character.py) · [Configuration](cast_config.json) · [Frozen manifest](../../workspace/m2-full/frozen.json) · SHA-256 `ac2e2a54d4280fad19dacac0122e63a334af242c9bdb6a0b231dbc64af5471c3`

1. Reused the archived M0-D pose-response training and M1 pre-insert surface as the common frame. Each fit supplies 14,704 GNM correspondences. Smooth identity transfer protects calibrated eye seats, oral contacts, nape and crown. Each build extracts OpenXR expressions and factors jaw rotation against its GNM identity. The rigid jaw, skin, actions, correctives, cages and root offsets scale together. No subject-specific sculpt or corrective branch was used.
2. The declarative body settings drive two GNM body modes, shoulder width, arm girth, waist and neck. These proportions are inferred. Editable vertex pigment adds bounded local contrast from each registered front portrait. The same scalp generator varies curl, sweep, length and tint. Each build has 980 brow ribbons and 184 lashes.
3. Both cuts use canonical rings and the target surface normals. Trousers use layer 1 and Knit layer 2, both `loose_draped`. The crew preset changes sleeve coverage, cuff length, trouser ease and weave direction. The swap takes Mara’s full preset from config. The pilot recorded 104 and 108 runtime garment contacts on Ivar and Arun. The final method preserves local normals in the underarm fold, tapers clearance and increases resting arm abduction by 4° across the cast. Frames 170–194 now receive an early check. All four outputs were rebuilt after freezing. No gate thresholds changed.
4. Replay from the repository root with `sh spikes/m2-transfer/run.sh`. The driver uses local Blender 5.3.1 through bpy, .venv Python, Node and cached Godot offline. No paid calls, holdout access or commits. The sheet uses a wider chair camera to keep fingertips in frame. The evidence covers sampled skinned fallback motion, allowing strand overlap. Live simulation, chair contacts, between-frame collisions, blind transfer and release clearance remain outside this result.
