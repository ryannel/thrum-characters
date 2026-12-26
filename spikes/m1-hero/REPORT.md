# Mara · M1 Hero Ceiling · GNM Body v4

**Promote Mara as the M1 development hero.** All four automated gates passed. I inspected both final sheets at native resolution. Mara reads more clearly in the eyes, cheek shape, nose and complexion. The blink, gaze change, four speech poses and smile release read across all four lights. I saw no clipping. Fine portrait detail and complete anatomical closure remain limitations.

| Metric | M0-C | M0-D | M1 Hero |
|---|---:|---:|---:|
| GLB, MiB | 49.8359 | 38.8757 | 39.8002 |
| Runtime vertices including splits | 116,123 | 162,882 | 165,823 |
| Triangles | 143,960 | 188,846 | 190,126 |
| Draw calls | 11 | 13 | 13 |
| Deform joints | 78 | 89 | 89 |
| Body quads | 26,456 | 31,748 | 31,748 |
| Open neck edges | 0 joined | 0 native | 0 native |
| Runtime Body targets | 226 | 94 | 90 |
| Dense Body morphs, MiB | 145.24 | 71.33 | 68.30 |
| All dense morphs, MiB | 151.93 | 86.577 | 83.3488 |
| Decoded RGBA textures, MiB | 135 | 32 | 78 |
| Largest texture | 4096² | 2048² | 2048² |
| Blender–Three.js p99, mm | 0.000394529 | 0.000007451 | 0.000007451 |
| Blender–Three.js peak, mm | 0.000718749 | 0.000022352 | 0.000022352 |
| Seated runtime volume loss | 0.928% | 1.015% | 1.006% |
| Maximum Arrival runtime loss | 1.176% | 1.626% | 1.602% |
| Inversions | 0 | 0 | 0 |
| Garment skin / self and layer crossings | 0 / 0 | 0 / 0 | 0 / 0 |
| Groom / anatomical crossings | 0 / 0 | 0 / 0 | 0 / 0 |
| Khronos errors / warnings | 0 / 0 | 0 / 0 | 0 / 0 |

[Historical measurements](../m0d-gnm-master/REPORT.md) · [Master](../../workspace/m1-hero/mara_m1_master.blend) · [Runtime](../../workspace/m1-hero/mara_m1.glb) · [File hashes](../../workspace/m1-hero/verified_files.json)

Memory estimates use 24 bytes per dense morph vertex and four bytes per texel before mipmaps. The additional maps account for the higher texture budget.

## Verified gates

- [audit_blend_file](../../workspace/m1-hero/audit_blend_file.json) returned `passed=true, reasons=[]`. Zero GPL text blocks, negative scales or bendy deform bones. The reopened master has 89 one-segment deform joints.
- [audit_runtime_package](../../workspace/m1-hero/audit_runtime_package.json) returned `passed=true, reasons=[]`. All 13 primitives carry explicit tangents, a single bounded UV set and up to four skin influences. All 13 images are power of two. Khronos reported five informational unused tangents on materials without normal maps. The dense stock reload compared 165,823 vertices per engine by bidirectional nearest distance. Godot 4.8 stable imported 13 meshes, 89 bones and two animations. Garment, tissue and uint32 root audits passed. The installed package function omits the bounds argument, so I separately ran [Godot with bounds](../../workspace/m1-hero/audit_godot_bounds.json) against the GLB hash. All 13 custom AABBs applied, with no missing meshes.
- [deformation.json](../../workspace/m1-hero/deformation.json) returned `passed=true`. The stock deformation gate ran 16,352 times over 584 frames at 60 Hz across the corrected master and imported runtime. [Per-frame records](../../workspace/m1-hero/deformation.jsonl.gz) · [Animated reload](../../workspace/m1-hero/readback.json). Maximum animated point difference was 0.001041 mm with zero split separation. Seated losses were 1.411434% for raw skinning, 1.006193% corrected and 1.006197% reloaded.
- [edit_propagation.json](../../workspace/m1-hero/edit_propagation.json) returned `passed=true, package_passed=true`. The [edited runtime audit](../../workspace/m1-hero/edit_propagation/audit_runtime_package.json) returned `passed=true, reasons=[]`. The [edited bounds audit](../../workspace/m1-hero/edit_propagation/audit_godot_bounds.json) applied all 13 bounds.

| Clip and stage | Frames | Failed / inverted / crossings | Lower teeth peak, mm | Peak loss |
|---|---:|---:|---:|---:|
| Arrival master | 421 | 0 / 0 / 0 | 0.000212332 | 1.602253% |
| Arrival GLB | 421 | 0 / 0 / 0 | 0.000207493 | 1.602241% |
| Signal master | 163 | 0 / 0 / 0 | 0.000175842 | 0.585403% |
| Signal GLB | 163 | 0 / 0 / 0 | 0.000123800 | 0.585411% |

All lower-arch rigid-fit residuals round to **0.000 mm**. Contact tests cover nonadjacent anatomy, inserts, garments against anatomy, cloth self and layer contacts, and groom against anatomy and wardrobe. They allow overlapping strands. The chair is staging geometry. These checks cover sampled frames and the skinned fallback, with no live cloth solver or between-frame collision claim.

## Neutral sculpt propagation

[edit.py](edit.py) reopened the master, changed Body Basis and carried the observed displacement through every relative shape. It moved the cages via SkinPoint correspondence and reconstructed scalp anchors from canonical triangles and barycentric coordinates, retaining strand offsets. It saved and reopened a separate [edited master](../../workspace/m1-hero/edit_propagation/mara_m1_edited.blend), exported the [edited GLB](../../workspace/m1-hero/edit_propagation/mara_m1_edited.glb) and imported it into a clean scene.

- [Decoded vertex checks](../../workspace/m1-hero/measurements.json) found 5.000 mm at the deltoid and 3.000 mm each at cheek, temple and hip. 1,170 Body points moved over 0.001 mm. The temple and hip strokes exercise the groom and trousers directly.
- 251 of 5,353 anchors moved, peaking at 2.732727 mm. Reloaded Hair moved 2.732738 mm with 0.000154 mm maximum pin reconstruction error. Knit moved 5.000 mm and Trousers 3.000 mm. Maximum clearance-offset change was 0.00000833 mm. Cage-to-reload errors were 0 and 0.00002235 mm respectively.
- Bind and 20 poses across both actions had zero garment, groom or anatomical crossings. Peak edited animated reload difference was 0.000954 mm. This demonstrates localized edits on unchanged topology.

## Native visual inspection

I inspected [Arrival under four lights](../../workspace/m1-hero/hero_lighting.png) at 2496 × 2510 and the [reference and paired GLBs](../../workspace/m1-hero/compare_m0d_vs_m1.png) at 1880 × 2270. The comparison uses matched runtime framing and overcast lighting. The portrait supplies neutral evidence only. [Clay, moving eye light and Signal](../../workspace/m1-hero/inspection.png) add profile, reverse light, gaze transitions and rear coverage.

- Frames 0, 41 and 149 show separate waist and leg silhouettes through the rise and walk. The stepped shoulder edge in M0-D becomes a continuous curve. Across the same 140 armhole boundary points, the 95th-percentile turn fell from 72.06° to 17.82°. The final clay profile clears the earlier ridge behind the ear. Curls cover the crown and nape.
- At 226, the dark limbus, brows, upper lashes, cheek and nose shading bring the face closer to Mara. Catchlights change with the key. Midday retains forehead detail, overcast shows the eye margins, raking preserves cheek form, and dim warm retains separation at the lips. The render still looks softer than the photograph, especially freckles, lip folds and lower lids. The brows are more sharply arched. Individual curl cards remain visible near the temples.
- At 211 the lashes follow the descending lids. FF at 248 exposes upper enamel, OO at 268 projects and narrows the lips, MM at 283 reads closed, and AA at 305 reveals both arches and a pink tongue. The asymmetric smile at 387 relaxes by 420 with slight resting lip separation. [Frontal ray samples](../../workspace/m1-hero/features.json) at 0.25 mm spacing show about 97.4% less eye area at blink than contact. MM retains 0.5625 mm² of projected upper-arch visibility. These poses read as closure at sheet size but retain tiny gaps. AA shows 237.19 mm² of projected tongue.

## Reversible decisions and replay

1. [Fit](../../workspace/m1-hero/fit.json) uses the cached three-view Stage 2 solution. I mapped 14,704 shared head points, blended the fitted Body identity through the lower face and jaw, and retained M0-D proportions, nape, ear support and resized inserts. The raw transfer intersected at the ears, lips and internal anatomy. Local clearance work includes socket depth, lid rest, lip width and oral vault. On 4,432 exterior facial mask points the final displacement from the aligned standalone fit was 0.432 mm median and 8.687 mm p95. This measures the fusion adjustments, not portrait accuracy. The native shell remains closed at 1.640405 m.
2. Nine embedded Stage 5 PNGs match their source hashes byte for byte. The skin normal strength is 0.31. Vertex pigment adjusts complexion, eye margins, lip and sclera tone. I retained both blended clearcoat shells and radially adjusted iris scale around the native (0.5, 0.5) pole. Stage 5 derives skin albedo from the views and synthesizes regional detail, ocular and oral maps.
3. [Extraction](extract.py) calls OpenXRBodyDriver and GNMBodyAdapter.factorize_jaw_from_expression. [Facial rigging](face.py) scales the extracted hinge and solves residuals against the final jaw weights with bounded local strain. Arrival spans 6.669° at the jaw and 9.936° / 9.896° of left / right eye yaw. Seven expressive Body shapes complement 83 runtime pose correctives. Eight unused shoulder elevation keys remain editable in Blender. The tongue, 980 brow ribbons and 184 lashes have separate targets.
4. [Wardrobe](wardrobe.py) relaxes the armhole tangentially and rotates quad diagonals at three-corner boundary triangles. Trousers use layer 1 and Knit layer 2, both loose_draped. [Garments](../../workspace/m1-hero/garment_physics.json) · [Knit](../../workspace/m1-hero/Knit_rest.obj) · [Trousers](../../workspace/m1-hero/Trousers_rest.obj) · [Tissue](../../workspace/m1-hero/soft_tissue.json) · [Roots](../../workspace/m1-hero/hair_roots.npz) · [Bounds](../../workspace/m1-hero/custom_aabb.json)
5. Replay from the root with `sh spikes/m1-hero/run.sh`. Uses .venv Python with local Blender bpy, Node and Godot, the archived M0-D fields and offline caches. No paid calls, holdouts or commits. [Inputs](../../workspace/m1-hero/inputs.json) · [Notices](../../workspace/m1-hero/NOTICE.txt). This is a Mara development result. Distribution clearance and cross-subject transfer remain outside this study.
