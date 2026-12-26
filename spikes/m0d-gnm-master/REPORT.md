# Mara on GNM Body v4 · M0-D

**All four gates passed. GNM wins on native neck continuity, file size, estimated memory, crown coverage, brow and lash detail, and wardrobe separation.** M0-C retains an advantage in geometry cost, seated volume retention and facial performance. The GNM build is a useful candidate for Mara. A wider production switch remains unproven.

| Metric | M0-C | M0-D |
|---|---:|---:|
| GLB, MiB | 49.8359 | 38.8757 |
| Runtime vertices including splits | 116,123 | 162,882 |
| Runtime triangles | 143,960 | 188,846 |
| Draw calls | 11 | 13 |
| Deform joints | 78 | 89 |
| Body quads | 26,456 | 31,748 |
| Open neck edges | 0 after joining | 0 native |
| Body morph targets | 226 | 94 |
| Body dense position and normal RAM, MiB | 145.24 | 71.33 |
| All dense morph RAM, MiB | 151.93 | 86.577 |
| RGBA texture RAM, MiB | 135 | 32 |
| Largest texture | 4096², also 3072² suit | 2048², all power of two |
| Blender–Three.js p99, mm | 0.000394529 | 0.000007451 |
| Blender–Three.js peak, mm | 0.000718749 | 0.000022352 |
| Seated runtime volume loss | 0.928% | 1.015% |
| Maximum Arrival runtime loss | 1.176% | 1.626% |
| Inversions, both clips and stages | 0 | 0 |
| Cloth against skin / cloth self or layer | 0 / 0 | 0 / 0 |
| Hair against skin / anatomical crossings | 0 / 0 | 0 / 0 |
| Validator errors / warnings | 0 / 0 | 0 / 0 |

[Archived baseline](../m0c-vertical-slice/REPORT.md) · [Master](../../workspace/m0d-gnm-master/mara_gnm_master.blend) · [GLB](../../workspace/m0d-gnm-master/mara_gnm.glb) · [Bounds](../../workspace/m0d-gnm-master/custom_aabb.json) · [Notices](../../workspace/m0d-gnm-master/NOTICE.txt)

The file shrank 22%. The dense estimates assume float32 positions and normals, 24 bytes per target vertex. The texture estimate assumes decoded RGBA without mipmaps. Neither measures resident GPU memory. The reduction reflects material resolution and a smaller expression set as well as the change of foundation.

## Full-size visual inspection

I inspected the [reopened clay master](../../workspace/m0d-gnm-master/clay.png), [reimported dressed runtime](../../workspace/m0d-gnm-master/dressed.png) and [paired runtime renders](../../workspace/m0d-gnm-master/compare_vs_m0c.png) at native size. The comparison reopens both GLBs with matching shot settings and eye-relative close-ups.

- The neck wire view at Arrival 226 and the three lights at Signal 61 show continuous anatomy. The clay full-body views retain both garments. Surface detail at the clavicles and toes is subdued.
- Signal 43 shows curls covering the rear strip of exposed cap in M0-C. Fine tips break up the stepped frontal edge at Arrival 279. The short silhouette follows the archived groom. Individual ribbons remain visible at the temples. The brow stroke directions and upper lashes are visible in the paired eye crop. I saw no exposed rear cap, cornea artifacts or coarse freckle mottling. Catchlights are small. The complexion and relief are procedural, and the face remains smoother and narrower through the eyes than the portrait reference.
- The knit clears the waist, and the two trouser legs hang away from the calves during the rise and stride. No skin broke through in the reviewed frames. The armhole edges look angular at close range. The trouser folds move with the rig. The chair is staging geometry outside the collision checks.
- Arrival 305 and 317 show different mouth openings. The smile is restrained, and the resting lips retain a small gap. The compact performance loses the archived blink, independent gaze and detailed speech articulation. These are limitations for close dialogue shots.

## Reversible choices and evidence

Run from the root with `sh spikes/m0d-gnm-master/run.sh`. This uses the local Blender 5.3.1 Python module in `.venv`, the local Godot 4.8 binary and offline caches. The scripts adapt M0-C's authored score, stage, exporter and readback. The report retains the reviewed run. [Source hashes](../../workspace/m0d-gnm-master/inputs.json) · [Verified files](../../workspace/m0d-gnm-master/verified_files.json)

1. I matched the archived neutral height of 1.640405 m, fitted 200 body and face PCA coefficients against the archived surface, and shaped nose and lip volume using the local Mara views. The [fit](../../workspace/m0d-gnm-master/fit.json) has 8.35 mm median nearest-point distance on the selected fitting samples before the final regional edits. This is an approximate likeness. The native SKIN sphere has 31,750 points, 63,496 edges, two faces per edge and Euler characteristic 2. No neck bridge is required. Native charts remain on the body. The interiors use directional iris charts. Source pixels were not baked.
2. This checkout lacks the requested symbol `thrum_pipeline.export.reduction.reduce_weights_top_k`. [foundation.py](foundation.py) calls that module's existing hierarchy-aware `reduced(..., budget=4)` directly on over-budget rows with identity stencils. The upper and lower dental assemblies are rigid head and jaw children by weight. I deepened the sockets, adjusted oral clearance, resized the inserts and inverted the jaw blend on the opening target. A 6.7° hinge drives opening. The worst rigid-fit residual across all samples was 0.0002121 mm or **0.000 mm** at the requested precision.
3. [Pose training](posefield.py) and [elevation correction](reach.py) use isolated rotations and bilateral hip grids independent of both clips. Joint-driven keys correct volume and stretch. Runtime channels split signed coefficients into unipolar targets. The [extra 159° bilateral test](../../workspace/m0d-gnm-master/contract.json) on the reopened master reduced fitted raw peak stretch from 7.635× to 1.997× and inversions from 201 to zero. The archived 11.46× came from the unfitted native evaluation. **The extra pose still produces 592 nonadjacent body overlap pairs**, including crossed forearms. Its strain pass does not imply collision clearance. This stress pose is outside the two clips.
4. The [groom](../../workspace/m0d-gnm-master/hair.json) has 2,560 curl cards and 1,016 fine cards with [32-bit canonical pins](../../workspace/m0d-gnm-master/hair_roots.npz), plus 690 brow and 182 lash ribbons. Opaque interiors support playback without the optional blended clearcoat shells. The contact test checks the groom against anatomy and garments. It allows strand-to-strand overlap.
5. The sleeveless knit and cropped trousers use separate open patterns, authored ease, folds and skinned correctives. The [garment data](../../workspace/m0d-gnm-master/garment_physics.json) indexes [knit](../../workspace/m0d-gnm-master/Knit_rest.obj) and [trouser](../../workspace/m0d-gnm-master/Trousers_rest.obj) cages in rest metres. Pins and [soft-tissue fields](../../workspace/m0d-gnm-master/soft_tissue.json) use canonical point order. Material coefficients are starting assumptions. The exported fallback was tested without running a dynamics solver.
6. Arrival was installed first, then Signal was added after reopening the rig. The body score was retargeted with leg IK and twist distribution. Facial timing was rebuilt for the compact controls. [Dense animated readback](../../workspace/m0d-gnm-master/readback.json) compared every vertex at all 421 + 163 keys with zero split separation and a 0.001041 mm worst peak. The table's Blender–Three.js comparison is the independent stock reload check.
7. [Verification](verify.sh) runs the three stock file audits and the stock regional deformation gate at default thresholds. The four complete return records follow. The [16,352 individual regional results](../../workspace/m0d-gnm-master/deformation.jsonl.gz) cover every triangle at each 60 Hz key in both stages. M0-D counts raw BVH overlaps between anatomical parts, nonadjacent self pairs and garment contacts. M0-C used strict anatomical transversals. Neither run guarantees clearance between keys. No holdout or public release claim is made.

## Exact gate outputs

<details>
<summary>audit_blend_file</summary>

[JSON](../../workspace/m0d-gnm-master/audit_blend_file.json)

```json
{
  "file": "workspace/m0d-gnm-master/mara_gnm_master.blend",
  "passed": true,
  "reasons": [],
  "gpl_text_datablocks": [],
  "negative_scale_objects": [],
  "bendy_deform_bones": []
}
```

</details>

<details>
<summary>audit_glb</summary>

[JSON](../../workspace/m0d-gnm-master/audit_glb.json)

```json
{
  "file": "workspace/m0d-gnm-master/mara_gnm.glb",
  "passed": true,
  "reasons": [],
  "structure": {
    "file": "workspace/m0d-gnm-master/mara_gnm.glb",
    "sha256": "8596e0df541e3bcc4f4e9058c6277bdbe829ca1c36d116ca3b19a83706692a0d",
    "file_size_mb": 38.8757,
    "draw_calls": 13,
    "total_vertices": 162882,
    "total_triangles": 188846,
    "max_morph_targets_per_primitive": 94,
    "estimated_morph_mb": 86.577,
    "image_count": 8,
    "estimated_texture_rgba_mb": 32.0,
    "skin_joint_counts": [
      89
    ],
    "animation_count": 2,
    "uv_violations": [],
    "skin_violations": [],
    "meshes": [
      {
        "mesh": "Body",
        "primitive": 0,
        "vertices": 33155,
        "triangles": 63496,
        "morph_targets": 94,
        "skinned": true
      },
      {
        "mesh": "EyeLeft",
        "primitive": 0,
        "vertices": 409,
        "triangles": 744,
        "morph_targets": 0,
        "skinned": true
      },
      {
        "mesh": "EyeRight",
        "primitive": 0,
        "vertices": 409,
        "triangles": 744,
        "morph_targets": 0,
        "skinned": true
      },
      {
        "mesh": "CorneaLeft",
        "primitive": 0,
        "vertices": 410,
        "triangles": 768,
        "morph_targets": 0,
        "skinned": true
      },
      {
        "mesh": "CorneaRight",
        "primitive": 0,
        "vertices": 410,
        "triangles": 768,
        "morph_targets": 0,
        "skinned": true
      },
      {
        "mesh": "UpperTeethGums",
        "primitive": 0,
        "vertices": 1636,
        "triangles": 2828,
        "morph_targets": 0,
        "skinned": true
      },
      {
        "mesh": "LowerTeethGums",
        "primitive": 0,
        "vertices": 1644,
        "triangles": 2828,
        "morph_targets": 0,
        "skinned": true
      },
      {
        "mesh": "Tongue",
        "primitive": 0,
        "vertices": 967,
        "triangles": 1824,
        "morph_targets": 1,
        "skinned": true
      },
      {
        "mesh": "Trousers",
        "primitive": 0,
        "vertices": 4566,
        "triangles": 8612,
        "morph_targets": 83,
        "skinned": true
      },
      {
        "mesh": "Knit",
        "primitive": 0,
        "vertices": 3532,
        "triangles": 6426,
        "morph_targets": 81,
        "skinned": true
      },
      {
        "mesh": "Hair",
        "primitive": 0,
        "vertices": 105280,
        "triangles": 94576,
        "morph_targets": 0,
        "skinned": true
      },
      {
        "mesh": "Brows",
        "primitive": 0,
        "vertices": 8280,
        "triangles": 4140,
        "morph_targets": 0,
        "skinned": true
      },
      {
        "mesh": "Lashes",
        "primitive": 0,
        "vertices": 2184,
        "triangles": 1092,
        "morph_targets": 0,
        "skinned": true
      }
    ],
    "images": [
      {
        "index": 0,
        "name": "skin.png",
        "width": 2048,
        "height": 2048,
        "encoded_bytes": 305020,
        "rgba_bytes": 16777216
      },
      {
        "index": 1,
        "name": "grain.png",
        "width": 1024,
        "height": 1024,
        "encoded_bytes": 2046521,
        "rgba_bytes": 4194304
      },
      {
        "index": 2,
        "name": "rough.png",
        "width": 1024,
        "height": 1024,
        "encoded_bytes": 938131,
        "rgba_bytes": 4194304
      },
      {
        "index": 3,
        "name": "eyes.png",
        "width": 1024,
        "height": 512,
        "encoded_bytes": 58200,
        "rgba_bytes": 2097152
      },
      {
        "index": 4,
        "name": "fibre.png",
        "width": 256,
        "height": 512,
        "encoded_bytes": 60487,
        "rgba_bytes": 524288
      },
      {
        "index": 5,
        "name": "fibre_n.png",
        "width": 256,
        "height": 512,
        "encoded_bytes": 51793,
        "rgba_bytes": 524288
      },
      {
        "index": 6,
        "name": "yarn.png",
        "width": 512,
        "height": 512,
        "encoded_bytes": 16138,
        "rgba_bytes": 1048576
      },
      {
        "index": 7,
        "name": "knit.png",
        "width": 1024,
        "height": 1024,
        "encoded_bytes": 2064406,
        "rgba_bytes": 4194304
      }
    ],
    "passed": true,
    "reasons": []
  },
  "validator": {
    "passed": true,
    "numErrors": 0,
    "numWarnings": 0,
    "numInfos": 0,
    "codes": {}
  },
  "threejs": {
    "meshCount": 13,
    "totalVertices": 162882,
    "totalTriangles": 188846,
    "animationCount": 2,
    "meshes": [
      {
        "name": "Body",
        "isSkinnedMesh": true,
        "vertices": 33155,
        "triangles": 63496,
        "morphTargets": 94,
        "bones": 89
      },
      {
        "name": "EyeLeft",
        "isSkinnedMesh": true,
        "vertices": 409,
        "triangles": 744,
        "morphTargets": 0,
        "bones": 89
      },
      {
        "name": "EyeRight",
        "isSkinnedMesh": true,
        "vertices": 409,
        "triangles": 744,
        "morphTargets": 0,
        "bones": 89
      },
      {
        "name": "CorneaLeft",
        "isSkinnedMesh": true,
        "vertices": 410,
        "triangles": 768,
        "morphTargets": 0,
        "bones": 89
      },
      {
        "name": "CorneaRight",
        "isSkinnedMesh": true,
        "vertices": 410,
        "triangles": 768,
        "morphTargets": 0,
        "bones": 89
      },
      {
        "name": "UpperTeethGums",
        "isSkinnedMesh": true,
        "vertices": 1636,
        "triangles": 2828,
        "morphTargets": 0,
        "bones": 89
      },
      {
        "name": "LowerTeethGums",
        "isSkinnedMesh": true,
        "vertices": 1644,
        "triangles": 2828,
        "morphTargets": 0,
        "bones": 89
      },
      {
        "name": "Tongue",
        "isSkinnedMesh": true,
        "vertices": 967,
        "triangles": 1824,
        "morphTargets": 1,
        "bones": 89
      },
      {
        "name": "Trousers",
        "isSkinnedMesh": true,
        "vertices": 4566,
        "triangles": 8612,
        "morphTargets": 83,
        "bones": 89
      },
      {
        "name": "Knit",
        "isSkinnedMesh": true,
        "vertices": 3532,
        "triangles": 6426,
        "morphTargets": 81,
        "bones": 89
      },
      {
        "name": "Hair",
        "isSkinnedMesh": true,
        "vertices": 105280,
        "triangles": 94576,
        "morphTargets": 0,
        "bones": 89
      },
      {
        "name": "Brows",
        "isSkinnedMesh": true,
        "vertices": 8280,
        "triangles": 4140,
        "morphTargets": 0,
        "bones": 89
      },
      {
        "name": "Lashes",
        "isSkinnedMesh": true,
        "vertices": 2184,
        "triangles": 1092,
        "morphTargets": 0,
        "bones": 89
      }
    ],
    "hasEnvelope": true
  },
  "reload": {
    "mode": "bidirectional_nearest_vertex",
    "blender_vertex_count": 162882,
    "threejs_vertex_count": 162882,
    "p50_mm": 0.0,
    "p99_mm": 7.450580596923828e-06,
    "peak_mm": 2.2351741790771484e-05,
    "passed": true,
    "reasons": []
  },
  "thrum_available": false,
  "godot_available": true
}
```

</details>

<details>
<summary>audit_godot_glb</summary>

[JSON](../../workspace/m0d-gnm-master/audit_godot_glb.json)

```json
{
  "animation_count": 2,
  "bone_count": 89,
  "bone_names": [
    "hips",
    "spine_1",
    "spine_2",
    "spine_3",
    "neck",
    "head",
    "left_eye",
    "right_eye",
    "jaw",
    "right_shoulder",
    "right_arm",
    "right_elbow",
    "right_hand",
    "right_hand_thumb_1",
    "right_hand_thumb_2",
    "right_hand_thumb_3",
    "right_hand_thumb_4",
    "right_hand_index_1",
    "right_hand_index_2",
    "right_hand_index_3",
    "right_hand_index_4",
    "right_hand_middle_1",
    "right_hand_middle_2",
    "right_hand_middle_3",
    "right_hand_middle_4",
    "right_hand_ring_1",
    "right_hand_ring_2",
    "right_hand_ring_3",
    "right_hand_ring_4",
    "right_hand_pinky_1",
    "right_hand_pinky_2",
    "right_hand_pinky_3",
    "right_hand_pinky_4",
    "right_elbow_twist_1",
    "right_elbow_twist_2",
    "right_elbow_twist_3",
    "right_arm_twist_1",
    "right_arm_twist_2",
    "right_arm_twist_3",
    "left_shoulder",
    "left_arm",
    "left_elbow",
    "left_hand",
    "left_hand_thumb_1",
    "left_hand_thumb_2",
    "left_hand_thumb_3",
    "left_hand_thumb_4",
    "left_hand_index_1",
    "left_hand_index_2",
    "left_hand_index_3",
    "left_hand_index_4",
    "left_hand_middle_1",
    "left_hand_middle_2",
    "left_hand_middle_3",
    "left_hand_middle_4",
    "left_hand_ring_1",
    "left_hand_ring_2",
    "left_hand_ring_3",
    "left_hand_ring_4",
    "left_hand_pinky_1",
    "left_hand_pinky_2",
    "left_hand_pinky_3",
    "left_hand_pinky_4",
    "left_elbow_twist_1",
    "left_elbow_twist_2",
    "left_elbow_twist_3",
    "left_arm_twist_1",
    "left_arm_twist_2",
    "left_arm_twist_3",
    "right_leg",
    "right_knee",
    "right_foot",
    "right_toe_base",
    "right_knee_twist_1",
    "right_knee_twist_2",
    "right_knee_twist_3",
    "right_leg_twist_1",
    "right_leg_twist_2",
    "right_leg_twist_3",
    "left_leg",
    "left_knee",
    "left_foot",
    "left_toe_base",
    "left_knee_twist_1",
    "left_knee_twist_2",
    "left_knee_twist_3",
    "left_leg_twist_1",
    "left_leg_twist_2",
    "left_leg_twist_3"
  ],
  "clips": [
    {
      "bone_max": [
        0.369098097085953,
        1.53186774253845,
        1.36426758766174
      ],
      "bone_min": [
        -0.378202140331268,
        0.0126821994781494,
        -0.352747350931168
      ],
      "duration_s": 7.0,
      "name": "Arrival",
      "non_finite_bones": 0,
      "non_finite_morphs": 0
    },
    {
      "bone_max": [
        0.326757550239563,
        1.5187976360321,
        0.43823453783989
      ],
      "bone_min": [
        -0.305610090494156,
        0.0126790404319763,
        -0.0738445222377777
      ],
      "duration_s": 2.70000004768372,
      "name": "Signal",
      "non_finite_bones": 0,
      "non_finite_morphs": 0
    }
  ],
  "godot_version": "4.8-stable (official)",
  "mesh_count": 13,
  "meshes": [
    {
      "aabb_max": [
        0.614069402217865,
        1.64040493965149,
        0.145724713802338
      ],
      "aabb_min": [
        -0.615764677524567,
        0.0,
        -0.14598274230957
      ],
      "blend_shapes": 94,
      "name": "Body",
      "node_class": "ImporterMeshInstance3D",
      "surfaces": 1
    },
    {
      "aabb_max": [
        0.0430234558880329,
        1.54369342327118,
        0.113958820700645
      ],
      "aabb_min": [
        0.0184236764907837,
        1.51954257488251,
        0.0983202531933784
      ],
      "blend_shapes": 0,
      "name": "EyeLeft",
      "node_class": "ImporterMeshInstance3D",
      "surfaces": 1
    },
    {
      "aabb_max": [
        -0.0180964414030313,
        1.54352998733521,
        0.114122629165649
      ],
      "aabb_min": [
        -0.0426961779594421,
        1.51937913894653,
        0.0984774529933929
      ],
      "blend_shapes": 0,
      "name": "EyeRight",
      "node_class": "ImporterMeshInstance3D",
      "surfaces": 1
    },
    {
      "aabb_max": [
        0.0431083030998707,
        1.54377675056458,
        0.115240953862667
      ],
      "aabb_min": [
        0.0183388348668814,
        1.51945924758911,
        0.0915828570723534
      ],
      "blend_shapes": 0,
      "name": "CorneaLeft",
      "node_class": "ImporterMeshInstance3D",
      "surfaces": 1
    },
    {
      "aabb_max": [
        -0.0180116016417742,
        1.5436133146286,
        0.115408219397068
      ],
      "aabb_min": [
        -0.0427810214459896,
        1.51929593086243,
        0.091750331223011
      ],
      "blend_shapes": 0,
      "name": "CorneaRight",
      "node_class": "ImporterMeshInstance3D",
      "surfaces": 1
    },
    {
      "aabb_max": [
        0.025208642706275,
        1.47746729850769,
        0.117658771574497
      ],
      "aabb_min": [
        -0.0253616739064455,
        1.46045708656311,
        0.0726608335971832
      ],
      "blend_shapes": 0,
      "name": "UpperTeethGums",
      "node_class": "ImporterMeshInstance3D",
      "surfaces": 1
    },
    {
      "aabb_max": [
        0.0306798182427883,
        1.45942449569702,
        0.113032825291157
      ],
      "aabb_min": [
        -0.0316243954002857,
        1.44595289230347,
        0.0744730830192566
      ],
      "blend_shapes": 0,
      "name": "LowerTeethGums",
      "node_class": "ImporterMeshInstance3D",
      "surfaces": 1
    },
    {
      "aabb_max": [
        0.0114002991467714,
        1.46560108661652,
        0.106204032897949
      ],
      "aabb_min": [
        -0.011336101219058,
        1.45378375053406,
        0.0697411894798279
      ],
      "blend_shapes": 1,
      "name": "Tongue",
      "node_class": "ImporterMeshInstance3D",
      "surfaces": 1
    },
    {
      "aabb_max": [
        0.225721195340157,
        0.981972336769104,
        0.126354858279228
      ],
      "aabb_min": [
        -0.227139815688133,
        0.104050315916538,
        -0.152247861027718
      ],
      "blend_shapes": 83,
      "name": "Trousers",
      "node_class": "ImporterMeshInstance3D",
      "surfaces": 1
    },
    {
      "aabb_max": [
        0.248510926961899,
        1.39533925056458,
        0.138262197375298
      ],
      "aabb_min": [
        -0.250345051288605,
        0.921649932861328,
        -0.120496407151222
      ],
      "blend_shapes": 81,
      "name": "Knit",
      "node_class": "ImporterMeshInstance3D",
      "surfaces": 1
    },
    {
      "aabb_max": [
        0.111276842653751,
        1.68462491035461,
        0.145296096801758
      ],
      "aabb_min": [
        -0.115819044411182,
        1.44983625411987,
        -0.092410072684288
      ],
      "blend_shapes": 0,
      "name": "Hair",
      "node_class": "ImporterMeshInstance3D",
      "surfaces": 1
    },
    {
      "aabb_max": [
        0.0552310161292553,
        1.55458629131317,
        0.125557333230972
      ],
      "aabb_min": [
        -0.055302407592535,
        1.53796422481537,
        0.101030834019184
      ],
      "blend_shapes": 0,
      "name": "Brows",
      "node_class": "ImporterMeshInstance3D",
      "surfaces": 1
    },
    {
      "aabb_max": [
        0.0450208261609077,
        1.5398371219635,
        0.126435250043869
      ],
      "aabb_min": [
        -0.0452714487910271,
        1.52948939800262,
        0.112521044909954
      ],
      "blend_shapes": 0,
      "name": "Lashes",
      "node_class": "ImporterMeshInstance3D",
      "surfaces": 1
    }
  ],
  "passed": true,
  "reasons": [],
  "skeleton_count": 1,
  "tier1b_custom_aabb_applied": 13,
  "tier1b_missing_meshes": [],
  "asset_sha256": "8596e0df541e3bcc4f4e9058c6277bdbe829ca1c36d116ca3b19a83706692a0d"
}
```

</details>

<details>
<summary>deformation</summary>

[JSON](../../workspace/m0d-gnm-master/deformation.json)

```json
{
  "passed": true,
  "clips": {
    "Arrival": {
      "post_corrective": {
        "lower_teeth_peak_mm": 0.00021202110304474083,
        "frames": 421,
        "calls": 5894,
        "failed": 0,
        "inverted_triangles": 0,
        "hits": {
          "garment_skin": 0,
          "garment_self": 0,
          "hair_skin": 0,
          "strict": 0
        },
        "max_volume_loss_percent": 1.6259756915292023,
        "regions": {
          "body": {
            "triangles": 24169610,
            "max_stretch": 2.07256418873205,
            "min_stretch": 0.3528052328368461,
            "min_area_ratio": 0.3544848552351452,
            "min_normal_dot": 0.34906500535416823
          },
          "facial": {
            "triangles": 55334556,
            "max_stretch": 1.589254936286661,
            "min_stretch": 0.6257975894121628,
            "min_area_ratio": 0.6278908667690195,
            "min_normal_dot": 0.3662484559970153
          }
        },
        "passed": true
      },
      "evaluated_runtime": {
        "lower_teeth_peak_mm": 0.0002078567194454945,
        "frames": 421,
        "calls": 5894,
        "failed": 0,
        "inverted_triangles": 0,
        "hits": {
          "garment_skin": 0,
          "garment_self": 0,
          "hair_skin": 0,
          "strict": 0
        },
        "max_volume_loss_percent": 1.6259633949149421,
        "regions": {
          "body": {
            "triangles": 24169610,
            "max_stretch": 2.0725655082759715,
            "min_stretch": 0.352823223583109,
            "min_area_ratio": 0.3545171430765393,
            "min_normal_dot": 0.34908353719497914
          },
          "facial": {
            "triangles": 55334556,
            "max_stretch": 1.5890358700468898,
            "min_stretch": 0.6258382911701775,
            "min_area_ratio": 0.6279206642133776,
            "min_normal_dot": 0.36624263280197045
          }
        },
        "passed": true
      }
    },
    "Signal": {
      "post_corrective": {
        "lower_teeth_peak_mm": 0.00018030879664211134,
        "frames": 163,
        "calls": 2282,
        "failed": 0,
        "inverted_triangles": 0,
        "hits": {
          "garment_skin": 0,
          "garment_self": 0,
          "hair_skin": 0,
          "strict": 0
        },
        "max_volume_loss_percent": 0.5918732137692673,
        "regions": {
          "body": {
            "triangles": 9357830,
            "max_stretch": 1.910282133100089,
            "min_stretch": 0.45218868544240687,
            "min_area_ratio": 0.4550606793508368,
            "min_normal_dot": 0.6769080806922927
          },
          "facial": {
            "triangles": 21424068,
            "max_stretch": 1.247733335086548,
            "min_stretch": 0.8080200112673719,
            "min_area_ratio": 0.8095989347476102,
            "min_normal_dot": 0.9897301609991729
          }
        },
        "passed": true
      },
      "evaluated_runtime": {
        "lower_teeth_peak_mm": 0.00012233204341202452,
        "frames": 163,
        "calls": 2282,
        "failed": 0,
        "inverted_triangles": 0,
        "hits": {
          "garment_skin": 0,
          "garment_self": 0,
          "hair_skin": 0,
          "strict": 0
        },
        "max_volume_loss_percent": 0.5918806374207608,
        "regions": {
          "body": {
            "triangles": 9357830,
            "max_stretch": 1.9102856576991505,
            "min_stretch": 0.4521872474649446,
            "min_area_ratio": 0.45505984634854646,
            "min_normal_dot": 0.6769349637947747
          },
          "facial": {
            "triangles": 21424068,
            "max_stretch": 1.2477490811912364,
            "min_stretch": 0.808016712408338,
            "min_area_ratio": 0.8096002881075604,
            "min_normal_dot": 0.9897296514523523
          }
        },
        "passed": true
      }
    }
  },
  "seated": {
    "bind_m3": 0.05116215987117578,
    "lbs_loss_percent": 1.4219861102416798,
    "corrected_loss_percent": 1.015353411303177,
    "runtime_loss_percent": 1.0153565765420702
  },
  "files": {
    "blend": "e3164f938e4af97e8e3c3e0f21e0e497d283365bfd270840aeaeb570bcfc9ac7",
    "glb": "8596e0df541e3bcc4f4e9058c6277bdbe829ca1c36d116ca3b19a83706692a0d"
  },
  "raw_sha256": "9dae77debee37fd42c88cb36a97f7b465abae485ff464eb5470cea806c032365"
}
```

</details>
