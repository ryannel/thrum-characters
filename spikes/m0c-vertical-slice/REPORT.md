# Mara · M0-C vertical slice

**All four checks passed.** [Blender master](../../workspace/m0c-vertical-slice/mara_master.blend) · [Runtime GLB](../../workspace/m0c-vertical-slice/mara_m0c.glb) · [Godot bounds](../../workspace/m0c-vertical-slice/custom_aabb.json) · [Clay sheet](../../workspace/m0c-vertical-slice/clay.png) · [Dressed sheet](../../workspace/m0c-vertical-slice/dressed.png)

| Check | Result |
| --- | --- |
| Blender master | Pass. No embedded text, nonpositive scales or multisegment deform bones. |
| GLB and Blender–Three.js reload | Pass. 0 errors, 0 warnings. p99 **0.00039452917262535473 mm**, peak **0.0007187493660142548 mm**. One informational notice for the 3072² suit map. |
| Godot 4.8 | Pass. One skeleton, 78 bones, both clips finite, bounds applied to 11 of 11 meshes. |
| Deformation | Pass. 26,864 regional checks on 584 samples in each of two stages. Zero inversions, garment–skin hits, garment self-intersections, hair–skin hits or strict anatomical crossings. |

## Build and playback

The [M0-B study](../m0-anatomy/REPORT.md) and its Mara GLB supplied the [locked](../../assets/contract/m0c_schema.json) ICT Light head (MIT), SOMA-X body (Apache 2.0) and 24 mm single-shell Studio eyes (CC0). [Inputs](../../workspace/m0c-vertical-slice/inputs.json) · [Notices](../../workspace/m0c-vertical-slice/NOTICE.txt)

- **Body.** Seven welded bands of 64 quads replace the temporary collar. The [closed cage](../../workspace/m0c-vertical-slice/cage.json) has 26,458 vertices, 52,912 edges and 26,456 quads, giving χ = 2. The [single UV set](../../workspace/m0c-vertical-slice/atlas.json) stays in [0, 1]² with 35 charts, zero transverse neck breaks, overlaps, flips or extra tiles.
- **Rig.** Switch the action on `Deform` in Blender. Both actions use the same 78 single-segment joints directly. Independent joint sweeps drive 72 editable pose-space shapes for volume and shoulder relief. Neither animation trained the [correctives](../../workspace/m0c-vertical-slice/pose_samples.json). At seated frame 0, signed volume loss fell from 2.173% with linear skinning alone to **0.928%** after export. Maximum loss in Arrival was 1.176%. M0-B's 8.87% used a different take and cage.
- **Layers.** A separate skinned training suit follows the intact body with shared weights and correctives. The head carries 1,571 curl and hairline cards plus a cap with [32-bit canonical pins](../../workspace/m0c-vertical-slice/hair_roots.npz). All 11 GLB meshes are scene roots with explicit MikkTSpace tangents and at most four influences.
- **Motion.** Arrival (0–420) rises, walks, silently mouths “Let me out” and smiles. Signal (0–162) replaces the action on the reopened rig with a weight shift, turn and asymmetric arm cue. The chair is a staging prop outside the GLB.

## Inspection

I reviewed both Cycles sheets after reopening the files. The light sweep shows a continuous neck and subtle shoulder relief. The suit stays clear through the seated, rising and stride views. The elevated rear view shows some cap between curls. Skin pigmentation is procedural. The clay full-body views retain the suit in grey.

[Deformation replay](deformation.py) used the default region limits, joint-transported normals and every triangle at every 60 Hz key in the master and reimported GLB. The garment test counted raw triangle overlaps. Anatomy used M0-B’s strict transversal test. [Animated point comparison](../../workspace/m0c-vertical-slice/readback.json) peaked at 0.003037 mm with zero split separation. These results cover Mara and these two motions.

Run `sh spikes/m0c-vertical-slice/run.sh` from the repository root for offline replay. [File hashes](../../workspace/m0c-vertical-slice/verified_files.json)

```python
import thrum_pipeline.verify
thrum_pipeline.verify.audit_blend_file("workspace/m0c-vertical-slice/mara_master.blend")
thrum_pipeline.verify.audit_glb("workspace/m0c-vertical-slice/mara_m0c.glb", check_blender_three_reload=True, bounds_out_path="workspace/m0c-vertical-slice/custom_aabb.json")
thrum_pipeline.verify.audit_godot_glb("workspace/m0c-vertical-slice/mara_m0c.glb", bounds_path="workspace/m0c-vertical-slice/custom_aabb.json")
```

## Exact verification outputs

The first three sections contain the full return values. The fourth contains the exact reduction across both stages. The [compressed JSON Lines file](../../workspace/m0c-vertical-slice/deformation.jsonl.gz) retains every individual gate result with frame, part, triangle count, contact counts and dense comparison.

<details>
<summary>audit_blend_file</summary>

[Raw JSON](../../workspace/m0c-vertical-slice/audit_blend_file.json)

```json
{
  "file": "workspace/m0c-vertical-slice/mara_master.blend",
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

[Raw JSON](../../workspace/m0c-vertical-slice/audit_glb.json)

```json
{
  "file": "workspace/m0c-vertical-slice/mara_m0c.glb",
  "passed": true,
  "reasons": [],
  "structure": {"file": "workspace/m0c-vertical-slice/mara_m0c.glb", "sha256": "4fd6c69d3f2b0a1552b7099575b79d146b217d39b05a7e91b4d94e0e52226083", "file_size_mb": 49.8359, "draw_calls": 11, "total_vertices": 116123, "total_triangles": 143960, "max_morph_targets_per_primitive": 226, "estimated_morph_mb": 151.93, "image_count": 7, "estimated_texture_rgba_mb": 135.0, "skin_joint_counts": [78], "animation_count": 2, "uv_violations": [], "skin_violations": [], "meshes": [{"mesh": "Body", "primitive": 0, "vertices": 28078, "triangles": 52912, "morph_targets": 226, "skinned": true}, {"mesh": "UpperGums", "primitive": 0, "vertices": 938, "triangles": 1620, "morph_targets": 0, "skinned": true}, {"mesh": "LowerGums", "primitive": 0, "vertices": 985, "triangles": 1700, "morph_targets": 0, "skinned": true}, {"mesh": "Tongue", "primitive": 0, "vertices": 481, "triangles": 866, "morph_targets": 11, "skinned": true}, {"mesh": "OralFloor", "primitive": 0, "vertices": 1049, "triangles": 1766, "morph_targets": 42, "skinned": true}, {"mesh": "UpperTeeth", "primitive": 0, "vertices": 2718, "triangles": 4352, "morph_targets": 0, "skinned": true}, {"mesh": "LowerTeeth", "primitive": 0, "vertices": 2640, "triangles": 4344, "morph_targets": 0, "skinned": true}, {"mesh": "EyeLeft", "primitive": 0, "vertices": 585, "triangles": 1088, "morph_targets": 0, "skinned": true}, {"mesh": "EyeRight", "primitive": 0, "vertices": 585, "triangles": 1088, "morph_targets": 0, "skinned": true}, {"mesh": "Garment", "primitive": 0, "vertices": 2336, "triangles": 4140, "morph_targets": 104, "skinned": true}, {"mesh": "Hair", "primitive": 0, "vertices": 75728, "triangles": 70084, "morph_targets": 0, "skinned": true}], "images": [{"index": 0, "name": "skin.png", "width": 4096, "height": 4096, "encoded_bytes": 680959, "rgba_bytes": 67108864}, {"index": 1, "name": "grain.png", "width": 2048, "height": 2048, "encoded_bytes": 7675867, "rgba_bytes": 16777216}, {"index": 2, "name": "eyes.png", "width": 1024, "height": 512, "encoded_bytes": 58780, "rgba_bytes": 2097152}, {"index": 3, "name": "fibre.png", "width": 256, "height": 512, "encoded_bytes": 63053, "rgba_bytes": 524288}, {"index": 4, "name": "fibre_n.png", "width": 256, "height": 512, "encoded_bytes": 51793, "rgba_bytes": 524288}, {"index": 5, "name": "suit.png", "width": 3072, "height": 3072, "encoded_bytes": 308629, "rgba_bytes": 37748736}, {"index": 6, "name": "knit.png", "width": 2048, "height": 2048, "encoded_bytes": 9811834, "rgba_bytes": 16777216}], "passed": true, "reasons": []},
  "validator": {"passed": true, "numErrors": 0, "numWarnings": 0, "numInfos": 1, "codes": {"IMAGE_NPOT_DIMENSIONS": {"count": 1, "message": "Image has non-power-of-two dimensions: 3072x3072.", "pointer": "/images/5"}}},
  "threejs": {"meshCount": 11, "totalVertices": 116123, "totalTriangles": 143960, "animationCount": 2, "meshes": [{"name": "Body", "isSkinnedMesh": true, "vertices": 28078, "triangles": 52912, "morphTargets": 226, "bones": 78}, {"name": "UpperGums", "isSkinnedMesh": true, "vertices": 938, "triangles": 1620, "morphTargets": 0, "bones": 78}, {"name": "LowerGums", "isSkinnedMesh": true, "vertices": 985, "triangles": 1700, "morphTargets": 0, "bones": 78}, {"name": "Tongue", "isSkinnedMesh": true, "vertices": 481, "triangles": 866, "morphTargets": 11, "bones": 78}, {"name": "OralFloor", "isSkinnedMesh": true, "vertices": 1049, "triangles": 1766, "morphTargets": 42, "bones": 78}, {"name": "UpperTeeth", "isSkinnedMesh": true, "vertices": 2718, "triangles": 4352, "morphTargets": 0, "bones": 78}, {"name": "LowerTeeth", "isSkinnedMesh": true, "vertices": 2640, "triangles": 4344, "morphTargets": 0, "bones": 78}, {"name": "EyeLeft", "isSkinnedMesh": true, "vertices": 585, "triangles": 1088, "morphTargets": 0, "bones": 78}, {"name": "EyeRight", "isSkinnedMesh": true, "vertices": 585, "triangles": 1088, "morphTargets": 0, "bones": 78}, {"name": "Garment", "isSkinnedMesh": true, "vertices": 2336, "triangles": 4140, "morphTargets": 104, "bones": 78}, {"name": "Hair", "isSkinnedMesh": true, "vertices": 75728, "triangles": 70084, "morphTargets": 0, "bones": 78}], "hasEnvelope": true},
  "reload": {"mode": "bidirectional_nearest_vertex", "blender_vertex_count": 116123, "threejs_vertex_count": 116123, "p50_mm": 0.0003660844122057974, "p99_mm": 0.00039452917262535473, "peak_mm": 0.0007187493660142548, "passed": true, "reasons": []},
  "thrum_available": false,
  "godot_available": true
}
```

</details>

<details>
<summary>audit_godot_glb</summary>

[Raw JSON](../../workspace/m0c-vertical-slice/audit_godot_glb.json)

```json
{
  "animation_count": 2,
  "bone_count": 78,
  "bone_names": ["Hips", "Spine", "Spine1", "Spine2", "Neck", "Head", "Jaw", "Tongue.01", "Tongue.02", "Tongue.03", "Tongue.04", "Tongue.05", "Gaze.L", "Gaze.R", "LeftShoulder", "LeftArm", "LeftForeArm", "LeftHand", "LeftHandThumb1", "LeftHandThumb2", "LeftHandThumb3", "LeftHandIndex1", "LeftHandIndex2", "LeftHandIndex3", "LeftHandMiddle1", "LeftHandMiddle2", "LeftHandMiddle3", "LeftHandRing1", "LeftHandRing2", "LeftHandRing3", "LeftHandPinky1", "LeftHandPinky2", "LeftHandPinky3", "LeftForeArmBend", "LeftForeArmTwist1", "LeftForeArmTwist2", "LeftArmBend", "LeftArmTwist", "RightShoulder", "RightArm", "RightForeArm", "RightHand", "RightHandThumb1", "RightHandThumb2", "RightHandThumb3", "RightHandIndex1", "RightHandIndex2", "RightHandIndex3", "RightHandMiddle1", "RightHandMiddle2", "RightHandMiddle3", "RightHandRing1", "RightHandRing2", "RightHandRing3", "RightHandPinky1", "RightHandPinky2", "RightHandPinky3", "RightForeArmBend", "RightForeArmTwist1", "RightForeArmTwist2", "RightArmBend", "RightArmTwist", "LeftUpLeg", "LeftLeg", "LeftFoot", "LeftToeBase", "LeftLegBend", "LeftLegTwist", "LeftUpLegBend", "LeftUpLegTwist", "RightUpLeg", "RightLeg", "RightFoot", "RightToeBase", "RightLegBend", "RightLegTwist", "RightUpLegBend", "RightUpLegTwist"],
  "clips": [{"bone_max": [0.366568714380264, 1.53972971439362, 1.3269602060318], "bone_min": [-0.372351348400116, 0.0200203023850918, -0.377185791730881], "duration_s": 7.0, "name": "Arrival", "non_finite_bones": 0, "non_finite_morphs": 0}, {"bone_max": [0.311523616313934, 1.52605640888214, 0.426895320415497], "bone_min": [-0.313954591751099, 0.0200177580118179, -0.0849237143993378], "duration_s": 2.70000004768372, "name": "Signal", "non_finite_bones": 0, "non_finite_morphs": 0}],
  "godot_version": "4.8-stable (official)",
  "mesh_count": 11,
  "meshes": [{"aabb_max": [0.572171151638031, 1.64040541648865, 0.211963057518005], "aabb_min": [-0.572171151638031, 5.15878809892456e-07, -0.165846168994904], "blend_shapes": 226, "name": "Body", "node_class": "ImporterMeshInstance3D", "surfaces": 1}, {"aabb_max": [0.0349999032914639, 1.48588144779205, 0.129721909761429], "aabb_min": [-0.0348904468119144, 1.46435749530792, 0.0728549808263779], "blend_shapes": 0, "name": "UpperGums", "node_class": "ImporterMeshInstance3D", "surfaces": 1}, {"aabb_max": [0.032788559794426, 1.46097493171692, 0.126719623804092], "aabb_min": [-0.0327894985675812, 1.43710684776306, 0.0696825683116913], "blend_shapes": 0, "name": "LowerGums", "node_class": "ImporterMeshInstance3D", "surfaces": 1}, {"aabb_max": [0.0197364315390587, 1.46406841278076, 0.121317923069], "aabb_min": [-0.0197162628173828, 1.4431449174881, 0.0567127801477909], "blend_shapes": 11, "name": "Tongue", "node_class": "ImporterMeshInstance3D", "surfaces": 1}, {"aabb_max": [0.0333932787179947, 1.48588144779205, 0.117813855409622], "aabb_min": [-0.0332738906145096, 1.43931710720062, 0.0327719300985336], "blend_shapes": 42, "name": "OralFloor", "node_class": "ImporterMeshInstance3D", "surfaces": 1}, {"aabb_max": [0.0322742536664009, 1.48716592788696, 0.129877924919128], "aabb_min": [-0.0322045907378197, 1.45846116542816, 0.0738265663385391], "blend_shapes": 0, "name": "UpperTeeth", "node_class": "ImporterMeshInstance3D", "surfaces": 1}, {"aabb_max": [0.0301504135131836, 1.46321070194244, 0.127734825015068], "aabb_min": [-0.0301200971007347, 1.43346571922302, 0.0753863528370857], "blend_shapes": 0, "name": "LowerTeeth", "node_class": "ImporterMeshInstance3D", "surfaces": 1}, {"aabb_max": [0.0436610467731953, 1.54087626934052, 0.117936819791794], "aabb_min": [0.0196853876113892, 1.51687633991241, 0.0940632075071335], "blend_shapes": 0, "name": "EyeLeft", "node_class": "ImporterMeshInstance3D", "surfaces": 1}, {"aabb_max": [-0.0196853876113892, 1.54112374782562, 0.117936789989471], "aabb_min": [-0.0436610467731953, 1.51712369918823, 0.0940631777048111], "blend_shapes": 0, "name": "EyeRight", "node_class": "ImporterMeshInstance3D", "surfaces": 1}, {"aabb_max": [0.275336563587189, 1.36604273319244, 0.152897447347641], "aabb_min": [-0.275336563587189, 0.597166419029236, -0.169374197721481], "blend_shapes": 104, "name": "Garment", "node_class": "ImporterMeshInstance3D", "surfaces": 1}, {"aabb_max": [0.112792171537876, 1.6800708770752, 0.138956114649773], "aabb_min": [-0.114853762090206, 1.4495130777359, -0.0982565730810165], "blend_shapes": 0, "name": "Hair", "node_class": "ImporterMeshInstance3D", "surfaces": 1}],
  "passed": true,
  "reasons": [],
  "skeleton_count": 1,
  "tier1b_custom_aabb_applied": 11,
  "tier1b_missing_meshes": [],
  "asset_sha256": "4fd6c69d3f2b0a1552b7099575b79d146b217d39b05a7e91b4d94e0e52226083"
}
```

</details>

<details>
<summary>evaluate_deformation_gate · all samples</summary>

[Raw JSON](../../workspace/m0c-vertical-slice/deformation.json)

```json
{
  "passed": true,
  "clips": {"Arrival": {"post_corrective": {"frames": 421, "calls": 9683, "failed": 0, "inverted_triangles": 0, "hits": {"garment_skin": 0, "garment_self": 0, "hair_skin": 0, "strict": 0}, "max_volume_loss_percent": 1.1755315529689447, "regions": {"body": {"triangles": 12848920, "max_stretch": 1.6038587036658143, "min_stretch": 0.3792756658175429, "min_area_ratio": 0.38187334043893856, "min_normal_dot": 0.8433405146393974}, "facial": {"triangles": 47758240, "max_stretch": 1.7822283748328807, "min_stretch": 0.3780622813718318, "min_area_ratio": 0.27579913257282274, "min_normal_dot": 0.041829764609382904}}, "passed": true}, "evaluated_runtime": {"frames": 421, "calls": 9683, "failed": 0, "inverted_triangles": 0, "hits": {"garment_skin": 0, "garment_self": 0, "hair_skin": 0, "strict": 0}, "max_volume_loss_percent": 1.1755899263081848, "regions": {"body": {"triangles": 12848920, "max_stretch": 1.603869409797006, "min_stretch": 0.3792793461776487, "min_area_ratio": 0.3818924583446447, "min_normal_dot": 0.8433404471725681}, "facial": {"triangles": 47758240, "max_stretch": 1.778851336043886, "min_stretch": 0.37769367148848526, "min_area_ratio": 0.27600896863334384, "min_normal_dot": 0.04218223055814062}}, "passed": true}}, "Signal": {"post_corrective": {"frames": 163, "calls": 3749, "failed": 0, "inverted_triangles": 0, "hits": {"garment_skin": 0, "garment_self": 0, "hair_skin": 0, "strict": 0}, "max_volume_loss_percent": 0.41784364291956866, "regions": {"body": {"triangles": 4974760, "max_stretch": 1.7008602743353416, "min_stretch": 0.45020526711084896, "min_area_ratio": 0.45635941470697133, "min_normal_dot": 0.8492886702579525}, "facial": {"triangles": 18490720, "max_stretch": 1.7704742278202044, "min_stretch": 0.3807657802158234, "min_area_ratio": 0.27522064642162697, "min_normal_dot": 0.07688191900324193}}, "passed": true}, "evaluated_runtime": {"frames": 163, "calls": 3749, "failed": 0, "inverted_triangles": 0, "hits": {"garment_skin": 0, "garment_self": 0, "hair_skin": 0, "strict": 0}, "max_volume_loss_percent": 0.41788664102737627, "regions": {"body": {"triangles": 4974760, "max_stretch": 1.7008619807195795, "min_stretch": 0.45021521373831164, "min_area_ratio": 0.4563697663104293, "min_normal_dot": 0.8492857641033791}, "facial": {"triangles": 18490720, "max_stretch": 1.7706143601440532, "min_stretch": 0.3808855123586534, "min_area_ratio": 0.2751921662409903, "min_normal_dot": 0.07807108559671327}}, "passed": true}}},
  "seated": {"bind_m3": 0.05512806030239348, "lbs_loss_percent": 2.1729153328219453, "corrected_loss_percent": 0.9277744097832996, "runtime_loss_percent": 0.9278397073529732},
  "raw_sha256": "1d3a966b4431068c9ee5209cc7140de42fe049a8de44df530726e8cdf115f19b"
}
```

</details>
