extends SceneTree

# Headless Godot 4.8 Tier 1a (stock) + Tier 1b (custom_aabb) GLB audit script.
# Invoked by thrum_pipeline/verify/godot_audit.py via:
#   Godot --headless --script godot_inspect.gd -- <glb_path> <out_json> [bounds_json]

func _initialize() -> void:
    call_deferred("_run")


func _is_finite_vec3(v: Vector3) -> bool:
    return not (is_nan(v.x) or is_nan(v.y) or is_nan(v.z) or is_inf(v.x) or is_inf(v.y) or is_inf(v.z))


func _run() -> void:
    var args := OS.get_cmdline_user_args()
    if args.size() < 2:
        printerr("Usage: -- <glb_path> <out_json> [bounds_json]")
        quit(2)
        return

    var glb_path := args[0]
    var out_path := args[1]
    var bounds_path := args[2] if args.size() >= 3 else ""

    var doc := GLTFDocument.new()
    var state := GLTFState.new()
    var err := doc.append_from_file(glb_path, state)
    if err != OK:
        _write_json(out_path, {
            "passed": false,
            "error": "GLTFDocument.append_from_file failed: " + error_string(err),
        })
        quit(1)
        return

    var scene := doc.generate_scene(state, 60.0, false, false)
    if scene == null:
        _write_json(out_path, {
            "passed": false,
            "error": "GLTFDocument.generate_scene returned null",
        })
        quit(1)
        return

    root.add_child(scene)
    await process_frame

    var reasons: Array = []
    var meshes_info: Array = []
    var mesh_map := {}
    var mesh_nodes := scene.find_children("*", "MeshInstance3D", true, false)
    mesh_nodes.append_array(scene.find_children("*", "ImporterMeshInstance3D", true, false))
    for node in mesh_nodes:
        var bs_count := 0
        var surf_count := 0
        var aabb := AABB()
        if node is MeshInstance3D:
            var m: MeshInstance3D = node
            bs_count = m.get_blend_shape_count()
            surf_count = m.mesh.get_surface_count() if m.mesh != null else 0
            aabb = m.get_aabb()
        elif node is ImporterMeshInstance3D:
            var im: ImporterMeshInstance3D = node
            if im.mesh != null:
                bs_count = im.mesh.get_blend_shape_count()
                surf_count = im.mesh.get_surface_count()
                var arr_mesh := im.mesh.get_mesh()
                if arr_mesh != null:
                    aabb = arr_mesh.get_aabb()
        mesh_map[node.name] = node
        meshes_info.append({
            "name": node.name,
            "node_class": node.get_class(),
            "surfaces": surf_count,
            "blend_shapes": bs_count,
            "aabb_min": [aabb.position.x, aabb.position.y, aabb.position.z],
            "aabb_max": [aabb.end.x, aabb.end.y, aabb.end.z],
        })

    var skeletons := scene.find_children("*", "Skeleton3D", true, false)
    var skel: Skeleton3D = skeletons[0] if skeletons.size() > 0 else null
    var bone_names: Array = []
    if skel != null:
        for i in skel.get_bone_count():
            bone_names.append(skel.get_bone_name(i))

    var players := scene.find_children("*", "AnimationPlayer", true, false)
    var player: AnimationPlayer = players[0] if players.size() > 0 else null
    var clip_reports: Array = []
    if player != null:
        for anim_name in player.get_animation_list():
            var anim := player.get_animation(anim_name)
            var dur := anim.length
            var samples := [0.0, dur * 0.5, dur]
            var non_finite_bones := 0
            var non_finite_morphs := 0
            var bone_span_min := Vector3(INF, INF, INF)
            var bone_span_max := Vector3(-INF, -INF, -INF)
            player.play(anim_name)
            for t in samples:
                player.seek(t, true)
                await process_frame
                if skel != null:
                    for b in skel.get_bone_count():
                        var p := skel.global_transform * skel.get_bone_global_pose(b).origin
                        if not _is_finite_vec3(p):
                            non_finite_bones += 1
                        else:
                            bone_span_min = bone_span_min.min(p)
                            bone_span_max = bone_span_max.max(p)
                for m_name in mesh_map:
                    var mn = mesh_map[m_name]
                    if mn is MeshInstance3D:
                        var mi: MeshInstance3D = mn
                        for bs in mi.get_blend_shape_count():
                            var w: float = mi.get_blend_shape_value(bs)
                            if is_nan(w) or is_inf(w):
                                non_finite_morphs += 1
            player.stop()
            if non_finite_bones > 0:
                reasons.append("Clip '%s' produced %d non-finite bone poses" % [anim_name, non_finite_bones])
            if non_finite_morphs > 0:
                reasons.append("Clip '%s' produced %d non-finite blend shape weights" % [anim_name, non_finite_morphs])
            clip_reports.append({
                "name": anim_name,
                "duration_s": dur,
                "non_finite_bones": non_finite_bones,
                "non_finite_morphs": non_finite_morphs,
                "bone_min": [bone_span_min.x, bone_span_min.y, bone_span_min.z] if skel != null else [],
                "bone_max": [bone_span_max.x, bone_span_max.y, bone_span_max.z] if skel != null else [],
            })

    # Optional Tier 1b custom_aabb installation check.
    var tier1b_applied := 0
    var tier1b_missing: Array = []
    if bounds_path != "" and FileAccess.file_exists(bounds_path):
        var parsed = JSON.parse_string(FileAccess.get_file_as_string(bounds_path))
        if typeof(parsed) == TYPE_DICTIONARY and parsed.has("bounds"):
            var bdict: Dictionary = parsed["bounds"]
            for m_name in bdict:
                if not mesh_map.has(m_name):
                    tier1b_missing.append(m_name)
                    continue
                var entry: Dictionary = bdict[m_name]
                var lo: Array = entry["min"]
                var hi: Array = entry["max"]
                var origin := Vector3(lo[0], lo[1], lo[2])
                var size := Vector3(hi[0], hi[1], hi[2]) - origin
                if size.x <= 0.0 or size.y <= 0.0 or size.z <= 0.0:
                    reasons.append("Non-positive custom_aabb size on '%s'" % m_name)
                    continue
                var mn = mesh_map[m_name]
                if mn is MeshInstance3D:
                    mn.custom_aabb = AABB(origin, size)
                tier1b_applied += 1
            if tier1b_missing.size() > 0:
                reasons.append("custom_aabb referenced missing meshes: " + str(tier1b_missing))

    var result := {
        "godot_version": Engine.get_version_info()["string"],
        "passed": reasons.size() == 0,
        "reasons": reasons,
        "mesh_count": meshes_info.size(),
        "meshes": meshes_info,
        "skeleton_count": skeletons.size(),
        "bone_count": bone_names.size(),
        "bone_names": bone_names,
        "animation_count": clip_reports.size(),
        "clips": clip_reports,
        "tier1b_custom_aabb_applied": tier1b_applied,
        "tier1b_missing_meshes": tier1b_missing,
    }
    _write_json(out_path, result)
    scene.free()
    quit(0 if result["passed"] else 1)


func _write_json(path: String, data: Dictionary) -> void:
    var f := FileAccess.open(path, FileAccess.WRITE)
    if f != null:
        f.store_string(JSON.stringify(data, "  ") + "\n")
        f.close()
