extends SceneTree

var player: AnimationPlayer
var skeleton: Skeleton3D
var body: MeshInstance3D
var locks: MeshInstance3D
var result: Dictionary = {}
var out: String
var camera: Camera3D
var key: DirectionalLight3D
var environment: Environment
var bounds := {}


func install(model: Node, active: bool) -> void:
    for node in model.find_children("*", "MeshInstance3D", true, false):
        if not bounds.has(node.name):
            continue
        if not active:
            node.custom_aabb = AABB()
            continue
        var lo: Array = bounds[node.name]["min"]
        var hi: Array = bounds[node.name]["max"]
        var origin := Vector3(lo[0],lo[1],lo[2])
        node.custom_aabb = AABB(origin,Vector3(hi[0],hi[1],hi[2])-origin)


func _initialize() -> void:
    call_deferred("run")


func imported(file: String, bake: float, strip: bool) -> Node:
    var doc := GLTFDocument.new()
    var state := GLTFState.new()
    var err := doc.append_from_file(file, state)
    if err != OK:
        printerr("GLB import failed ", error_string(err))
        return null
    return doc.generate_scene(state, bake, false, strip)


func weights(mesh: MeshInstance3D) -> Dictionary:
    var data := {}
    for i in mesh.get_blend_shape_count():
        data[mesh.mesh.get_blend_shape_name(i)] = mesh.get_blend_shape_value(i)
    return data


func bone(label: String) -> Vector3:
    var idx := skeleton.find_bone(label)
    return skeleton.global_transform * skeleton.get_bone_global_pose(idx).origin


func solid(p: Vector3, size: Vector3, tint: Color) -> void:
    var obj := MeshInstance3D.new()
    obj.mesh = BoxMesh.new()
    obj.mesh.size = size
    var mat := StandardMaterial3D.new()
    mat.albedo_color = tint
    mat.roughness = 0.7
    obj.material_override = mat
    obj.position = p
    root.add_child(obj)


func setup_stage(seat: Array, pilot: bool) -> void:
    var env := Environment.new()
    environment = env
    env.background_mode = Environment.BG_COLOR
    env.background_color = Color("424e56")
    env.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
    env.ambient_light_color = Color("fcfaff")
    env.ambient_light_energy = 0.54 if pilot else 0.36
    env.tonemap_mode = Environment.TONE_MAPPER_ACES if pilot else Environment.TONE_MAPPER_LINEAR
    var world := WorldEnvironment.new()
    world.environment = env
    root.add_child(world)
    camera = Camera3D.new()
    camera.fov = 33.0
    camera.near = 0.02
    camera.far = 32.0
    root.add_child(camera)
    camera.make_current()
    key = DirectionalLight3D.new()
    key.shadow_enabled = true
    key.directional_shadow_max_distance = 5.0
    key.light_color = Color("ffefe2")
    key.light_energy = 2.45 if pilot else 2.4/PI
    root.add_child(key)
    var rim := DirectionalLight3D.new()
    rim.light_color = Color("c9dfff")
    rim.light_energy = 1.4 if pilot else 2/PI
    root.add_child(rim)
    rim.look_at_from_position(Vector3(-2,3,-4),Vector3.ZERO)
    solid(Vector3(0,-0.05,0), Vector3(12,0.1,12), Color("697783"))
    var wood := Color("9c7660")
    var h = seat[1]
    var z = seat[2]
    solid(Vector3(0,h-0.022,z),Vector3(0.53,0.044,0.46),wood)
    solid(Vector3(0,h+0.245,z-0.246),Vector3(0.53,0.54,0.035),wood)
    for x in [-0.225,0.225]:
        for dz in [-0.19,0.19]:
            solid(Vector3(x,h*0.5-0.022,z+dz),Vector3(0.04,h-0.044,0.04),Color("454c56"))


func shoot(t: float, yaw: float, pitch: float, dist: float, light: float, label: String) -> void:
    player.seek(t, true)
    var h := bone("Head")
    var target := Vector3(0,0.87,h.z)
    if dist < 1:
        target.y = h.y+0.08
    var eye := target+dist*Vector3(sin(yaw)*cos(pitch),sin(pitch),cos(yaw)*cos(pitch))
    camera.look_at_from_position(eye,target)
    key.look_at_from_position(Vector3(4*sin(light),4.6,4*cos(light)),Vector3(0,0.84,0.35))
    await RenderingServer.frame_post_draw
    var image := root.get_texture().get_image()
    if image.save_png(out + "/" + label + ".png") != OK:
        printerr("Could not save frame ",label)
        quit(3)


func diagnose(model: Node) -> void:
    # Keep the exact GLB mesh, animation and face culling. Isolate geometry
    # from a possible material streak by making only the globes bright green.
    for label in ["Globe0", "Globe1"]:
        var m := model.find_child(label, true, false) as MeshInstance3D
        var green := StandardMaterial3D.new()
        green.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
        green.cull_mode = m.get_active_material(0).cull_mode
        green.albedo_color = Color.GREEN
        m.material_override = green
    var paint := body.get_active_material(0).duplicate() as StandardMaterial3D
    paint.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
    body.material_override = paint
    await shoot(6.31, -0.1, -0.09, 0.555, -0.12, "paint")
    var clay := StandardMaterial3D.new()
    clay.cull_mode = paint.cull_mode
    clay.roughness = 0.78
    clay.albedo_color = Color("baa995")
    body.material_override = clay
    await shoot(6.31, -0.1, -0.09, 0.555, -0.12, "clay")
    clay.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
    for i in [0,1,2]:
        var yaw: float = [-0.1,-0.56,0.65][i]
        var pitch: float = [-0.09,0.23,-0.17][i]
        await shoot(6.31,yaw,pitch,0.555,0.5,"closed"+str(i))
        await shoot(6.13,yaw,pitch,0.555,0.5,"open"+str(i))
    for pass_id in [0,1]:
        install(model,pass_id==1)
        for label in ["Globe0", "Globe1"]:
            var m := model.find_child(label, true, false) as MeshInstance3D
            m.extra_cull_margin = pass_id * 2.0 if bounds.is_empty() else 0.0
        # Seek directly from a wide shot to the oblique. Check whether a
        # stale skinned bounding box hides an otherwise visible mesh.
        await shoot(3.35,0.48,0.07,3.60,1.3,"jump"+str(pass_id))
        for sample in [0,1,2]:
            await shoot(4.49,-0.52,-0.1,0.61,0.85,"probe%d-%d"%[pass_id,sample])


func render(meta: String, model: Node, pilot: bool) -> void:
    setup_stage(JSON.parse_string(FileAccess.get_file_as_string(meta))["seat"],pilot)
    player.play("Approach")
    player.advance(0)
    player.pause()
    await process_frame
    await shoot(0.21, 0.86, 0.18, 3.75, -1.2, "seat")
    await shoot(1.0, -0.5, 0.07, 3.70, 0.7, "rise")
    await shoot(3.35, 0.48, 0.07, 3.60, 1.3, "walk")
    await shoot(4.49, -0.52, -0.1, 0.61, 0.85, "look")
    await shoot(4.49, -0.52, -0.1, 0.61, 0.85, "lookAgain")
    await shoot(5.18, 0.91, 0.07, 0.585, -0.46, "voice")
    await shoot(5.94, 0.11, 0.01, 0.555, -1.3, "smile")
    await shoot(6.31, -0.1, -0.09, 0.555, -0.12, "blink")
    await shoot(6.95, 1.4, 0.16, 0.72, 1.7, "end")
    if not pilot:
        await diagnose(model)


func inspect_tree(model: Node) -> void:
    player = model.find_children("*", "AnimationPlayer", true, false)[0]
    skeleton = model.find_children("*", "Skeleton3D", true, false)[0]
    body = model.find_child("Body", true, false)
    locks = model.find_child("Locks", true, false)
    result["meshes"] = {}
    for child in model.find_children("*", "MeshInstance3D", true, false):
        var m := child as MeshInstance3D
        var mat = m.get_active_material(0)
        var record := {"shape":weights(m), "skeleton":str(m.skeleton), "verts":m.mesh.surface_get_array_len(0)}
        if mat is StandardMaterial3D:
            record.merge({"normal":mat.normal_enabled, "anisotropy":mat.anisotropy_enabled, "transparent":mat.transparency, "vertex_color":mat.vertex_color_use_as_albedo, "texture":str(mat.albedo_texture.get_size()) if mat.albedo_texture else ""})
        result["meshes"][m.name] = record
    result["clips"] = {}
    for label in player.get_animation_list():
        var clip := player.get_animation(label)
        print("clip ",label, " length ", clip.length, " tracks ", clip.get_track_count())
        player.play(label)
        player.advance(0)
        var frames := []
        var samples := PackedFloat32Array()
        var face_channels := ["Profile","Sculpt","eyeBlinkLeft","jawOpen","mouthSmileLeft","speechPress"]
        var ids := []
        for channel in face_channels:
            ids.append(body.find_blend_shape_by_name(channel))
        var sway := locks.find_blend_shape_by_name("SwayA")
        for j in range(841):
            player.seek(j/120.0, true)
            for joint in ["Head","LeftFoot","RightFoot"]:
                var p := bone(joint)
                samples.append_array(PackedFloat32Array([p.x,p.y,p.z]))
            for idx in ids:
                samples.append(body.get_blend_shape_value(idx) if idx >= 0 else 0.0)
            samples.append(locks.get_blend_shape_value(sway))
        var binary := FileAccess.open(out+"/"+label+".f32",FileAccess.WRITE)
        binary.store_buffer(samples.to_byte_array())
        binary.close()
        for t in [0.0, 0.63, 2.65, 4.01, 4.55, 5.02, 5.92, 6.31, 6.97]:
            player.seek(t, true)
            frames.append({"at":t, "head":Array(PackedFloat32Array([bone("Head").x,bone("Head").y,bone("Head").z])), "face":weights(body), "wind":weights(locks)})
        result["clips"][label]=frames
    player.pause()


func run() -> void:
    var args := OS.get_cmdline_user_args()
    if args.size() < 4:
        printerr("Pass GLB, directory, bake fps and strip flag")
        quit(2)
        return
    var started := Time.get_ticks_msec()
    out = args[1]
    var model = imported(args[0], float(args[2]), args[3]=="strip")
    if model == null:
        quit(1)
        return
    root.add_child(model)
    if "bounded" in args:
        var data = JSON.parse_string(FileAccess.get_file_as_string(out + "/bounds.json"))
        if data["assetSHA256"] != FileAccess.get_sha256(args[0]):
            printerr("Mismatched bounds")
            quit(2)
            return
        bounds = data["bounds"]
        install(model,true)
    inspect_tree(model)
    result["milliseconds"] = Time.get_ticks_msec() - started
    if args.size() > 4:
        await render(args[4], model, "pilot" in args)
        result["render_done_ms"] = Time.get_ticks_msec() - started
    var f := FileAccess.open(out + "/observed.json", FileAccess.WRITE)
    f.store_string(JSON.stringify(result, "  "))
    f.close()
    model.queue_free()
    await process_frame
    quit()
