"""Light the original cage and the standard Blender import from the same bearings."""

from time import monotonic
import argparse
import numpy as np
from PIL import Image, ImageDraw
from resolution import Evaluator, OBJECTS, ID
from export106 import OUT, PALETTE, digest, valid, write, read
from atelier import configure, place, lamp
from passage import aim
from screen100 import reel, FPS
from studio import mat
from smile104 import panel
from plates import label, INK, BG, MINT, MUTED
import bpy

POSES = [
    (0, "Rest", 0, -2, -59),
    (17, "Smile", 39, 6, 43),
    (28, "Profile", -73, 2, -42),
    (55.5, "Release", 17, -16, 48),
    (64, "Open vowel", -46, -6, -37),
    (74, "Round vowel", 4, 15, -58),
    (102.5, "Blink onset", -14, 8, 52),
    (106, "Closed", 37, 0, -53),
]


def imported(folder, doc):
    path = folder / "portrait.glb"
    if doc["clip"] != digest(path):
        raise ValueError("Check file")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s = bpy.context.scene
    s.render.fps = doc["fps"]
    s.render.fps_base = 1.0
    bpy.ops.import_scene.gltf(filepath=str(path), merge_vertices=False)

    def pose(f):
        s.frame_set(int(f), subframe=f - int(f))

    return np.zeros(3), doc["parts"], pose


def built(folder, take, full):
    active = Evaluator(take["master"])
    if active.sha != take["file"]:
        raise ValueError("Changed rig")
    active.select(take["level"])
    if not full:
        active.mod.render_levels = take["level"]
    print("Master render level", active.mod.render_levels, flush=True)
    for k in OBJECTS:
        obj = bpy.data.objects[k]
        for j, old in enumerate(list(obj.data.materials)):
            i = ID[old.name]
            material = bpy.data.materials.new("Fallback " + old.name)
            if not material.node_tree:
                material.use_nodes = True
            shader = material.node_tree.nodes.get("Principled BSDF")
            shader.inputs["Base Color"].default_value = (*PALETTE[i], 1.0)
            shader.inputs["Roughness"].default_value = (
                0.30 if i in (1, 2, 3, 4) else 0.62
            )
            obj.data.materials[j] = material

    def pose(f):
        control = take["frames"][round(f * take["steps"])]["controls"]
        aim(active.rig, control)
        for key in active.keys[1:]:
            if not key.name.startswith("Corrective "):
                key.value = float(control.get(key.name, 0.0))
        bpy.context.view_layer.update()

    return active.center * 0.001, OBJECTS, pose


def shoot(out, folder, doc, take, pixels, samples, model, movie, full):
    live = model == "live"
    shift, keep, pose = built(folder, take, full) if live else imported(folder, doc)
    scene = bpy.context.scene
    camera = configure(scene, samples, pixels)
    for k in keep:
        scene.objects[k].hide_render = False
    scene.render.resolution_y = pixels
    scene.render.threads = 5
    scene.render.use_persistent_data = True
    focus = shift + [0.0, 0.044, -0.035]
    camera.data.ortho_scale = 0.292
    key = lamp(scene, "Moving light", focus, np.array([0.0, 0.0, 0.7]), 0.37, 10.0)
    fill = lamp(
        scene, "Fill", focus, np.array([0.0, 0.0, 0.7]), 0.69, 3.8, (0.87, 0.94, 1.0)
    )
    rim = lamp(scene, "Rim", focus, np.array([0.0, 0.0, 0.7]), 0.30, 7.3)
    records = []
    schedule = POSES
    if movie:
        n = len(take["frames"]) - 1
        schedule = []
        for i in range(0, n + 1, take["steps"]):
            s = i / n
            f = (i + (take["steps"] // 2 if i and i < n else 0)) / take["steps"]
            schedule.append(
                (
                    f,
                    take["frames"][round(f * take["steps"])]["action"],
                    58.0 * np.sin(2 * np.pi * s),
                    -11.0 * np.sin(4 * np.pi * s),
                    -70.0 * np.cos(2 * np.pi * s),
                )
            )
    for index, (f, name, y, p, light) in enumerate(schedule):
        pose(f)
        rot = mat(y, p)
        place(camera, focus, rot[2] * 1.3)
        place(key, focus, rot.T @ mat(-light, 30.0)[2] * 0.7)
        place(fill, focus, rot.T @ np.array([0.22, 0.09, 0.75]))
        place(rim, focus, rot.T @ np.array([-0.36, 0.49, -0.40]))
        path = out / f"{model}{index:03d}.png"
        scene.render.filepath = str(path)
        bpy.ops.render.render(write_still=True)
        records.append(
            dict(
                f=f,
                action=name,
                yaw=y,
                pitch=p,
                light=light,
                file=path.name,
                image=digest(path),
            )
        )
    return records


def run(
    tag, source="adapt2", pixels=360, samples=6, movie=False, compare=False, full=False
):
    begin = monotonic()
    out, folder = OUT / valid(tag), OUT / valid(source)
    out.mkdir()
    doc = read(folder / "export.json")
    root = OUT / valid(doc["source"])
    take = read(root / "samples.json")
    if doc["take"] != digest(root / "samples.json") or FPS != take["fps"]:
        raise ValueError("Check input take")
    stages = ["live", source] if compare else [source]
    records = {
        k: shoot(out, folder, doc, take, pixels, samples, k, movie, full)
        for k in stages
    }
    titles = [
        ("Fine master" if full else "Master cage") if k == "live" else "Blender import"
        for k in stages
    ]
    rows = []
    for group in zip(*records.values(), strict=True):
        row = []
        for r in group:
            with Image.open(out / r["file"]) as f:
                im = f.convert("RGB")
            row.append(
                (im, f"{r['action']}    {r['yaw']:.0f}°   ·   Light {r['light']:.0f}°")
            )
        rows.append(row)
    if movie:
        size = (len(stages) * (pixels + 8) + 8, pixels + 84)
        if (out / "motion.mp4").exists():
            raise FileExistsError
        film = reel(out / "motion.mp4", size)
        try:
            for i, row in enumerate(rows):
                image = Image.new("RGB", size, BG)
                g = ImageDraw.Draw(image)
                for j, (im, caption) in enumerate(row):
                    a = 8 + j * (pixels + 8)
                    label(g, (a, 9), titles[j], 21, MINT if j else INK, True)
                    image.paste(im, (a, 40))
                    label(g, (a, pixels + 51), caption, 16, MUTED)
                film.stdin.write(image.tobytes())
        finally:
            film.stdin.close()
        if film.wait():
            raise ValueError("Check movie")
    else:
        for i in range(0, len(rows), 4):
            panel(titles, (pixels, pixels), rows[i : i + 4]).save(
                out / f"page{i//4}.jpg", quality=96, subsampling=0
            )
    seconds = round(monotonic() - begin, 2)
    write(
        out / "render.json",
        dict(
            source=source,
            pin=digest(folder / "export.json"),
            images=records,
            seconds=seconds,
            pixels=pixels,
            samples=samples,
            full=full,
            movie=digest(out / "motion.mp4") if movie else None,
        ),
    )
    print(tag, seconds)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("--source", default="adapt2")
    cli.add_argument("--samples", type=int, default=6)
    cli.add_argument("--pixels", type=int, default=360)
    cli.add_argument("--movie", action="store_true")
    cli.add_argument("--compare", action="store_true")
    cli.add_argument("--full", action="store_true")
    run(**vars(cli.parse_args()))
