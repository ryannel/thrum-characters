"""Evaluate a new condylar motion together with lower soft tissue and tongue."""

from time import monotonic
import argparse
from cache100 import valid
from target import write, digest, SUBJECT
from perform_views import Face
from perform import change
from harness.mandible import Path, lining
from slide100 import source, channel
from harness.mandible import path, follow
from conform import EAR_ROOT, mirror
from master import AXES, axes, write_coords
from canthus100 import shape
from inspect_master import bpy, open_file
from master import select
from mathutils import Vector
from target import HOME, read
import numpy as np
from harness.lingual_volume import volume, conserve
from base import ramp


def rig_path(body, rig, oral, src, ground):
    # Reposition the bone without rotating the rest skeleton.
    B = oral["basis"]
    select(rig)
    bpy.ops.object.mode_set(mode="EDIT")
    bone = rig.data.edit_bones["Jaw"]
    b = axes((src.pivot - ground) * 0.001)
    bone.head = Vector(b)
    bone.tail = Vector(b + axes(B[2]) * 0.058)
    bone.align_roll(Vector(axes(-B[1])))
    bpy.ops.object.mode_set(mode="OBJECT")
    R = np.array(rig.data.bones["Jaw"].matrix_local.to_3x3())
    if not np.allclose(R[:, 0], axes(src.axis), atol=1.0e-5):
        raise ValueError("Check jaw roll")
    travel = axes(oral["glide"]) @ R
    travel[0] = axes(src.travel * 0.001) @ R
    count = 0
    for cv in rig.animation_data.drivers:
        if not cv.data_path.startswith('pose.bones["Jaw"].'):
            continue
        dr = cv.driver
        use = {a.name for a in dr.variables}
        if "a0" not in use or "arc" not in use:
            raise ValueError(dr.expression)
        if cv.data_path.endswith("rotation_euler") and cv.array_index == 0:
            dr.expression = f"({src.angle:.10f})*(a0+arc)"
        elif cv.data_path.endswith("location"):
            nums = travel[:, cv.array_index]
            dr.expression = "+".join(
                f"({a:.10f})*" + ("(a0+arc)" if i == 0 else f"a{i}")
                for i, a in enumerate(nums)
                if abs(a) > 1.0e-10 and f"a{i}" in use
            )
        else:
            raise ValueError(cv.data_path)
        count += 1
    if count != 4:
        raise ValueError("Check jaw drivers")
    bpy.context.view_layer.update()


def tongue_path(obj, src, seam, ground, reach, lift, follow_y):
    keys = obj.data.shape_keys.key_blocks
    obj.data.calc_loop_triangles()
    faces = np.array([list(x.vertices) for x in obj.data.loop_triangles])

    def local(k):
        return shape(keys[k].data) @ AXES * 1.0e3 + ground

    p = local("Basis")
    full = local("jawOpen") - p
    ext = local("tongueOut") - p + 0.68 * full
    motion, half = follow(p, faces, seam, src, lift, reach, follow_y)
    # Keep the tip of the old fully extended control and blend the
    # adjustment into the soft root. Later inspect the changed path.
    out = ext - 0.68 * motion
    z = (p - seam)[:, 2]
    band = ramp(-85.0, -62.0, z) * ramp(-24.0, -43.0, z)
    between = p + 0.68 * motion + 0.5 * out + 4 * 0.68 * 0.32 * 0.5 * half
    mid = conserve(between, faces, volume(p, faces), band) - between
    for k, change in [
        ("jawOpen", motion),
        ("Corrective tongue body", half),
        ("tongueOut", out),
        ("Corrective tongue reach", mid),
    ]:
        write_coords(keys[k].data, axes((p - ground + change) * 0.001))
    obj.data.shape_keys.update_tag()
    obj.data.update()
    return motion, half


def derive(f, opening=24.0, retreat=0.215):
    b = f.d["limit"]
    anchors = np.stack([b[i].mean(0) for i in [EAR_ROOT, mirror()[EAR_ROOT]]])
    ids = np.unique(f.t[f.r == 4])
    top = (
        np.linalg.norm(f.v[ids] - change(f.keys, {"jawOpen": 1.0})[ids], axis=1) < 0.01
    )
    points = f.v[ids[~top]] + f.origin
    il = points[abs(points[:, 0] - f.seam[0]) < 4.6]
    inc = il[il[:, 1] > il[:, 1].max() - 1.0].mean(0)
    oral = np.load(HOME / f.args["src"] / "oral.npz")
    src = path(anchors, f.seam, inc, oral["basis"], opening, retreat)
    print(
        "path",
        np.round(src.pivot - f.seam, 1),
        np.round(inc - f.seam, 1),
        round(np.rad2deg(src.angle), 2),
        np.round(src.travel, 2),
    )
    return oral, src


def wall(f, swing, oral):
    old = Path(
        1000.0 * oral["pivot"],
        oral["basis"][0],
        float(oral["angle"]),
        oral["glide"][0] * 1.0e3,
    )
    # Use rest centers, not projected points on a rotated camera.
    pupil = np.unique(f.t[f.r == 3])
    iris = f.v[pupil]
    x = iris[:, 0] - f.seam[0]
    span = float(np.linalg.norm(iris[x > 0].mean(0) - iris[x <= 0].mean(0)))

    def follow_pose(controls):
        p = change(f.keys, controls)[: len(f.rest)] + f.origin
        return lining(p, f.seam, old, swing, span)

    opened = follow_pose({"jawOpen": 1.0})
    together = follow_pose({"jawOpen": 1.0, "mouthClose": 1.0})
    return [opened, together - opened], span


def install_wall(body, fields, actions):
    data = body.data.shape_keys
    base = shape(data.key_blocks[0].data)
    for i, (tag, delta) in enumerate(zip(("Lower wall", "Lip closure"), fields)):
        driver = channel(body, "Corrective " + tag, base + axes(delta * 0.001))
        source(driver, "o", data, "jawOpen")
        terms = ["o"]
        if i:
            source(driver, "c", data, "mouthClose")
        # Preserve calibrated action endpoints and linear combinations.
        # These already contain solved geometry relative to the old stock rig.
        for j, (k, r) in enumerate(actions.items()):
            state = r["controls"]
            key = "Detail " + k.title()
            if key not in state or not state.get("jawOpen", 0.0):
                continue
            if abs(state[key] - 1.0) > 1.0e-6:
                raise ValueError("Check corrective weight")
            var = f"d{j}"
            source(driver, var, data, key)
            terms.append(f"-{state['jawOpen']:.8f}*{var}")
        expr = "max(0," + "".join(terms) + ")"
        if i:
            expr = "min(c," + expr + ")"
        if len(expr) > 230:
            raise ValueError("Split jaw compensation")
        driver.expression = expr
    data.update_tag()
    body.data.update()


def run(
    master,
    label,
    opening=24.0,
    retreat=0.215,
    reach=2.0,
    lift=2.0,
    vertical=0.84,
    records="angles",
):
    started = monotonic()
    out = HOME / valid(label)
    src = HOME / valid(master)
    if out.exists():
        raise FileExistsError(label)
    cfg = read(src / "master.json")
    if cfg["sha256"] != digest(src / SUBJECT.blend) or "mandible" in cfg:
        raise ValueError("Check source")
    face = Face(master, records)
    oral, swing = derive(face, opening, retreat)
    fields, span = wall(face, swing, oral)
    origin = face.origin.copy()
    seam = face.seam.copy()
    recipe = face.rec
    body, rig = open_file(src)
    rig_path(body, rig, oral, swing, origin)
    tongue_path(bpy.data.objects["Tongue"], swing, seam, origin, reach, lift, vertical)
    install_wall(body, fields, recipe["actions"])
    scene = bpy.context.scene
    scene.frame_set(1)
    bpy.context.view_layer.update()
    out.mkdir()
    bpy.context.preferences.filepaths.save_version = 0
    file = out / SUBJECT.blend
    bpy.ops.wm.save_as_mainfile(filepath=str(file), compress=True)
    stats = dict(
        parent=master,
        prior=cfg["sha256"],
        span=span,
        drop=opening,
        retreat=retreat,
        angle_deg=float(np.rad2deg(swing.angle)),
        pivot=(swing.pivot - origin).tolist(),
        travel=swing.travel.tolist(),
        peak_mm=[float(np.linalg.norm(p, axis=1).max()) for p in fields],
        reach=reach,
        lift=lift,
        vertical=vertical,
        seconds=round(monotonic() - started, 2),
    )
    write(out / "master.json", dict(cfg, mandible=stats, sha256=digest(file)))
    write(out / "recipes.json", dict(recipe, master=label))
    print(label, stats, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("master")
    cli.add_argument("label")
    for k, v in dict(
        opening=24.0, retreat=0.215, reach=2.0, lift=2.0, vertical=0.84
    ).items():
        cli.add_argument("--" + k, type=float, default=v)
    run(**vars(cli.parse_args()))
