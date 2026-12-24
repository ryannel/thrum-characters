"""Measure neutral optical proportions. Rebuild the existing globe surfaces.

Use both locked front views at the same physical scale. Rotating the eyes is
still an armature action. The values installed here are neutral geometry.
"""

import argparse
import time
import numpy as np
from PIL import Image, ImageDraw
from target import HOME, SUBJECT, write, read, digest
from cache100 import valid, photo, proof
from portraits import capture
from harness.iris import estimate
from harness.optics import shell
from inspect_master import open_file, bpy
from master import axes, write_coords
from studio import save, board
from base import ramp


def read_eye(key, span):
    im = proof(key)
    p = capture(key)["marks"][:, :2] * im.size - 0.5
    info = estimate(np.asarray(im), p, span)
    info["key"] = key
    info["file"] = digest(photo(key))
    return boundaries(im, info), info


def boundaries(im, info):
    rows = []
    for side in ("Right", "Left"):
        e = info["eyes"][side]
        x, y = np.rint(e["iris"]["center"]).astype(int)
        pitch = info["pitch"]
        half = np.rint(np.array([17.6, 8.5]) / pitch).astype(int)
        u, v = np.array([x, y]) - half
        cut = im.crop((u, v, x + half[0], y + half[1])).resize(
            (540, 260), Image.Resampling.LANCZOS
        )
        pen = ImageDraw.Draw(cut)
        units = np.array(cut.size) / (half * 2)
        for k, col in (("iris", "#5feda7"), ("pupil", "#ecc384")):
            j = e[k]
            pos = (np.array(j["center"]) - [u, v] + 0.5) * units - 0.5
            r = j["radius_mm"] / pitch * units
            pen.ellipse(tuple(np.r_[pos - r, pos + r]), outline=col, width=2)
        rows.append(cut)
    return rows


def result(sources, prop):
    p = [x["eyes"][key][prop] for x in sources for key in ("Right", "Left")]
    good = [
        item["radius_mm"]
        for item in p
        if item["fraction"] > 0.68 and item["median_mm"] < 0.19
    ]
    if len(good) < 2 or np.ptp(good) > 0.51:
        raise ValueError(f"Uncertain {prop} boundary")
    return float(np.median(good))


def optics(radius, iris, pupil, curve):
    v, t, m = shell(radius, iris, pupil)
    rho = np.linalg.norm(v[:, :2], axis=1)
    # A shallow front cap replaces the engraving in the plain study eye.
    # Its maximum stays inside the envelope tested by the eyelid solver.
    if curve:
        front = v[:, 2] > 0
        z = (
            np.sqrt(np.maximum(0, 1 - ((v[:, :2] / radius[:2]) ** 2).sum(1)))
            * radius[2]
        )
        gain = ramp(iris + 0.00055, iris - 0.0003, rho)
        v[front, 2] += curve * (z[front] - v[front, 2]) * gain[front]
    return v, t, m


def material(key, base, roughness, coat):
    tree = bpy.data.materials[key].node_tree
    p = next(n for n in tree.nodes if n.type == "BSDF_PRINCIPLED")
    p.inputs["Base Color"].default_value = (*base, 1)
    p.inputs["Roughness"].default_value = roughness
    p.inputs["Coat Weight"].default_value = coat
    p.inputs["Coat Roughness"].default_value = 0.117


def run(label, master, source, curve, wet):
    t0 = time.monotonic()
    out, base, src = [HOME / valid(s) for s in (label, master, source)]
    if out in (base, src) or not 0 <= curve <= 1 or not 0 <= wet <= 1:
        raise ValueError("Check labels and optical controls")
    selection = read(HOME / "selection.json")["portraits"]
    globe = np.load(src / "blink.npz")
    span = np.linalg.norm(globe["Left"][0] - globe["Right"][0]) * 1000
    views, records = zip(*(read_eye(selection[k], span) for k in ("design", "rest")))
    iris = result(records, "iris")
    pupil = result(records, "pupil")
    out.mkdir(exist_ok=True, parents=True)
    save(
        board(
            views,
            ["Right", "Left"],
            f"{SUBJECT.title}   /   Boundary fit on both neutral portraits",
        ),
        out / "iris.jpg",
    )
    body, rig = open_file(base)
    for side in ("Left", "Right"):
        eye = bpy.data.objects["Eye" + side]
        mesh = eye.data
        v, tri, m = optics(globe[side][1], iris * 0.001, pupil * 0.001, curve)
        ids = np.empty(len(mesh.loops), "i")
        mesh.loops.foreach_get("vertex_index", ids)
        if not np.array_equal(ids, tri.ravel()) or len(mesh.vertices) != len(v):
            raise ValueError("Changed optical topology")
        write_coords(mesh.vertices, axes(v))
        mesh.polygons.foreach_set("material_index", m.astype("i"))
        mesh.update()
    if wet:
        material("Globe", (0.59, 0.578, 0.547), 0.36, wet * 0.46)
        material("Iris relief", (0.15, 0.16, 0.149), 0.33, wet)
        material("Pupil relief", (0.016, 0.017, 0.016), 0.33, wet)
    path = out / SUBJECT.blend
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(path), compress=True)
    report = read(base / "master.json")
    report["iris"] = dict(
        parent=report["sha256"],
        master=master,
        span_mm=span,
        measurements=records,
        iris=iris,
        pupil=pupil,
        curve=curve,
        wet=wet,
        seconds=round(time.monotonic() - t0, 3),
    )
    report["sha256"] = digest(path)
    write(out / "master.json", report)
    open_file(out)
    print(
        "radii", round(iris, 3), round(pupil, 3), report["iris"]["seconds"], flush=True
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--label", required=True)
    cli.add_argument("--master", default="softgaze")
    cli.add_argument("--source", default="balanced")
    cli.add_argument("--curve", type=float, default=0.9)
    cli.add_argument("--wet", type=float, default=0.0)
    run(**vars(cli.parse_args()))
