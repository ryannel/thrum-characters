"""Calibrated synthetic street photography. Save pixels and masks separately from answers."""

import argparse
import json
import os
from random import Random
from pathlib import Path
import cv2
import numpy as np
import bpy
from mathutils import Vector
from ..planting import linden
from ...review import look, setup
from ....receipts import atomic_write_json, sha256_file

POSITIONS = (21.0, 10.5, 31.5, 3.5, 38.5, 15.75, 26.25)


def shoot(
    folder,
    out,
    seed=1,
    width=2136,
    samples=4,
    plan=None,
    base=None,
    pair=False,
    varied=False,
):
    glb = (folder / "street.glb").resolve()
    layout = json.loads((folder / "layout.json").read_text())
    out = out.resolve()
    out.mkdir(exist_ok=True, parents=True)
    spec = dict(
        glb=sha256_file(glb),
        seed=seed,
        width=width,
        samples=samples,
        plan=sha256_file(plan) if plan else None,
        pair=pair,
        varied=varied,
        cameras=sha256_file(Path(__file__)),
        trees=sha256_file(Path(__file__).parents[1] / "planting.py"),
    )
    if (out / "run.json").exists() and json.loads(
        (out / "run.json").read_text()
    ) != spec:
        raise ValueError("Inputs changed. Choose a fresh capture folder")
    atomic_write_json(out / "run.json", spec)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(glb))
    sc, sun = setup(width, samples)
    sc.objects["Plane"].location.z = -0.16
    sc.render.resolution_y = h = round(width * 0.724)
    cam = sc.camera
    cam.data.lens = 25
    cam.data.sensor_fit = "HORIZONTAL"
    look(sun, (-0.642, 1, -1.23))
    sc.cycles.max_bounces = 3
    sc.cycles.transparent_max_bounces = 4
    sc.view_settings.exposure = -0.08
    anchors = [(10.74, 7.21), (24.83, 6.68), (35.23, 7.86)]
    if varied:
        rng = Random(seed + 503)
        look(sun, (rng.uniform(-1.25, 1.25), 1, -rng.uniform(0.8, 1.8)))
        anchors = [
            (rng.uniform(a, b), rng.uniform(6.4, 8.35))
            for a, b in [(3.2, 12.4), (16.4, 25.9), (29, 38.72)]
        ]
    trees = [linden(8 * seed + k, x, -2.61, z) for k, (x, z) in enumerate(anchors)]
    cuts = [0.0]
    for lot in layout["lots"]:
        cuts.append(round(cuts[-1] + lot["width"], 3))

    # Control points model a known frontage and camera survey. Opening and floor
    # annotations are deliberately excluded from every detector input.
    def hull(points):
        on_screen = [p for p in points if (proj @ Vector((*p, 1))).w > 1.0]
        if len(on_screen) < 3:
            return [[-10, -10], [-10, -9], [-9, -10]]
        return (
            cv2.convexHull(np.float32([project(*p) for p in on_screen]))
            .reshape(-1, 2)
            .round(2)
            .tolist()
        )

    config = dict(
        length=42, height=15, band=4.24, ppm=56, cuts_m=cuts, count=6, views=[]
    )
    stations = [
        dict(position=[x, -18.48, 1.71], target=[x, 0, 6.457])
        for x in (POSITIONS[1:3] if pair else (POSITIONS[:5] if varied else POSITIONS))
    ]
    if plan:
        instructions = json.loads(plan.read_text())
        if not base or sha256_file(base) != instructions["calibration"]:
            raise ValueError("Supply the original calibration used to plan the pickups")
        src = json.loads(base.read_text())
        if src["cuts_m"] != cuts:
            raise ValueError("Source frontage differs from current street")
        for index in instructions["input_views"]:
            info = src["views"][index - 1].copy()
            info["file"] = os.path.relpath(base.resolve().parent / info["file"], out)
            config["views"].append(info)
        stations = instructions["proposed"]
        atomic_write_json(out / "calibration.json", config)
    for j, station in enumerate(stations):
        x = station["position"][0]
        cam.location = station["position"]
        look(cam, Vector(station["target"]) - cam.location)
        bpy.context.view_layer.update()
        proj = (
            cam.calc_matrix_camera(bpy.context.evaluated_depsgraph_get(), x=width, y=h)
            @ cam.matrix_world.inverted()
        )

        def project(u, v, w):
            a, b, _, q = proj @ Vector((u, v, w, 1))
            return [(1 + a / q) * width / 2 - 0.5, (1 - b / q) * h / 2 - 0.5]

        pairs = [
            [*project(u, 0, w), u, w]
            for w in (0, 10.43)
            for u in (max(0.05, x - 10), min(41.95, x + 10))
        ]
        if plan:
            # Use only on-screen controls on the facade plane. No window anchors.
            pairs = []
            for z in (2.0, 9.2):
                row = [
                    [*project(u, 0, z), float(u), z]
                    for u in np.arange(0.05, 42, 0.35)
                    if (proj @ Vector((u, 0, z, 1))).w > 1.0
                ]
                valid = [
                    r
                    for r in row
                    if 0.08 * width < r[0] < 0.92 * width and 0.06 * h < r[1] < 0.94 * h
                ]
                if len(valid) < 2:
                    raise ValueError("Not enough visible controls for station")
                pairs.extend([valid[0], valid[-1]])
        if not all(0 < u < width and 0 < v < h for u, v, _, _ in pairs):
            raise ValueError("Need four on-screen controls")
        masks = []
        for obj, points in trees:
            masks.append(hull([obj.location + Vector(p) for p in points]))
            masks.append(
                hull(
                    [
                        obj.location + Vector((u, 0, w))
                        for u in (-0.185, 0.185)
                        for w in (0, 4.41)
                    ]
                )
            )
        for u in (7, 21, 35):
            masks.append(
                hull(
                    [(u + dx, -2.61, w) for dx in (-0.352, 0.352) for w in (3.77, 4.95)]
                )
            )
        path = out / f"shot-{len(config['views']) + 1}.png"
        if not path.exists():
            sc.render.filepath = str(path)
            bpy.ops.render.render(write_still=True)
        record = dict(
            file=path.name,
            pairs=pairs,
            exclude=masks,
            position=list(cam.location),
            sha256=sha256_file(path),
        )
        config["views"].append(record)
        atomic_write_json(out / "calibration.json", config)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--width", type=int, default=2136)
    p.add_argument("--samples", type=int, default=4)
    p.add_argument("--plan", type=Path)
    p.add_argument("--base", type=Path)
    p.add_argument("--pair", action="store_true")
    p.add_argument("--varied", action="store_true")
    shoot(**vars(p.parse_args()))
