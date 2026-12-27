"""Measure fitted-view agreement between reloaded shell voids and dark reference pixels."""

import argparse
import json
from pathlib import Path

import bpy
import cv2
import numpy as np
from mathutils import Vector

from ..receipts import atomic_write_json, sha256_file
from .audit import tree
from .section import Assembly, SIDES


def compare(directory, sheet):
    data = json.loads((directory / "building.json").read_text())
    source = json.loads((directory / "measurements.json").read_text())
    glb = directory / "building.glb"
    if data["glb_sha256"] != sha256_file(glb) or source["sheet_sha256"] != sha256_file(
        sheet
    ):
        raise ValueError("Reference or runtime receipt mismatch")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(glb.resolve()))
    image = cv2.imread(str(sheet))
    h, w = np.array(image.shape[:2]) // 2
    s = Assembly(data["design"])
    results = {}
    for i, side in enumerate(SIDES):
        s.side = side
        record = source["tiles"][side]
        x0, x1, base = record["bounds"]
        scale = record["metres_per_pixel"]
        wall = tree(bpy.context.scene.objects["Shell." + side])
        direction = Vector(s.world(0, 1, 0)) - Vector(s.world(0, 0, 0))
        for j, a in enumerate(record["openings"]):
            x, y, width, height = a["pixels"]
            pad = max(3, round(0.06 / scale))
            u = i % 2 * w + x - pad
            v = i // 2 * h + y - pad
            roi = image[v : v + height + 2 * pad, u : u + width + 2 * pad]
            b, g, r = cv2.split(roi.astype(np.int16))
            observed = ((r + g + b < 360) & (r - b < 25)).astype(np.uint8)
            # Ignore disconnected trim and fill isolated pane reflections.
            shapes, _ = cv2.findContours(
                observed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            observed.fill(0)
            if shapes:
                cv2.drawContours(
                    observed, [max(shapes, key=cv2.contourArea)], -1, 1, -1
                )
            predicted = np.zeros_like(observed)
            for row in range(predicted.shape[0]):
                z = (base - y + pad - row - 0.5) * scale
                for col in range(predicted.shape[1]):
                    xx = (x - pad + col + 0.5 - (x0 + x1) / 2) * scale
                    origin = Vector(s.world(xx, -0.1, z))
                    if wall.ray_cast(origin, direction, 0.55)[3] is None:
                        predicted[row, col] = 1
            results[f"{side}.{a['kind']}.{j}"] = float(
                np.sum(observed & predicted) / max(1, np.sum(observed | predicted))
            )
            roi[(observed > 0) & (predicted == 0)] = [40, 110, 255]
            roi[(observed == 0) & (predicted > 0)] = [255, 208, 39]
            contours, _ = cv2.findContours(
                predicted, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            cv2.drawContours(roi, contours, -1, (159, 239, 123), 1)
    report = dict(
        sha256=data["glb_sha256"],
        sheet=source["sheet_sha256"],
        per_opening_iou=results,
        mean_iou=float(np.mean(list(results.values()))),
    )
    atomic_write_json(directory / "reprojection.json", report)
    cv2.imwrite(str(directory / "reprojection.png"), image)
    print(report["mean_iou"], min(results.items(), key=lambda x: x[1]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("sheet", type=Path)
    compare(**vars(p.parse_args()))
