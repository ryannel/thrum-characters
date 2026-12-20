"""One adapter for registered colour, near-bright range and camera-normal atlases."""

import cv2
import numpy as np
from depth.camera import Camera
from depth.rays import View
from .surface import unit


def orbit(yaw, pitch):
    a, b = np.radians([yaw, pitch])
    right = [np.cos(a), 0.0, -np.sin(a)]
    towards = [np.sin(a) * np.cos(b), np.sin(b), np.cos(a) * np.cos(b)]
    return np.array([right, np.cross(towards, right), towards])


def foreground(rgb):
    # Reject isolated compression noise, retain separate pieces and internal gaps.
    mask = (rgb.min(2) < 225).astype("uint8")
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    return (labels > 0) & (stats[labels, -1] >= 5)


def decode(files, recipe):
    arrays = [cv2.imread(str(path)) for path in files]
    if any(a is None or a.shape != arrays[0].shape for a in arrays):
        raise ValueError(
            "Expected registered sheet, depth and normals with identical dimensions"
        )
    h, w = arrays[0].shape[:2]
    columns, rows = recipe["layout"]
    if columns * rows != len(recipe["cameras"]):
        raise ValueError("One camera required per cell")
    for i, spec in enumerate(recipe["cameras"]):
        col, row = i % columns, i // columns
        x, y = round(col * w / columns), round(row * h / rows)
        end_x, end_y = round((col + 1) * w / columns), round((row + 1) * h / rows)
        width, height = recipe["pixels"]
        rgb, field, normal = [
            cv2.resize(
                a[y:end_y, x:end_x], (width, height), interpolation=cv2.INTER_AREA
            )[:, :, ::-1].copy()
            for a in arrays
        ]
        mask = foreground(rgb)
        yy, xx = np.nonzero(mask)
        if not len(xx):
            raise ValueError("Blank cell " + str(i))
        center = np.array([xx.min() + xx.max(), yy.min() + yy.max()]) / 2
        scale = np.ptp(yy) / spec["span"]
        offset = center + np.array(spec.get("offset", [0.0, 0.0])) * scale
        cam = Camera(orbit(*spec["angle"]), scale, np.r_[offset, 0])
        gray = field.astype("f").mean(2)
        z = (gray - 128) * np.float32(recipe["range"] / 224)
        directions = unit(
            (normal.astype("f") - 127.5) * np.array([-1.0, 1.0, 1.0], "f")
        )
        depth_mask = gray > 8
        normal_mask = normal[:, :, 2] > 96
        valid = mask & depth_mask & normal_mask
        obs = View(spec["name"], cam, z, valid, directions, foreground=mask)
        yield (
            obs,
            rgb,
            dict(
                crop=[x, y, end_x, end_y],
                angle=spec["angle"],
                depthIoU=iou(mask, depth_mask),
                normalIoU=iou(mask, normal_mask),
                rawGray=np.percentile(gray[valid], [5, 50, 95]).tolist(),
            ),
        )


def iou(a, b):
    return float((a & b).sum() / max(1, (a | b).sum()))


def save_view(path, view, rgb):
    np.savez_compressed(
        path,
        rgb=rgb,
        name=view.name,
        rotation=view.camera.R,
        scale=view.camera.scale,
        offset=view.camera.offset,
        z=view.z,
        normal=view.normal,
        valid=view.valid,
        mask=view.foreground,
    )


def load_view(path):
    with np.load(path, allow_pickle=False) as a:
        cam = Camera(a["rotation"], float(a["scale"]), a["offset"])
        return View(
            str(a["name"]), cam, a["z"], a["valid"], a["normal"], foreground=a["mask"]
        ), a["rgb"]
