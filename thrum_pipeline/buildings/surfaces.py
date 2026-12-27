"""Periodic material tiles in physical units. No reference pixels or directional light."""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

# Display sRGB, roughness, metallic, tile family
MATERIALS = {
    "Paper": ("f1e4c8", 0.86, 0, None),
    "Oxide": ("a0412d", 0.74, 0, "wood"),
    "Zinc": ("494e59", 0.51, 0.58, "stone"),
    "Navy": ("365370", 0.55, 0, "wood"),
    "Brick": ("ffffff", 0.85, 0, "brick"),
    "Slate": ("ffffff", 0.6, 0, "slate"),
    "Oak": ("ac7850", 0.74, 0, "wood"),
    "Floor": ("eac398", 0.63, 0, "wood"),
    "Boards": ("d5a774", 0.84, 0, "wood"),
    "Paint": ("265653", 0.46, 0, "wood"),
    "Teal": ("254e51", 0.48, 0, "wood"),
    "Ivory": ("ffedce", 0.63, 0, "stone"),
    "Red": ("be6644", 0.85, 0, "stone"),
    "Russet": ("99472e", 0.87, 0, "stone"),
    "Flame": ("d37b55", 0.83, 0, "stone"),
    "Limestone": ("e1cdac", 0.85, 0, "stone"),
    "Mortar": ("c0a183", 0.94, 0, "stone"),
    "Ridge": ("666169", 0.59, 0.25, "stone"),
    "Iron": ("302e2c", 0.39, 0.58, None),
    "Brass": ("c79353", 0.34, 0.76, None),
    "Glazing": ("82969c", 0.13, 0.32, None),
}
TILES = {
    "brick": (2.70, 2.70),
    "slate": (2.56, 2.56),
    "wood": (1.2, 2.4),
    "stone": (1.0, 1.0),
}


def texture(kind, n=1024):
    rng = np.random.default_rng(591)
    y, x = np.mgrid[:n, :n].astype(np.float32) / n

    def noise(cols, rows=None):
        data = rng.standard_normal((rows or cols, cols), dtype=np.float32)
        return cv2.remap(
            data,
            x * cols,
            y * (rows or cols),
            cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_WRAP,
        )

    coarse = noise(6) * 0.5 + noise(17) * 0.25 + noise(39) * 0.18
    fine = noise(110) * 0.3 + noise(300) * 0.27 + noise(n) * 0.33
    if kind in ("brick", "slate"):
        brick = kind == "brick"
        cols, rows = (12, 36) if brick else (10, 16)
        jitter = (coarse + fine) * (0.0013 if brick else 0.00045)
        v = (y + jitter) * rows
        row = np.floor(v).astype(int)
        u = (x + jitter) * cols + 0.5 * (row % 2)
        du, dv = (0.5 - abs(u % 1 - 0.5)) / cols, (0.5 - abs(v % 1 - 0.5)) / rows
        border = np.minimum(du, dv) * TILES[kind][0]
        mask = np.clip((border - (0.0028 if brick else 0.002)) / 0.0035, 0, 1)
        colors = (
            np.array(
                [
                    [140, 78, 56],
                    [160, 85, 57],
                    [152, 80, 54],
                    [141, 67, 43],
                    [171, 98, 68],
                    [161, 81, 57],
                    [168, 85, 54],
                    [134, 73, 55],
                ]
            )
            if brick
            else np.array(
                [[78, 80, 87], [91, 92, 100], [83, 86, 97], [74, 79, 91], [85, 87, 92]]
            )
        )
        ids = rng.integers(len(colors), size=(rows, cols))[
            row % rows, np.floor(u).astype(int) % cols
        ]
        joints = [151, 130, 108] if brick else [46, 44, 43]
        rgb = np.where(mask[:, :, None] > 0.5, colors[ids], joints).astype(np.float32)
        rgb += (coarse * 10 + fine * 16 + noise(60) * 5)[:, :, None]
        height = mask * (0.005 if brick else 0.0017) + fine * 0.00083
        if not brick:
            height += (v % 1) * 0.012
    elif kind == "wood":
        warp = noise(9, 4) * 0.004 + noise(18, 6) * 0.002
        grain = np.sin((x + warp) * 2 * np.pi * 91)
        stripes = noise(210, 5) * 0.8 + noise(70, 4) * 0.65 + grain * 0.66
        rgb = np.repeat(
            (198 + stripes * 20 + fine * 16 + coarse * 13)[:, :, None], 3, axis=2
        )
        height = stripes * 0.00034 + fine * 0.00027
    else:
        rgb = np.repeat((224 + coarse * 13 + fine * 20)[:, :, None], 3, axis=2)
        height = (fine + 0.3 * coarse) * 0.0011
    height = cv2.GaussianBlur(height, (3, 3), 0.65)
    gx, gy = [
        (np.roll(height, 1, axis) - np.roll(height, -1, axis)) * n / (2 * size)
        for axis, size in zip((1, 0), TILES[kind])
    ]
    normal = np.stack((gx, -gy, np.ones_like(gx)), axis=2)
    normal /= np.linalg.norm(normal, axis=2, keepdims=True)
    return np.clip(rgb, 0, 255).astype("uint8"), np.rint((normal + 1) * 127.5).astype(
        "uint8"
    )


def generate(directory: Path):
    directory.mkdir(exist_ok=True, parents=True)
    for kind in TILES:
        for channel, pixels in zip(
            ("color", "normal"),
            texture(kind, 1024 if kind in ("brick", "slate") else 512),
        ):
            Image.fromarray(pixels).save(
                directory / f"{kind}_{channel}.png", compress_level=2
            )
