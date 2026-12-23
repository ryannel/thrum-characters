"""Private, matched input and model predictions. No network."""

from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
import sys
from fetch import ROOT


def srgb(a):
    return np.where(
        a < 0.0031308, 12.92 * a, 1.055 * np.maximum(a, 0) ** (1 / 2.4) - 0.055
    )


def sheet(names, dst):
    size = 220
    cols = ["Portrait", "Appearance", "Lighting", "Roughness", "Shading", "Residual x4"]
    grid = Image.new("RGB", (size * len(cols), size * len(names) + 32), "#223344")
    for i, k in enumerate(cols):
        ImageDraw.Draw(grid).text((i * size + 10, 7), k, font_size=15)
    for i, n in enumerate(names):
        a, b = [np.load(ROOT / n / (k + ".npz")) for k in ("appearance", "lighting")]
        img = Image.open(ROOT.parents[1] / "sources" / n / "front.png").convert("RGB")
        maps = [
            a["albedo"],
            srgb(b["albedo"]),
            a["material"][:, :, 0],
            srgb(b["shading"]),
            srgb(b["residual"] * 4),
        ]
        for j, image in enumerate(
            [img] + [Image.fromarray(np.uint8(255 * np.clip(m, 0, 1))) for m in maps]
        ):
            grid.paste(
                image.resize((size, size), Image.Resampling.LANCZOS),
                (size * j, 32 + size * i),
            )
    grid.save(ROOT / dst, quality=95)


if __name__ == "__main__":
    sheet(sys.argv[2:], sys.argv[1])
