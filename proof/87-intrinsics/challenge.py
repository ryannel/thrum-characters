"""Known synthetic colour cast, side light and a specular spot for a stability test."""

import numpy as np
from PIL import Image
import sys, json
from fetch import ROOT
from sheet import srgb


def linear(a):
    return np.where(a < 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)


def grid(n, shape):
    src = ROOT.parents[1] / ".cache/take84" / n
    p = np.asarray(json.loads((src / "front.points.json").read_text())["points"])[
        [468, 473], :2
    ]
    p *= shape[1] / Image.open(src / "front.png").width
    scale = (p[1, 0] - p[0, 0]) / 62.5
    x, y = p.mean(0)
    return (
        (np.arange(shape[1])[None, :] - x) / scale,
        (np.arange(shape[0])[:, None] - y) / scale,
        scale,
    )


def perturb(n):
    folder = ROOT / n
    folder.mkdir(exist_ok=True, parents=True)
    source = Image.open(ROOT.parents[1] / "sources" / n / "front.png").convert("RGB")
    a = linear(np.array(source, dtype="f") / 255)
    x, y, _ = grid(n, a.shape)
    # Both multiplicative shading and additive radiance change. A new light
    # cannot undo the original direction. Only score perturbation sensitivity.
    key = 0.74 + 0.43 * np.tanh(-x / 31 - y / 120)
    glint = 0.063 * np.exp(-(((x + 28) / 24) ** 2) - ((y + 34) / 14) ** 2)
    b = a * key[:, :, None] * [1.07, 0.98, 0.90] + glint[:, :, None] * [1, 0.92, 0.78]
    out = Image.fromarray(np.uint8(np.round(np.clip(srgb(b), 0, 1) * 255)))
    dest = folder / "challenge.png"
    if dest.exists():
        if not np.array_equal(np.asarray(out), np.asarray(Image.open(dest))):
            raise ValueError("Different challenge in cache")
    else:
        out.save(dest)


if __name__ == "__main__":
    for n in sys.argv[1:]:
        perturb(n)
