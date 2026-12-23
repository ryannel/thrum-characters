"""Cross-light consistency and transfer of measured portrait contrast."""

import cv2, json, sys
import numpy as np
from PIL import Image, ImageDraw
from fetch import ROOT
from sheet import srgb
from challenge import grid, linear


def blur(a, r):
    return cv2.GaussianBlur(a, (0, 0), r)


def resize(a, shape):
    return cv2.resize(a, shape[:2][::-1], interpolation=cv2.INTER_CUBIC)


def exposure(a):
    return np.log2(0.012 + linear(a) @ np.array([0.2126, 0.7152, 0.0722], dtype="f"))


def candidates(n, changed=False, res=768):
    folder = ROOT / n
    src = (
        folder / "challenge.png"
        if changed
        else ROOT.parents[1] / "sources" / n / "front.png"
    )
    img = Image.open(src).convert("RGB")
    if res:
        img = img.resize((res, res), Image.Resampling.LANCZOS)
    img = np.asarray(img, dtype="f") / 255
    x, y, s = grid(n, img.shape)
    prefix = "challenge-" if changed else ""
    base = np.load(folder / (prefix + "appearance.npz"))
    light = np.load(folder / (prefix + "lighting.npz"))
    app = np.clip(resize(base["albedo"], img.shape), 0, 1)
    lit = srgb(np.clip(resize(light["albedo"], img.shape), 0, 1))
    geom = img.shape
    # Matched broad luminance correction in study 84.
    small = cv2.resize(img, (384, 384), interpolation=cv2.INTER_AREA)
    coarse = resize(blur(small, max(2.0, s * 62.5 * 384 / geom[1] * 0.19)), geom)
    patch = np.array([[-0.54, 0.46], [0.54, 0.46], [0, -0.49]]) * 62.5
    i, j = (
        np.array([np.argmin(abs(x - a)) for a, b in patch]),
        np.array([np.argmin(abs(y - b)) for a, b in patch]),
    )
    mid = np.median(img[j, i], axis=0)
    old = (
        img
        * np.clip(
            (mid.mean() + 1 / 255) / (coarse.mean(2, keepdims=True) + 1 / 255),
            0.70,
            1.42,
        )
        ** 0.67
    )
    pigment = 0.63 * app + 0.37 * lit
    # Estimate only the low-frequency correction from learned albedo.
    # Combine a channel-wise field at 5 mm with luma correction at 1.8 mm.
    # Limit inverse gain in occlusions. Keep the original spatial detail.
    ratio = np.log(0.05 + pigment) - np.log(0.05 + img)
    large = blur(ratio, 5 * s)
    mid = blur(ratio.mean(2), 1.85 * s)
    correction = 0.77 * large + 0.23 * blur(ratio, 1.85 * s)
    correction += 0.78 * (mid - correction.mean(2))[:, :, None]
    residual = (img + 0.05) * np.exp(correction.clip(-0.59, 0.77)) - 0.05
    # A complementary reconstruction preserves fewer original gradients.
    fused = 0.76 * residual + 0.24 * pigment
    return {
        k: np.clip(a, 0, 1)
        for k, a in zip(
            ["Front", "Control", "Appearance", "Lighting", "Blend", "Gain", "Hybrid"],
            [img, old, app, lit, pigment, residual, fused],
        )
    }


def evaluate(n, res=768):
    a, b = candidates(n, res=res), candidates(n, True, res=res)
    x, y, s = grid(n, a["Front"].shape)
    mask = (x / 54) ** 2 + ((y + 1) / 70) ** 2 < 1
    mask &= (np.hypot((abs(x) - 31.25) / 18, y / 11) > 1) & (
        np.hypot(x / 22, (y - 63) / 13) > 1
    )
    detail_mask = mask & (np.hypot(x / 19, (y - 24) / 14) > 1) & (y < 45)

    def detail(img):
        e = exposure(img)
        return (e - blur(e, 1.04 * s))[detail_mask]

    ref = detail(a["Front"])
    out = {}
    board = Image.new("RGB", (222 * len(a), 32 + 222 * 3), "#223344")
    for i, k in enumerate(a):
        u, v = a[k], b[k]
        d = exposure(u) - exposure(v)
        dev = d - np.median(d[mask])
        r = detail(u)
        out[k] = dict(
            rgb=round(float(abs(u - v)[mask].mean() * 255), 3),
            ev=round(float(abs(dev[mask]).mean()), 4),
            contrast=round(float(ref @ r / (ref @ ref)), 4),
            correlation=round(float(np.corrcoef(ref, r)[0, 1]), 4),
        )
        ImageDraw.Draw(board).text(
            (i * 222 + 8, 7), k + " " + str(out[k]["ev"]) + " EV", font_size=14
        )
        for j, t in enumerate((u, v, 0.5 + 0.74 * dev)):
            board.paste(
                Image.fromarray(np.uint8(255 * np.clip(t, 0, 1))).resize(
                    (222, 222), Image.Resampling.LANCZOS
                ),
                (i * 222, 32 + j * 222),
            )
    suffix = "" if res == 768 else "-" + str(res)
    (ROOT / n / ("sensitivity" + suffix + ".json")).write_text(
        json.dumps(out, indent=2)
    )
    board.save(ROOT / n / ("compare" + suffix + ".jpg"), quality=95)
    return out


if __name__ == "__main__":
    import os

    rows = [evaluate(n, int(os.getenv("RES", 768))) for n in sys.argv[1:]]
    for k in rows[0]:
        print(
            k,
            {m: round(float(np.mean([r[k][m] for r in rows])), 4) for m in rows[0][k]},
        )
