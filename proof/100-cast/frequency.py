"""What spatial information actually survives an edit of a neutral portrait?

Fit a low-band warp from landmarks and broad intensity variations. Measure
fine-band agreement only after the fit. Diagnostic evidence, not pore identity.
"""

from portraits import aligned
from cache100 import REVIEW, write
from sheet import board, save
from PIL import Image
import numpy as np
from scipy.interpolate import RBFInterpolator
import cv2
import argparse

SIZE = (1152, 1408)
IPD = 400.0
ZONES = {
    "forehead": (151, 70),
    "left cheek": (50, 63),
    "right cheek": (280, 63),
    "left lid": (119, 62),
    "right lid": (348, 62),
    "glabella": (9, 53),
}


def blur(y, s):
    return cv2.GaussianBlur(y, (0, 0), s)


def remap(img, p):
    return cv2.remap(
        img, p.astype("f"), None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )


def warp(a, b):
    # The moving target never contributes fine detail to the registration.
    h, w = a["grey"].shape
    grid = np.stack(np.meshgrid(np.arange(w), np.arange(h)), axis=2).astype("f")
    if a is b:
        return grid
    p, q = a["points"][:468], b["points"][:468]
    valid = np.linalg.norm(q - p, axis=1) < 85.0
    if valid.sum() < 350:
        raise ValueError("Compare only near frontal views")
    interp = RBFInterpolator(p[valid], (q - p)[valid], smoothing=64.0**2)
    uv = grid[::8, ::8] + 3.5
    delta = interp(uv.reshape(-1, 2)).reshape(uv.shape)
    field = grid + cv2.resize(delta, (w, h), interpolation=cv2.INTER_CUBIC)

    def coarse(image):
        return cv2.resize(
            blur(image, 5.0), (w // 4, h // 4), interpolation=cv2.INTER_AREA
        ).astype("u1")

    one = coarse(a["grey"])
    two = coarse(remap(b["grey"], field))
    options = dict(
        pyr_scale=0.5,
        levels=2,
        winsize=17,
        iterations=4,
        poly_n=7,
        poly_sigma=1.5,
        flags=0,
    )
    fwd = cv2.calcOpticalFlowFarneback(one, two, None, **options)
    back = cv2.calcOpticalFlowFarneback(two, one, None, **options)
    err = fwd + remap(back, grid[: h // 4, : w // 4] + fwd)
    win = np.exp(-np.sum(err**2, axis=2) / 1.8) * np.exp(-np.sum(fwd**2, axis=2) / 16.0)
    move = blur(fwd * win[:, :, None], 3.0)
    return remap(
        field, grid + 4 * cv2.resize(move, (w, h), interpolation=cv2.INTER_CUBIC)
    )


def plate(k):
    item = aligned(k, size=SIZE, ipd=IPD)
    if abs(item["R"][0]) > 14:
        raise ValueError("Need a neutral front view")
    item["grey"] = cv2.cvtColor(np.array(item["image"]), cv2.COLOR_RGB2GRAY).astype("f")
    return item


def contrast(g):
    log = np.log(np.maximum(g, 24))
    fs = [blur(log, s) for s in (0.55, 1.65, 4.95, 14.85)]
    return np.stack([a - b for a, b in zip(fs, fs[1:])], axis=2)


def band(a, b):
    a0 = a.reshape(-1, 3)
    b0 = b.reshape(-1, 3)
    a0 = a0 - a0.mean(0)
    b0 = b0 - b0.mean(0)
    a, b = [np.sqrt((s * s).mean(0)) for s in (a0, b0)]
    corr = (a0 * b0).mean(0) / np.maximum(1e-8, a * b)
    return dict(
        corr=corr.round(4).tolist(),
        ratio=(b / np.maximum(a, 1e-8)).round(4).tolist(),
        rms=b.round(6).tolist(),
    )


def matched(before, value, x, y, radius, shift=12):
    """Use only the middle band to locate each window, score other bands separately."""
    h = radius
    k = h + shift
    patch = before[y - h : y + h, x - h : x + h]
    search = value[y - k : y + k, x - k : x + k]
    if search.shape[:2] != (2 * k, 2 * k):
        raise ValueError("Check window")
    where = cv2.matchTemplate(search[:, :, 1], patch[:, :, 1], cv2.TM_CCOEFF_NORMED)
    i, j = np.unravel_index(where.argmax(), where.shape)
    match = search[i : i + 2 * h, j : j + 2 * h]
    report = band(patch, match)
    report["translation"] = [int(j - shift), int(i - shift)]
    report["at_bound"] = bool(abs(j - shift) == shift or abs(i - shift) == shift)
    return report


def entry(source, target):
    field = warp(source, target)
    y = remap(target["grey"], field)
    before = contrast(source["grey"])
    value = contrast(y)
    zones = {}
    for name, (idx, r) in ZONES.items():
        x, y0 = np.rint(source["points"][idx]).astype(int)
        at = (slice(y0 - r, y0 + r), slice(x - r, x + r))
        zones[name] = matched(before, value, x, y0, r)
        zones[name]["unshifted"] = band(before[at], value[at])
    x, y0 = source["points"][473].round().astype(int)
    at = (slice(y0 - 99, y0 + 315), slice(x - 170, x + 244))
    row = [Image.fromarray(remap(np.array(target["image"]), field)[at])]
    for u, gain in enumerate([8.0, 7.0, 4.0]):
        a = value[at][:, :, u]
        view = np.clip(0.5 + gain * a, 0, 1)
        row.append(Image.fromarray((255 * view).astype("u1")).convert("RGB"))
    return row, dict(
        areas=zones,
        median={
            k: np.median([item[k] for item in zones.values()], 0).round(4).tolist()
            for k in ("corr", "ratio")
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("label")
    cli.add_argument("source")
    cli.add_argument("keys", nargs="+")
    a = cli.parse_args()
    base = plate(a.source)
    rows = []
    log = {}
    for key in [a.source, *a.keys]:
        pictures, log[key] = entry(base, base if key == a.source else plate(key))
        rows.append(pictures)
        print(key, log[key]["median"])
    save(
        board(
            rows,
            [[n, "Fine", "Mid", "Broad"] for n in log],
            "Nessa     /     Detail at a common scale",
            410,
        ),
        a.label,
    )
    write(REVIEW / (a.label + ".json"), log)
