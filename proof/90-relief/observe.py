"""Recover a band-limited height field from a registered camera-space normal observation."""

from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from scipy.interpolate import RBFInterpolator
from scipy.fft import dctn, idctn
import cv2, json, sys, time, os

os.environ["THRUM_OFFLINE"] = "1"
ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / ".cache/relief90"
sys.path.insert(0, str(ROOT / "pipeline"))
from base import unit, ramp
from landmarks import measure
from register import landmarks
from banana import sha
from clay.anchors import coordinates
from raster import read, sample, save
from take_build import DEV, TEST

STEP = 0.20
OFFSET = np.array([85.0, 100.0])


def prepare(n):
    src = ROOT / ".cache/surface80/sheets" / n / "137-clean"
    out = CACHE / n
    out.mkdir(exist_ok=True, parents=True)
    record = json.loads((src / "colour/review.json").read_text())
    normal = json.loads((src / "fields/normal.json").read_text())
    crops = [
        (k, record["cells"][i]["crop"])
        for k, i in [("front", 0), ("left45", 1), ("right45", 7)]
    ]
    for part, check, suffix in [
        ("colour/sheet.jpg", record, "-rgb"),
        ("fields/normal.png", normal, "-n"),
    ]:
        path = src / part
        if sha(path) != check["sha256"]:
            raise ValueError(n + " " + part)
        with Image.open(path) as a:
            if list(a.size) != record["size"]:
                raise ValueError("Sheet grid")
            for key, box in crops:
                dest = out / (key + suffix + ".png")
                if not dest.exists():
                    a.crop(box).convert("RGB").save(dest)
    measure([out / (key + "-rgb.png") for key, _ in crops])
    (out / "measure.json").write_text(
        json.dumps(dict(normal=normal["sha256"], colour=record["sha256"], crops=crops))
    )


def screened(gx, gy, valid, length, step=STEP):
    """Minimize squared forward difference residuals plus a zero-height screen."""
    div = np.zeros_like(gx, dtype="f")
    lam = (step / length) ** 2
    for axis, g in enumerate((gx, gy)):
        a, b = (
            (np.s_[:, :-1], np.s_[:, 1:])
            if axis == 0
            else (np.s_[:-1, :], np.s_[1:, :])
        )
        diff = (g[a] + g[b]) * (step * 0.5) * (valid[a] & valid[b])
        div[a] -= diff
        div[b] += diff
    dy, dx = [2 - 2 * np.cos(np.pi * np.arange(i, dtype="f") / i) for i in div.shape]
    return idctn(dctn(div) / (lam + dx[None, :] + dy[:, None]))


def field(n):
    start = time.monotonic()
    out = CACHE / n
    prepare(n)
    p = coordinates(landmarks(ROOT / ".cache/take84" / n), 62.5)[0]
    q, c, s = coordinates(landmarks(out, "front-rgb"), 62.5)
    normal = read(out / "front-n.png")
    # Estimate a smooth displacement on the portrait grid, avoiding a direct
    # measurement at every eyelash and the duplicated concave lip landmarks.
    indices = np.r_[0:468:3, 468, 473]
    warp = RBFInterpolator(p[indices], q[indices] - p[indices], smoothing=55)
    u, v = np.meshgrid(np.linspace(-85, 85, 86), np.linspace(100, -126, 114))
    displacement = warp(np.c_[u.ravel(), v.ravel()]).reshape(*u.shape, 2)
    x, y = np.meshgrid(np.arange(-85, 85, STEP), np.arange(100, -126, -STEP))
    disp = cv2.remap(
        displacement,
        np.float32((x + 85) / 2),
        np.float32((100 - y) / 2),
        cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    xy = np.stack((x, y), 2) + disp
    uvp = c + xy * [s, -s]
    a = sample(normal, uvp).astype("f")
    vec = unit((a - 127.5) * np.float32([-1, 1, 1]))
    valid = (a[:, :, 2] > 149) & (vec[:, :, 2] > 0.23)
    slope = vec[:, :, :2] * np.float32([-1, 1]) / np.maximum(0.4, vec[:, :, 2:])
    # Ask the normal observation only for local deviations. Suppress the
    # silhouette, mouth aperture, conjunctiva and occluded rear pixels.
    folded = screened(slope[:, :, 0], slope[:, :, 1], valid, 3.8)
    fine = screened(slope[:, :, 0], slope[:, :, 1], valid, 0.77)
    border = cv2.distanceTransform(valid.astype("uint8"), cv2.DIST_L2, 5) * STEP
    lid = np.hypot((abs(x) - 31.25) / 16.0, y / 7.5)
    lips = np.hypot(x / 22, (y - p[13, 1]) / 4.6)
    weight = (
        ramp(0.3, 5.0, border)
        * ramp(69, 50, abs(x))
        * ramp(-103, -77, y)
        * ramp(84, 56, y)
        * ramp(0.73, 1.34, lid)
        * ramp(0.45, 1.11, lips)
    )
    z = weight * (0.60 * np.clip(folded, -1.7, 1.7) + 0.40 * fine)
    # The point field is referenced to the original frontal eye midpoint, in mm.
    np.savez(
        out / "relief.npz",
        z=z.astype("f"),
        mask=weight.astype("f"),
        normal=vec,
        uvp=uvp.astype("f"),
    )
    board = Image.new("RGB", (1280, 438), "#223344")
    sy, sx = np.gradient(z, STEP)
    field = unit(np.stack([-sx, sy, np.ones_like(z)], 2))

    def light(k):
        return (
            np.clip(0.46 + 0.55 * (field @ unit(np.array([k, 0.45, 0.18]))), 0, 1) * 255
        )

    for i, img in enumerate(
        [sample(read(out / "front-rgb.png"), uvp), a, light(-1), light(1)]
    ):
        board.paste(
            Image.fromarray(np.uint8(img)).resize((320, 425), Image.Resampling.LANCZOS),
            (320 * i, 12),
        )
    board.save(out / "observed.jpg", quality=95)
    print(
        n,
        round(time.monotonic() - start, 2),
        np.percentile(z[weight > 0.8], [1, 50, 99]).round(3),
        flush=True,
    )


if __name__ == "__main__":
    for n in sys.argv[1:]:
        if n not in DEV + TEST:
            raise ValueError(n)
        field(n)
