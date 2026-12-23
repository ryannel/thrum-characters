"""Measure profile shape against two unused generated views. Pixel grid in millimetres."""

import json, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from scipy.fft import dctn, idctn
import cv2

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "pipeline"))
from raster import raster, interp
from base import unit, normals, triangles

CACHE = ROOT / ".cache/shape85"
Y = np.arange(-65.0, 58.0, 0.5)


def integrate(z, n, valid, step, band=6.0):
    """Solve screened Poisson in a cosine basis for a *correction* to depth.
    A nonzero screen fixes DC. Zero flux residual across missing observations.
    """
    div = np.zeros_like(z)
    lam = (step / band) ** 2
    for axis in (0, 1):
        a, b = (
            ((slice(None, -1), slice(None)), (slice(1, None), slice(None)))
            if axis == 0
            else ((slice(None), slice(None, -1)), (slice(None), slice(1, None)))
        )
        avg = 0.5 * (n[a] + n[b])
        slope = -avg[..., 1 - axis] / np.maximum(0.28, -avg[..., 2])
        dz = (z[b] - z[a]) / step
        good = valid[a] & valid[b] & (abs(dz) < 3) & (avg[..., 2] < -0.28)
        correction = np.where(good, np.clip(slope - dz, -0.8, 0.8) * step, 0.0)
        div[a] -= correction
        div[b] += correction
    y, x = [2 - 2 * np.cos(np.pi * np.arange(s) / s) for s in z.shape]
    return z + idctn(dctn(div) / (lam + y[:, None] + x[None, :]))


def front(name, version):
    data = np.load(CACHE / name / f"moge{version}.npz")
    pts = data["points"]
    ref = ROOT / ".cache/take84" / name
    xy = np.array(json.loads((ref / "front.points.json").read_text())["points"])[:, :2]
    xy *= pts.shape[1] / Image.open(ref / "front.png").width
    ix = xy[[468, 473]]
    step = 62.5 / (ix[1, 0] - ix[0, 0])
    x, y = ix.mean(0)
    rows, cols = np.indices(pts.shape[:2])
    z = pts[:, :, 2]
    eye = z[tuple(ix.round().astype(int).T[::-1])].mean()
    z = (eye - z) * data["intrinsics"][0, 0] * pts.shape[1] * step / eye
    mask = data["mask"] & (z > -105) & (z < 70)
    return (cols - x) * step, (y - rows) * step, z, mask, data["normal"], step


def profile(v, f):
    # Rasterize triangles rather than sampling vertices. Sparse cages
    # otherwise appear to have holes between adjacent rows of loops.
    hit, _, depth = raster(v * [3, -2, 1] + [129, 220, 0], triangles(f), 258, 440)
    good = (hit >= 0).any(1)
    return align((np.flatnonzero(good) - 220) / 2, depth.max(1)[good])


def align(y, z):
    # Nose peak registers translation only. No scaling from either side contour.
    valid = (y > 11) & (y < 52)
    apex = np.flatnonzero(valid)[np.argmax(z[valid])]
    return np.interp(Y + y[apex], y, z) - z[apex]


def references(name, only_left=False):
    folder = ROOT / ".cache/surface80/sheets" / name / "137-clean/colour"
    sheet = Image.open(folder / "sheet.jpg")
    info = json.loads((folder / "review.json").read_text())
    output = []
    for i, side in [(2, "left"), (6, "right")]:
        if only_left and i == 6:
            break
        crop = sheet.crop(info["cells"][i]["crop"]).convert("RGB")
        arr = np.array(crop)
        cam = json.loads(
            (folder.parent / "verified" / f"{side}-input.json").read_text()
        )["camera"]
        mask = arr.min(2) < 209
        if i == 6:
            mask = mask[:, ::-1]
        rows = np.flatnonzero(mask.any(1))
        x = -mask[rows].argmax(1) / cam["scale"]
        y = (rows - cam["offset"][1]) / cam["scale"]
        output.append((align(y, ndi.median_filter(x, 7)), crop))
    return output


def render(v, f, yaw, pitch, light):
    from scipy.spatial.transform import Rotation

    r = Rotation.from_euler("yx", [yaw, pitch], degrees=True).as_matrix()
    q = (v + [0, 10, 19]) @ r.T
    normal = normals(q, f)
    tri = triangles(f)
    hit, b, _ = raster(q * [1.78, -1.78, 1] + [150, 183, 0], tri, 300, 370)
    mask = hit >= 0
    n = unit(interp(normal, tri, hit[mask], b[mask]))
    color = np.zeros((370, 300, 3)) + [35, 43, 51]
    key = np.maximum(0, n @ unit(np.array([light, 0.52, 0.52])))
    rim = np.maximum(0, n @ unit(np.array([-light, 0.2, -0.54])))
    color[mask] = np.sqrt(0.125 + 0.74 * key[:, None] + 0.26 * rim[:, None]) * [
        237,
        215,
        191,
    ]
    return Image.fromarray(color.clip(0, 255).astype("uint8"))


def grid(x, y, z, mask):
    v = np.stack([x, y, z], -1).reshape(-1, 3)
    a = np.arange(len(v)).reshape(x.shape)
    f = np.stack([a[:-1, :-1], a[1:, :-1], a[1:, 1:], a[:-1, 1:]], -1).reshape(-1, 4)
    f = f[mask.ravel()[f].all(1) & (np.ptp(v[f, 2], axis=1) < 4)]
    i, t = np.unique(f, return_inverse=True)
    return v[i], t.reshape(-1, 4)


def baseline(name):
    data = np.load(ROOT / ".cache/take84" / name / "body.npz")
    v = data["v"] * 1000
    origin = np.r_[0.0, v[[6785, 6828], 1:].mean(0)]
    v -= origin
    f = data["f"]
    return v, f[(v[f, 1].max(1) > -129)]


def compare(name):
    inputs = references(name)
    sheet = Image.new("RGB", (1500, 782), "#232b33")
    draw = ImageDraw.Draw(sheet)
    for i, (_, im) in enumerate(inputs):
        im.thumbnail((300, 370))
        sheet.paste(im, (0, 42 + 370 * i))
    x, y, z, m, n, s = front(name, 3)
    integrated = integrate(z, n, m, s)
    np.savez(CACHE / name / "field.npz", x=x, y=y, z=integrated, valid=m)
    candidates = {
        "Control": baseline(name),
        "MoGe 2": grid(*front(name, 2)[:4]),
        "MoGe 3": grid(x, y, z, m),
        "Depth + slopes": grid(x, y, integrated, m),
    }
    result = {}
    for i, (label, (v, f)) in enumerate(candidates.items(), 1):
        outline = profile(v, f)
        values = [round(float(abs(outline - target).mean()), 3) for target, _ in inputs]
        result[label] = values
        draw.text(
            (i * 300 + 12, 12),
            label + "    " + str(values) + " mm",
            fill="#e8cc9a",
            font_size=15,
        )
        for k, angles in enumerate([(33, -8, -0.72), (-68, 9, 0.78)]):
            sheet.paste(render(v, f, *angles), (i * 300, 42 + k * 370))
    draw.text(
        (12, 12), name.title() + "   /   withheld profiles", fill="white", font_size=16
    )
    sheet.save(CACHE / name / "compare.jpg", quality=93)
    (CACHE / name / "metrics.json").write_text(json.dumps(result, indent=2))
    print(name, result, flush=True)


if __name__ == "__main__":
    for name in sys.argv[1:]:
        compare(name)
