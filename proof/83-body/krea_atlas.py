"""A single skin signal from Ciara, seen in registered Krea cameras.

The frontal freckles come from hair-free selections on the registered
concept. Only differences from local light are retained. The rear surface
uses a seeded texture estimate. Keep this layer and its masks separate
from shape, measured colour and independently generated photographs.
"""

from functools import lru_cache
import cv2
import numpy as np
from PIL import Image
from krea_camera import INPUT, CAMERAS, project, raster, interp
from krea_register import EYES, ANCHOR, SPAN
from krea_project import filled, displacement
from krea_series import native, smooth, digest, bank, OUT
from krea_refit import adjusted
from krea_review import TARGET, verify
from h3 import PORTRAIT


@lru_cache(maxsize=1)
def concept():
    path = INPUT / "studylevel.png"
    # Check the anchored, levelled original against a prior capture receipt.
    if digest(TARGET) != PORTRAIT or verify("labframe")["inputs"][path.name] != digest(
        path
    ):
        raise ValueError("Check Ciara input and roll")
    with Image.open(path) as src:
        img = np.asarray(src.convert("RGB"))
    if img.shape != (1280, 1024, 3):
        raise ValueError("Check roll")
    y, x = np.indices(img.shape[:2], dtype="f")
    alpha = np.zeros_like(y)
    # Interior skin only. The eyebrow hairline and the eyelid are close to
    # these windows. Preserve distance to them even at the feathered border.
    for a, b, w, h in (
        (484, 409, 110, 53),
        (484, 371, 76, 37),
        (353, 705, 57, 40),
        (678, 702, 48, 37),
        (347, 749, 43, 51),
        (688, 747, 42, 37),
        (506, 627, 25, 55),
        (507, 654, 37, 42),
    ):
        alpha = np.maximum(
            alpha, smooth((1 - ((x - a) / w) ** 2 - ((y - b) / h) ** 2) / 0.67)
        )
    gray = cv2.cvtColor(img.astype("f"), cv2.COLOR_RGB2GRAY)
    # Remove exposure gradients. A ratio retains comparable contrast on the
    # dark and bright cheeks. A small roll-off attenuates individual grain.
    low = cv2.GaussianBlur(gray, (0, 0), 6.2)
    hi = cv2.GaussianBlur(gray, (0, 0), 0.55) - low
    band = np.clip(hi * (184.0 / np.clip(low, 110.0, 220.0)), -19.0, 12.0).astype("f")
    # Keep spot positions and limit dark-side grain on the left cheek.
    energy = np.sqrt(cv2.GaussianBlur(band * band, (0, 0), 9))
    band *= np.clip(3.35 / np.maximum(energy, 0.01), 0.32, 1.15)
    if gray[alpha > 0].min() < 70:
        raise ValueError("Recheck skin selection")
    return band, alpha, img


@lru_cache(maxsize=1)
def hidden():
    """Estimate unobserved skin with a fixed soft overlap of real skin samples."""
    band, alpha, _ = concept()
    side = 64
    possible = cv2.erode(np.uint8(alpha > 0.62), np.ones((side + 2, side + 2), "uint8"))
    row, col = np.where(possible > 0)
    if not len(row):
        raise ValueError("No suitable skin donors")
    rng = np.random.default_rng(707)
    fade = np.sin(np.pi * (np.arange(side, dtype="f") + 0.5) / side)
    weights = fade[:, None] * fade[None, :]
    size = 2048
    layer = np.zeros((size + side * 2, size + side * 2), dtype="f")
    mass = np.zeros_like(layer)
    for y in range(0, size + side, side // 2):
        for x in range(0, size + side, side // 2):
            idx = int(rng.integers(len(row)))
            i, j = row[idx] - side // 2, col[idx] - side // 2
            patch = np.rot90(band[i : i + side, j : j + side], int(rng.integers(4)))
            if rng.random() < 0.5:
                patch = patch[::-1]
            layer[y : y + side, x : x + side] += weights * (patch - patch.mean())
            mass[y : y + side, x : x + side] += weights**2
    interior = np.s_[side : side + size, side : side + size]
    return np.float32((layer[interior] / np.sqrt(mass[interior])).copy())


def sample(source, columns, rows):
    length = len(columns)

    def rect(v):
        return np.pad(np.float32(v), (0, (-length) % 1024)).reshape(-1, 1024)

    return cv2.remap(
        source,
        rect(columns),
        rect(rows),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    ).ravel()[:length]


def surface(points, normals):
    # Triangle points remain in the common model coordinates, regardless
    # of whether the projected guide has been adjusted at the front.
    x, y, z = points.T
    weights = np.abs(normals) ** 4
    weights /= np.sqrt(np.maximum(0.001, (weights**2).sum(1, keepdims=True)))
    cam = project("front", True)[0]
    dx, dy = displacement(x, y, False)
    pitch = 0.25 * cam.scale * ANCHOR[2] / SPAN
    col = (
        (x + dx) * pitch
        + (0.25 * cam.offset[0] - 0.5 - EYES[0]) * ANCHOR[2] / SPAN
        + ANCHOR[0]
    )
    row = (
        -(y + dy) * pitch
        + (0.25 * cam.offset[1] - 0.5 - EYES[1]) * ANCHOR[2] / SPAN
        + ANCHOR[1]
    )
    measured, alpha, _ = concept()
    donor = sample(measured, col, row)
    mask = (
        sample(alpha, col, row)
        * smooth((z - 0.94) / 0.29)
        * smooth((normals[:, 2] - 0.1) / 0.45)
    )
    # Match the front sample pitch in all three coordinate planes.
    outside = np.zeros_like(mask)
    for i, (u, v) in enumerate(((z, 7.3 - y), (x, z), (x, 7.3 - y))):
        outside += weights[:, i] * sample(hidden(), u * pitch + 964, v * pitch + 1128)
    # Lighter pigmentation at the neck and behind the ears. There is no
    # discrete scalp cutoff and the blend is fixed in object space.
    amount = 0.48 + 0.19 * smooth((y - 6.15) / 1.56)
    estimated = outside * amount
    donor *= 0.66
    mass = np.sqrt((1 - mask) ** 2 + mask**2)
    return ((estimated * (1 - mask) + donor * mask) / mass).astype("f"), mask.astype(
        "f"
    )


def camera_map(v, w, fit=True):
    if v not in CAMERAS or w < 256 or w % 16:
        raise ValueError("Check portrait frame")
    xyz, faces, normals = filled()
    coords = adjusted()[0] if fit else xyz
    camera = project(v, True)[0]
    q = camera.project(coords)
    x, y, a, b = native(v)
    q[:, :2] = (q[:, :2] - [x, y]) * w / (a - x)
    h = w * 5 // 4
    ids, bc, _ = raster(q, faces, w, h)
    layer = np.zeros((h, w), dtype="f")
    mask = np.zeros_like(layer)
    used = np.zeros_like(layer)
    for r in range(0, h, 192):
        key = np.s_[r : r + 192]
        ok = ids[key] >= 0
        if not ok.any():
            continue
        triangles = ids[key][ok]
        p = interp(xyz, faces, triangles, bc[key][ok])
        n = interp(normals, faces, triangles, bc[key][ok])
        sel = (p[:, 1] > 5.98) & (abs(p[:, 0]) < 0.94)
        if not np.any(sel):
            continue
        rows, cols = np.where(ok)
        xy = (rows[sel] + r, cols[sel])
        tex, direct = surface(p[sel], n[sel])
        facing = n[sel] @ camera.R[2]
        known = smooth((p[sel, 1] - 5.98) / 0.5) * smooth((facing - 0.08) / 0.4)
        layer[xy] = tex
        mask[xy] = direct
        used[xy] = known
    return layer, mask, used


def check():
    tex, alpha, img = concept()
    keep = np.where(alpha[:, :, None] > 0, img, 185)
    Image.fromarray(keep.astype("uint8")).save(OUT / "donor.png")
    result = {}
    for v in CAMERAS:
        field, visible, weight = camera_map(v, 768)
        if not np.isfinite(field).all():
            raise ValueError(v)
        measured = visible * weight
        if v == "rear" and measured.max() > 0.01:
            raise ValueError("Projection on back")
        result[v] = dict(
            source=int((measured > 0.5).sum()),
            estimated=int(((weight > 0.5) & (measured <= 0.5)).sum()),
        )
        rgb = np.full((*field.shape, 3), [34, 37, 39], dtype="f")
        rgb += ((np.float32([186, 153, 140]) + field[:, :, None] * 5) - rgb) * weight[
            :, :, None
        ]
        rgb[:, :, 1] += measured * 58
        Image.fromarray(np.uint8(np.clip(rgb, 0, 255))).save(
            OUT / ("signal" + v + ".png")
        )
        print(v, result[v], flush=True)
    (OUT / "skin-source.json").write_bytes(bank.encode(result))


if __name__ == "__main__":
    check()
