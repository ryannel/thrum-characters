"""Private experimental projection of the preserved portrait band onto the editable rig."""

from pathlib import Path
import numpy as np
import cv2, sys
from scipy.ndimage import distance_transform_edt
from evaluate import candidates, exposure
from fetch import ROOT

REPO = ROOT.parents[1]
sys.path.insert(0, str(REPO / "pipeline"))
from base import triangles, ramp, unit
from take_build import DEV, TEST, build
from conform import islands
from raster import save, sample, interp, raster
from orbital import RINGS
import take_eyes


def layout(uv, ft, tag):
    """Allocate more texels to the head, keeping all other islands distinct."""
    head = np.unique(ft[tag == 0])
    other = np.unique(ft[tag != 0])
    if len(np.intersect1d(head, other)):
        raise ValueError("Connected islands")
    a = uv.copy()
    a[head] = 0.008 + (uv[head] - uv[head].min(0)) / np.ptp(uv[head], axis=0) * [
        0.64,
        0.984,
    ]
    a[other] = [0.661, 0.008] + uv[other] * [0.33, 0.984]
    return a


def remove_globes(img, p, center, px):
    """Extend adjacent lid pigment over the aperture in the projected image."""
    mask = np.zeros(img.shape[:2], "uint8")
    for upper, lower, _ in RINGS:
        contour = upper + lower[-2:0:-1]
        q = np.int32(np.round(center + p[contour] * [px, -px]))
        cv2.fillPoly(mask, [q], 1)
    rad = max(1, int(round(0.45 * px)))
    mask = cv2.dilate(mask, np.ones((rad * 2 + 1, rad * 2 + 1), "uint8"))
    iy, ix = distance_transform_edt(mask, return_distances=False, return_indices=True)
    blur = cv2.GaussianBlur(img[iy, ix], (0, 0), 0.55 * px)
    alpha = cv2.GaussianBlur(mask.astype("f"), (0, 0), 0.28 * px)[:, :, None]
    return img + (blur - img) * alpha


def bake(doc, out, skin, origin, center, px, p):
    doc.g["asset"]["extras"].update(study="87", material="marigold-band-research")
    name = out.name
    size = 3072
    data = candidates(name, res=1536)
    factor = 1536 / cv2.imread(str(out / "front.png")).shape[1]
    center = center * factor
    px *= factor
    img = remove_globes(data["Hybrid"], p, center, px)
    del data
    save(out / "corrected.png", img * 255)
    raw = np.load(out / "appearance.npz")["material"][:, :, 0]
    rough = cv2.GaussianBlur(raw, (0, 0), 2)
    # Anchor body tone to broad cheek/forehead patches, far from beard, eyes and nostrils.
    x, y = np.meshgrid(np.arange(-7, 8), np.arange(-5, 6))
    patches = np.vstack(
        [
            np.c_[x.ravel() + i, y.ravel() + j]
            for i, j in [(-35, -19), (35, -19), (0, 36)]
        ]
    )
    uvp = center + patches * [px, -px]
    base = np.median(sample(img, uvp), axis=0)
    rough_mid = np.median(sample(rough, uvp / 2))
    f, ft, tag = islands()
    if not np.array_equal(f, skin.f):
        raise ValueError("Changed body topology")
    skin.uv = layout(skin.uv, ft, tag)
    # Occupied triangles in the head island only. All other surfaces get a
    # uniform inferred colour until there is independent evidence.
    tri = triangles(f[tag == 0])
    uv = skin.uv * [size, -size] + [-0.5, size - 0.5]
    hit, b, _ = raster(np.c_[uv, np.zeros(len(uv))], triangles(ft[tag == 0]), size)
    m = hit >= 0
    q = interp(skin.v, tri, hit[m], b[m]) * 100 - origin
    x, y, z = q.T
    # Suppress silhouette contamination with a portrait hull and a broad
    # rolloff in object space. The z term rejects projected rear surfaces.
    confidence = np.zeros(img.shape[:2], "uint8")
    hull = cv2.convexHull(np.int32(np.round(center + p[:468] * [px, -px])))
    cv2.fillConvexPoly(confidence, hull, 1)
    inside = cv2.distanceTransform(confidence, cv2.DIST_L2, 5) / px
    uvp = center + q[:, :2] * [px, -px]
    # Protect brow ridges, nose and lips from discontinuities at sharp tangents.
    weight = (
        ramp(-58, -10, z)
        * ramp(69, 51, abs(x))
        * ramp(-112, -73, y)
        * ramp(89, 52, y)
        * ramp(0.3, 8.0, sample(inside, uvp))
    )
    tone = sample(img, uvp)
    rough_val = sample(rough, uvp / 2)
    oil = 0.07 * np.exp(-((x / 22) ** 2) - ((y + 15) / 44) ** 2) + 0.052 * np.exp(
        -((x / 37) ** 2) - ((y - 39) / 22) ** 2
    )
    rw = 0.56 + np.clip(0.6 * (rough_val - rough_mid), -0.10, 0.1) - oil
    colour = np.empty((size, size, 3), "f")
    colour[:] = base
    colour[m] = base + (tone - base) * weight[:, None]
    orm = np.full_like(colour, [1, 0.57, 0])
    orm[m, 1] = 0.57 + weight * (rw - 0.57)
    # Derive a faint, explicitly inferred high-frequency slope. No measured
    # depth at pore scale. Work in the final texture chart to get tangent signs.
    value = exposure(colour)
    high = value - cv2.GaussianBlur(value, (0, 0), 2.3)
    dy, dx = np.gradient(cv2.GaussianBlur(high, (0, 0), 0.68))
    normal = unit(np.stack([-0.60 * dx, 0.60 * dy, np.ones_like(dx)], -1))
    # Fill the head's gutters over a small distance only. Protect all other islands.
    for a in [colour, orm, normal]:
        tm = cv2.dilate(m.astype("uint8"), np.ones((17, 17), "uint8")).astype(bool) & ~m
        # Flat base colour already extends continuously into all exterior gutters.
        # Small internal holes can be visible on a moving lid.
        iy, ix = np.nonzero(tm)
        for _ in range(3):
            a[iy, ix] = cv2.blur(a, (5, 5))[iy, ix]
    mouth, _, _ = raster(np.c_[uv, np.zeros(len(uv))], triangles(ft[tag == 1]), size)
    oral = cv2.dilate((mouth >= 0).astype("uint8"), np.ones((5, 5), "uint8")) > 0
    colour[oral] = [0.21, 0.055, 0.064]
    orm[oral, 1] = 0.41
    save(out / "skin.png", colour * 255 + 0.5)
    save(out / "rough.png", orm * 255 + 0.5)
    save(out / "slope.png", np.clip(0.5 + 0.5 * normal, 0, 1) * 255 + 0.5)
    doc.material(
        "Skin",
        [1] * 3,
        1,
        dict(base=out / "skin.png", orm=out / "rough.png", normal=out / "slope.png"),
    )


if __name__ == "__main__":
    for n in sys.argv[1:]:
        if n not in DEV + TEST:
            raise ValueError(n)
        build(n, optics=take_eyes, material=bake, destination=ROOT)
