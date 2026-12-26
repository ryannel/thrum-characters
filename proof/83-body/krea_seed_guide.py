"""Orla pose inputs from text-only O 606, plus an independent control.

Use the open hands topology, a distinct silhouette, and two traced openings
on the generated face. The second subject uses the separate Krea depth
control front. Neither uses the supplied portrait or four previous references.
Render analytic guide images only. Never expose a guide as a Krea output.
"""

from functools import lru_cache

import cv2
import numpy as np
from PIL import Image
from scipy.interpolate import PchipInterpolator
import trimesh

from krea_camera import project, CAMERAS, raster, interp, verify
from krea_context import costume
from krea_project import filled, apron, displacement
from krea_series import native, smooth
from krea_switch import INPUT, FIRST, trial
from krea_review import bank

LIDS = (
    (
        [246, 253, 261, 274, 287, 299, 311, 320, 331, 338],
        [412, 408, 403.5, 398, 395, 395, 398.5, 403, 411, 416.5],
        [412.5, 416.5, 420, 422, 423, 423, 421.5, 419, 417, 416.5],
    ),
    (
        [443, 450, 460, 470, 478, 488, 500, 509, 521, 531, 537],
        [415, 410, 402.5, 397, 394, 392.5, 393, 395, 400, 405.5, 410],
        [415, 417.5, 419, 421, 421, 421.5, 421, 420, 417, 414, 410.5],
    ),
)
BASE = np.float32([210, 171, 152])
EYE_ORIGIN = (392.7, 405.92)
IPD = 198.39
METRICS = "casto606"


def check():
    g = trial("o")
    g["save"]["inputs"]["filename_prefix"] = METRICS
    record = verify(METRICS)
    if (
        record["inputs"]
        or record["samplerCached"]
        or g != bank.read(FIRST / (METRICS + ".json"))
    ):
        raise ValueError("Check O 606 unconditioned generation")
    stored = bank.read(FIRST / "series/casting.json")["frames"][METRICS]
    if (
        stored["photo"] != record["photo"]
        or stored["face"]["pupil"] != IPD
        or stored["face"]["eyes"] != list(EYE_ORIGIN)
    ):
        raise ValueError("New source needs fresh registration")
    return record


def shape(xyz, build):
    """Two figure proportions with identical pose, hands and feet.

    Scaling is evaluated on the reference topology. It does not depend on
    pixels from an earlier body view or on a protected subject.
    """
    if build not in ("fit", "stock", "slim"):
        raise ValueError(build)
    x, y, z = xyz.T
    result = xyz.copy()
    if build != "stock":
        below = (
            smooth((2.3 - abs(x)) / 0.52)
            * smooth((6.2 - y) / 0.7)
            * smooth((y + 3.75) / 1.8)
        )
        f = 1 if build == "fit" else -1
        coeff = (
            np.interp(
                y,
                [-4, -2, -0.8, 0, 1.3, 2.4, 3.8, 4.7, 5.8, 6.2],
                [0, 0.013, 0.043, 0.066, 0.029, -0.051, 0.045, 0.045, 0.023, 0],
            )
            if build == "fit"
            else np.interp(
                y,
                [-4, -1.7, -0.5, 1.6, 3.8, 5.3, 6.2],
                [0, 0.049, 0.09, 0.08, 0.063, 0.02, 0],
            )
        )
        result[:, 0] += x * below * f * coeff
        result[:, 2] += (
            (z - 0.1)
            * below
            * f
            * np.interp(y, [-4, -0.6, 1.5, 3.9, 5.8], [0, 0.065, 0.01, 0.05, 0])
        )
    if build == "slim":
        dx, dy = displacement(x, y, True)
        weight = smooth((z - 0.585) / 0.565) * smooth((0.865 - abs(x)) / 0.25)
        result[:, 0] += dx * weight
        result[:, 1] += dy * weight
        return result
    # Register the text-generated face to the eye centres, base
    # of the nose, lip closure and chin. No change to the original photo.
    dy = np.interp(
        y, [6.0, 6.15, 6.60, 6.87, 7.284, 7.85], [0, 0.087, 0.067, 0.035, 0, 0]
    )
    q = smooth((0.8 - abs(x)) / 0.27) * smooth((z - 0.55) / 0.54)
    result[:, 1] += dy * q
    result[:, 0] += (
        x * q * np.interp(y, [6.0, 6.32, 6.81, 7.25, 8.35], [0, 0.026, 0.008, 0, 0])
    )
    return result


@lru_cache(maxsize=3)
def rig(build):
    v, t, _ = filled()
    new = shape(v, build)
    if not np.all(np.isfinite(new)) or np.any(np.linalg.norm(new - v, axis=1) > 0.25):
        raise ValueError("Check silhouette")
    # Occlude a subpixel slit through the open inner lip loop. Otherwise a
    # ray samples the far side of the head and the lips acquire a pale seam.
    inner = trimesh.creation.icosphere(subdivisions=2)
    centre = [0.0, 6.672, 1.368] if build != "slim" else [0.0, 6.56, 1.368]
    t = np.vstack((t, np.asarray(inner.faces) + len(new)))
    new = np.vstack((new, inner.vertices * [0.291, 0.072, 0.113] + centre))
    mesh = trimesh.Trimesh(new, t, process=False)
    return new, t, np.asarray(mesh.vertex_normals)


@lru_cache(maxsize=2)
def sample_plane():
    """Calculate optical constraints in the source grid for a latent guide.

    Reject lighting gradients, hair and the darkness of the eyebrows. Only
    sample within the two separate traced eye apertures. The inferred flesh
    outside each opening is a pose constraint, not an observed eyelid.
    """
    check()
    with Image.open(FIRST / (METRICS + ".png")) as photo:
        a = np.array(photo.convert("RGB"), np.float32)
    y, x = np.indices(a.shape[:2], dtype="f")
    if a.shape != (960, 768, 3):
        raise ValueError("Check source")

    def oval(cx, cy, w, h):
        return smooth((1 - ((x - cx) / w) ** 2 - ((y - cy) / h) ** 2) / 0.49)

    # Reference-free skin tone at low frequencies. Keep structure inside
    # the anatomical features with a separately estimated illumination.
    def blur(p, s):
        return cv2.GaussianBlur(p, (0, 0), s)

    # Suppress the low frequency field without tracing the shadow of the
    # bridge through to the right cheek. Limit the second pass to small
    # differences about skin colour to avoid inventing a light halo.
    mid = blur(a, 10)
    broad = blur(a, 30)
    local = BASE + 0.81 * (a - mid) + 0.51 * np.clip(mid - broad, -33, 22)
    diff = a - blur(a, 4)
    detail = np.clip(diff, -14, 11)
    cheek = oval(276, 504, 96, 93) + oval(490, 504, 94, 91)
    gain = oval(392, 504, 190, 228)
    ok = 1 - smooth((np.abs(y - 366) - 24) / 39)
    gain *= 1 - ok
    tone = BASE + 0.68 * detail
    common = BASE + gain[:, :, None] * (tone - BASE)
    nose = oval(390, 518, 69, 55)
    mouth = oval(394, 608, 123, 54)
    dimple = oval(292, 594, 23, 39) + oval(497, 594, 21, 39)
    feature = np.maximum(nose, mouth)
    flush = smooth((a[:, :, 0] - a[:, :, 1] - 39) / 30) * oval(393, 608, 94, 37)
    local += np.float32([1, -31, -20]) * flush[:, :, None]
    domain = np.clip(cheek * 0.28 + dimple * 0.61 + feature, 0, 1)
    domain = blur(domain.astype("f"), 6)
    common += (local - common) * domain[:, :, None]
    common += np.float32([4, -4, -2]) * blur(cheek.astype("f"), 21)[:, :, None]
    common += np.clip(diff, -12, 8) * oval(380, 270, 120, 64)[:, :, None] * 0.84
    sampled = np.clip(gain + domain + oval(380, 270, 120, 64), 0, 1)
    opening = np.zeros_like(y)
    for i, (xs, ys, bs) in enumerate(LIDS):
        xx = np.clip(x, xs[0], xs[-1])
        upper = PchipInterpolator(xs, ys)(xx).astype("f")
        lower = PchipInterpolator(xs, bs)(xx).astype("f")
        edge = np.maximum(upper - y, y - lower)
        limit = smooth((x - xs[0] + 1) / 3) * smooth((xs[-1] + 1 - x) / 3)
        iris = smooth((0.9 - edge) / 1.6) * limit
        fade = (
            smooth((53 - edge) / 32)
            * smooth((x - xs[0] + 32) / 29)
            * smooth((xs[-1] + 31 - x) / 28)
        )
        a1 = np.sin(np.pi * (xx - xs[0]) / (xs[-1] - xs[0])).clip(0, 1) ** 0.55
        crease = np.exp(-0.5 * ((upper - 9 * a1 - 4 - y) / 1.6) ** 2)
        rim = np.exp(-0.5 * ((edge - 1.6) / 1.6) ** 2)
        spread = np.exp(-0.5 * ((upper - 5 - y) / 17) ** 2)
        skin = BASE + np.float32([-7, -10, -15]) * spread[:, :, None]
        skin -= np.float32([18, 25, 24]) * (a1 * (crease + 0.90 * rim))[:, :, None]
        skin += np.float32([3, -4, -3]) * rim[:, :, None]
        common += (skin - common) * fade[:, :, None]
        observed = a * (1.0 if i == 0 else 1.24) + ([0, 0, 0] if not i else [4, 8, 7])
        common += (observed - common) * iris[:, :, None]
        sampled += (iris - sampled) * fade
        opening = np.maximum(opening, iris)
    return np.float32(np.clip(common, 0, 255)), np.float32(sampled), opening


def sample(layer, u, v):
    n = len(u)

    def grid(x):
        return np.pad(np.float32(x), (0, (-n) % 768)).reshape(-1, 768)

    value = cv2.remap(
        layer, grid(u), grid(v), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )
    return value.reshape(-1, *layer.shape[2:])[:n]


def surface(vertices, normals):
    # The sole source is a fresh O 606 text-only generation.
    x, y, z = vertices.T
    axis = (x / 0.615) * IPD
    vertical = ((7.284 - y) / 0.615) * IPD
    u = EYE_ORIGIN[0] + axis + 0.012121 * vertical
    v = EYE_ORIGIN[1] + vertical - 0.012121 * axis
    src, weight, openings = sample_plane()
    colour = sample(src, u, v)
    conf = sample(weight, u, v)
    eye = sample(openings, u, v)
    front = (
        smooth((z - 0.82) / 0.32)
        * smooth((0.68 - np.abs(x)) / 0.14)
        * smooth((y - 6.12) / 0.15)
    )
    front *= np.maximum(smooth((normals[:, 2] + 0.32) / 0.72), eye)
    # At the lip seam the mesh doubles back towards the mouth. The
    # surface pigment still comes from the same frontal mouth sample.
    lips = (
        smooth((0.37 - abs(x)) / 0.09)
        * smooth((0.11 - abs(y - 6.65)) / 0.04)
        * smooth((z - 1.10) / 0.21)
    )
    front = np.maximum(front, lips)
    return BASE + (colour - BASE) * front[:, None], front * conf


def render(
    v, head, build="fit", width=768, *, colour=None, occlusion=None, surround=None
):
    """Rasterise the 3-D direction/depth input and a covered proxy on the same rays."""
    if v not in CAMERAS or width != 768:
        raise ValueError("Small camera tests only")
    xyz, t, n = rig(build)
    body = filled()[0]
    base = np.vstack((body, xyz[len(body) :]))
    h = width * (5 if head else 6) // 4
    cam, _, _ = project(v, head)
    x, y, a, b = native(v) if head else (0, 0, 5632, 8448)
    q = cam.project(xyz)
    q[:, :2] = (q[:, :2] - [x, y]) * width / (a - x)
    if not head and (
        np.any(q[:, :2].min(0) < 1) or np.any(q[:, :2].max(0) >= [width - 1, h - 1])
    ):
        raise ValueError("Camera clips pose")
    hits, bar, z = raster(q, t, width, h)
    region = hits >= 0
    idx = hits[region]
    bary = bar[region]
    points = interp(xyz, t, idx, bary)
    shade = interp(n, t, idx, bary)
    original = interp(base, t, idx, bary)
    normal = shade @ cam.R.T
    directions = np.zeros((h, width, 3), "uint8")
    low, high = np.percentile(z[region], [2, 98])
    directions[region, :2] = np.rint(
        np.clip((normal[:, :2] * [1, -1] + 1) * 0.5, 0, 1) ** (1 / 2.2) * 255
    )
    directions[region, 2] = np.rint(
        np.clip((z[region] - low) / (high - low), 0, 1) * 255
    )
    values = np.tile(
        np.float32([139, 88, 64]) if build == "slim" else BASE, (len(points), 1)
    )
    fabric = costume(*original.T)
    # Curve the high collar gently into the shoulders on every camera.
    x0, y0, z0 = original.T
    fabric &= y0 < 5.57 - 0.56 * (z0 - 0.05) ** 2 + 0.42 * x0**2
    values[fabric] = [28, 66, 133]
    neck = (points[:, 1] > 6.04) & (np.abs(points[:, 0]) < 0.97) & ~fabric
    if colour is not None:
        if not head or build != "fit":
            raise ValueError("A different surface is only registered to the first head")
        values[neck], influence = colour(v, points[neck], shade[neck])
    elif build == "slim":
        approximation, influence = apron(
            original[neck],
            shade[neck],
            True,
            sample_front=v not in ("rear", "topleft", "topright"),
        )
        values[neck] = approximation
    elif v in ("rear", "topleft", "topright"):
        influence = np.zeros(int(neck.sum()), np.float32)
    else:
        appearance, influence = surface(points[neck], shade[neck])
        values[neck] = appearance
    # A weak, shared high-frequency guide sampled from the clean central
    # forehead. Mark all extrapolations as inferred in the coverage layer.
    xh, yh, zh = points[neck].T
    xx = np.arctan2(xh, zh - 0.57) * 308
    yy = (yh - 7.284) * 258.0 + 60.0 * zh

    def repeat(index, size):
        return (size - 1) - np.abs((index % (2 * (size - 1))) - (size - 1))

    if build != "slim" and colour is None:
        source = sample_plane()[0][234:293, 319:440]
        band = source[:, :, 1] - cv2.GaussianBlur(source[:, :, 1], (0, 0), 4)
        transfer = sample(band, repeat(xx, 121), repeat(yy, 59))
        values[neck] += transfer[:, None] * (1 - influence[:, None]) * 0.68
    if surround is not None:
        if not head or colour is None:
            raise ValueError("Surround requires a head exposure")
        exposed = ~fabric
        weight = np.zeros(len(points), "f")
        weight[neck] = influence
        values[exposed] = surround(
            points[exposed], shade[exposed], values[exposed], weight[exposed]
        )
    tint = 0.903 + 0.1 * np.maximum(0, normal[:, 2]) + 0.016 * normal[:, 1]
    result = np.full_like(directions, 180)
    result[region] = np.uint8(np.clip(values * tint[:, None] + 0.5, 0, 255))
    projected = np.zeros((h, width), np.uint8)
    p = np.zeros(len(values), "f")
    p[neck] = np.clip(influence, 0, 1)
    projected[region] = np.uint8(p * 255 + 0.5)
    if v in ("rear", "topleft", "topright") and projected.max() > 200:
        raise ValueError("Visible face on reverse")
    out = {"start": result, "guide": directions, "projected": projected}
    if occlusion is not None:
        weights = np.ones(len(values), "f")
        weights[neck] = occlusion(v, points[neck], shade[neck])
        if not (np.all(weights >= 0) and np.all(weights <= 1)):
            raise ValueError("Check spatial mask")
        edit = np.full((h, width), 255, np.uint8)
        edit[region] = np.uint8(255 * weights + 0.5)
        out["edit"] = edit
    return out


def filename(v, head, build, key):
    return (
        ("studyseed4" if build == "slim" else "studyseed3")
        + ("h" if head else "b")
        + build
        + v
        + key
        + ".png"
    )


def prepare(v, head=True, build="fit"):
    INPUT.mkdir(exist_ok=True, parents=True)
    stats = {}
    for k, data in render(v, head, build).items():
        name = filename(v, head, build, k)
        path = INPUT / name
        if not path.exists():
            Image.fromarray(data).save(path)
        else:
            with Image.open(path) as old:
                if not np.array_equal(np.array(old), data):
                    raise ValueError("Changed " + name)
        stats[k] = (
            int(np.count_nonzero(data))
            if k == "projected"
            else int(np.count_nonzero(np.any(data != 0, axis=2)))
        )
    return stats


if __name__ == "__main__":
    for build in ("fit", "slim"):
        for head in (True, False):
            for v in CAMERAS:
                print(build, v, head, prepare(v, head, build), flush=True)
