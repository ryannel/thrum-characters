"""Camera guides with the observed A8 spacing retained at the projection surface.

Only the guide moves. Krea generates each portrait in its own camera. The
displacement affects horizontal position and height on the visible front.
There is no new observation of facial depth.
"""

from functools import lru_cache
from PIL import Image
import numpy as np
import cv2
import trimesh
from krea_camera import (
    project,
    save,
    fused,
    CAMERAS,
    INPUT,
    read,
    verify,
    raster,
    interp,
)
from krea_portrait import write
from krea_project import filled, crop, prior, face_source, displacement
from krea_series import native, smooth, OUT, bank
from krea_cross import require_picture
from krea_landmarks import measure, CHECK
from krea_compare import report, distance, TARGET
from krea_aperture import proportions


@lru_cache(maxsize=1)
def adjusted():
    orig, t, n = filled()
    x, y, z = orig.T
    dx, dy = displacement(x, y, False)
    gate = smooth((z - 0.585) / 0.565) * smooth((0.865 - abs(x)) / 0.25)
    pos = orig.copy()
    pos[:, 0] += dx * gate
    pos[:, 1] += dy * gate
    if not np.all(np.isfinite(pos)) or np.max(np.abs(pos - orig)) > 0.09:
        raise ValueError("Check pose correction")
    mesh = trimesh.Trimesh(pos, t, process=False)
    return pos, t, np.asarray(mesh.vertex_normals)


def registered_crop(v, base):
    """Keep the original neck edge at the new projected jaw in the initial latent."""
    old = filled()[0]
    new, t, _ = adjusted()
    cam = project(v, True)[0]
    x, y, a, b = native(v)
    # A coarse displacement grid is sufficient. Smoothly carry motion just
    # outside the silhouette to avoid a second outline at the jaw.
    w, h = 512, 640
    before = cam.project(old)
    after = cam.project(new)
    delta = (before - after)[:, :2] * (base.width / (a - x))
    after[:, :2] = (after[:, :2] - [x, y]) * w / (a - x)
    hit, bary, _ = raster(after, t, w, h)
    region = hit >= 0
    d = np.zeros((h, w, 2), dtype="f")
    d[region] = interp(delta, t, hit[region], bary[region])
    mass = cv2.GaussianBlur(np.float32(region), (0, 0), 5)
    d = cv2.GaussianBlur(d, (0, 0), 5) / np.maximum(0.185, mass[:, :, None])
    v, u = np.indices((base.height, base.width), dtype="f")
    delta = cv2.resize(d, base.size, interpolation=cv2.INTER_CUBIC)
    image = cv2.remap(
        np.asarray(base),
        u + delta[:, :, 0],
        v + delta[:, :, 1],
        cv2.INTER_LANCZOS4,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return Image.fromarray(image)


def outline(start, guide):
    """Keep the supplied camera's head contour, including a single chin edge.

    Moving the proxy upward at the chin can reveal the old, low resolution
    throat against empty space. Use the same grey as the surround outside
    the camera guide. The foreground image and masks are untouched.
    """
    a = np.asarray(start)
    m = np.asarray(guide).any(axis=2)
    if a.shape[:2] != m.shape or a.dtype != np.uint8 or not m.any():
        raise ValueError("Check guide alignment")
    void = (~m) & (np.ptp(a, axis=2) < 8)
    if np.count_nonzero(void) < m.size // 28:
        raise ValueError("Unreliable background")
    gray = np.median(a[void], axis=0).astype("f")
    if np.ptp(gray) > 6 or np.mean(gray) < 127 or np.mean(gray) > 225:
        raise ValueError("Check neutral studio")
    margin = cv2.distanceTransform(np.uint8(~m), cv2.DIST_L2, 5)
    tint = smooth(margin / (2.2 * m.shape[1] / 1280))[:, :, None]
    return Image.fromarray(np.uint8(np.clip(a + (gray - a) * tint + 0.5, 0, 255)))


def sources(v, body, w, eyes, trim=False):
    base = registered_crop(v, crop(v, body, w))
    start, mask = prior(v, base, eyes=eyes, position=adjusted()[0])
    guide = fused(v, True, w, clamp=True, geometry=adjusted())
    if trim:
        start = outline(start, guide)
    portrait = Image.fromarray(face_source(False, eyes)).resize(
        (w, w * 5 // 4), Image.Resampling.LANCZOS
    )
    return dict(start=start, mask=mask, guide=guide, source=portrait)


def prepare(
    v,
    *,
    prefix="refit",
    body="cycle",
    w=1280,
    eyes="",
    denoise=0.42,
    steps=8,
    edge=640,
    trim=False,
    verify_only=False,
):
    if v not in CAMERAS or w % 64 or w < 1024 or w > 2560 or not 0.1 <= denoise <= 0.65:
        raise ValueError("Check camera and output settings")
    name = prefix + v
    parent = body + v
    src = sources(v, parent, w, eyes, trim)
    g = read("fixed" + v)
    initname = ("studytrim" if trim else "studyrefit") + parent + eyes + str(w)
    labels = dict(
        source="studyfitfront" + eyes + str(w),
        guide="studyfitpose" + v + str(w),
        start=initname,
        mask=initname + "mask",
    )
    for key, picture in src.items():
        path = labels[key]
        if verify_only:
            require_picture(INPUT / (path + ".png"), picture)
        else:
            save(path, picture)
        if key != "mask":
            g[key]["inputs"]["image"] = path + ".png"
    g["positive"]["inputs"]["reference_max_edge"] = edge
    g["sampler"]["inputs"].update(denoise=denoise, steps=steps)
    g["save"]["inputs"]["filename_prefix"] = name
    if verify_only:
        if read(name) != g or verify(name)["samplerCached"]:
            raise ValueError("Different graph or cached samples " + name)
    else:
        write(name, g)
    return name


def compare_anchor(paths):
    rows = {}
    target = report(TARGET, True)["face"]
    for k, path in paths.items():
        with Image.open(path) as im:
            row = proportions(im.convert("RGB"))
            face = report(path, True)["face"]
            if face is not None and row:
                row["distance"] = distance(target, face)
        rows[k] = row
    return rows


def baseline():
    for v in CHECK + ["profile", "topright"]:
        prepare(v)

    def path(prefix, v="front"):
        return INPUT / read(prefix + v)["start"]["inputs"]["image"]

    rows = compare_anchor(
        dict(
            original=TARGET,
            condition=INPUT / read("fixedfront")["source"]["inputs"]["image"],
            fixed=path("fixed"),
            fitted=path("refit"),
        )
    )
    checks = {
        p: measure(p + "-control", {v: path(p, v) for v in CHECK})
        for p in ("fixed", "refit")
    }
    print({k: v.get("distance") for k, v in rows.items() if v}, flush=True)
    (OUT / "projection-source.json").write_bytes(
        bank.encode(dict(measures=rows, landmarks=checks))
    )


if __name__ == "__main__":
    baseline()
