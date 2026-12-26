"""Offline checks for turn direction, shoulder line and clothing contours.

The estimated yaw comes from the fitted face mesh. Eye offset is measured in
fractions of the visible fissure. Neither is an anatomical measurement.
"""

from functools import lru_cache
import sys
import os
import numpy as np
from scipy.spatial.transform import Rotation
from PIL import Image
from krea_real_pod import ROOT
from krea_tint import read, digest, exact, encode
from krea_consistency import silhouette

os.environ["THRUM_OFFLINE"] = "1"


@lru_cache(maxsize=1)
def detector():
    import mediapipe as mp
    from landmarks import detector_model

    vis = mp.tasks.vision
    opts = vis.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(detector_model())),
        num_faces=1,
        output_facial_transformation_matrixes=True,
    )
    return mp, vis.FaceLandmarker.create_from_options(opts)


def head(a, box):
    mp, det = detector()
    x, y, r, b = box
    area = a[y:b, x:r]
    fit = det.detect(
        mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(area))
    )
    if not fit.face_landmarks:
        return None
    p = np.array(
        [
            [v.x * area.shape[1] + x, v.y * area.shape[0] + y]
            for v in fit.face_landmarks[0]
        ]
    )
    mat = fit.facial_transformation_matrixes[0]
    yaw, pitch, roll = Rotation.from_matrix(mat[:3, :3]).as_euler("yxz", degrees=True)
    values = []
    for iris, left, right in [(468, 33, 133), (473, 362, 263)]:
        axis = p[right] - p[left]
        values.append(float((p[iris] - p[left]) @ axis / max(0.01, axis @ axis)))
    return dict(
        yaw=round(float(yaw), 1),
        pitch=round(float(pitch), 1),
        roll=round(float(roll), 1),
        irises=np.round(values, 3).tolist(),
        offset=round(float(np.mean(values) - 0.50), 3),
        centre=p[[468, 473]].mean(0).round(1).tolist(),
        pupil=round(float(np.linalg.norm(p[468] - p[473])), 1),
    )


def screen(a):
    w = a.shape[1]
    fits = []
    for crop in [(224, 0, 558, 282), (208, 8, 568, 304), (238, 18, 538, 251)]:
        f = head(a, [round(p * w / 768) for p in crop])
        if f:
            fits.append(f)
    if not fits:
        return None
    report = {
        k: round(float(np.median([f[k] for f in fits])), 3)
        for k in ("yaw", "pitch", "roll", "pupil", "offset")
    }
    return dict(
        **report,
        n=len(fits),
        range=[min(f["yaw"] for f in fits), max(f["yaw"] for f in fits)],
        fits=fits,
    )


def shoulder(a):
    """Compare top contour at two distances from the centre on front views."""
    h, w = a.shape[:2]
    all_angles = []
    for threshold in (12, 16, 20):
        fg = silhouette(a, threshold)
        size = w / 768

        def top(x):
            col = fg[
                round(0.135 * h) : round(0.31 * h),
                round(x * size) - 2 : round(x * size) + 3,
            ]
            y = np.where(np.median(col, axis=1) > 0.5)[0]
            if len(y):
                return np.min(y) / size

        for sign in (-1, 1):
            values = [top(384 + dx * sign) for dx in (73, 100)]
            if None not in values:
                all_angles.append(
                    float(np.degrees(np.arctan((values[1] - values[0]) / 27)))
                )
    return round(float(np.median(all_angles)), 2) if all_angles else None


def geometry(a, p):
    guide = (
        read(p.with_suffix(".plan"))["inputs"]
        if p.with_suffix(".plan").exists()
        else read(p.parent / "receipts.json")[p.stem]["inputs"]
    )
    if not isinstance(guide, dict) or len(guide) != 1:
        return {}
    maskfile = p.parent / "inputs" / next(iter(guide))
    if not maskfile.is_file() or digest(maskfile) != next(iter(guide.values())):
        raise ValueError("Check guide " + p.stem)
    guide = np.asarray(Image.open(maskfile).convert("L")) > 0
    if guide.shape != a.shape[:2]:
        return {}
    vals = []
    for cut in (12, 16, 20):
        mask = silhouette(a, cut)
        vals.append(float((mask & guide).sum() / (mask | guide).sum()))
    return dict(silhouette=np.round(vals, 4).tolist(), guide=digest(maskfile))


def path(n):
    return ROOT.parent / (n + ".png") if "/" in n else ROOT / (n + ".png")


def inspect(n, front=False, oblique=False):
    p = path(n)
    destination = ROOT / (
        n.replace("/", "_")
        + ("_fr73" if front else "_diag" if oblique else "_view")
        + ".angles"
    )
    if destination.exists():
        r = read(destination)
        if r["photo"] != digest(p):
            raise ValueError("Check pixels " + n)
        return r
    a = np.asarray(Image.open(p).convert("RGB"))
    r = dict(photo=digest(p), **geometry(a, p))
    if front or oblique:
        r["head"] = screen(a)
    if front:
        r["slope"] = shoulder(a)
    exact(destination, encode(r), True)
    return r


def show(kind, names):
    for n in names:
        if not path(n).is_file():
            continue
        r = inspect(n, kind == "front", kind == "diag")
        f = r.get("head") or {}
        print(
            n,
            "slope",
            r.get("slope"),
            "yaw",
            f.get("yaw"),
            f.get("range"),
            "eyes",
            f.get("offset"),
            "overlap",
            r.get("silhouette"),
            flush=True,
        )


if __name__ == "__main__":
    show(sys.argv[1], sys.argv[2:])
