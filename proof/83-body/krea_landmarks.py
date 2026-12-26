"""Cross-camera geometry diagnostics. The reported distances include detector error."""

import numpy as np
from PIL import Image, ImageDraw
from krea_camera import HOME, CAMERAS, project
from krea_consistency import silhouette, overlap
from krea_repeat import OUT
from krea_review import bank, verify
from capture_light import landmarks

# Exclude silhouette-contour landmarks, which are not fixed 3D points.
FEATURES = {
    "eyes": [33, 133, 362, 263, 159, 145, 386, 374],
    "nose": [168, 6, 197, 195, 4, 1, 98, 327, 2],
    "lips": [61, 291, 0, 17, 13, 14],
    "chin": [152],
}
POINTS = sum(FEATURES.values(), [])
LEVEL = ["front", "quarter", "rightquarter"]
CHECK = LEVEL + ["lowleft", "lowright"]


def camera(v, size, *, guide=False):
    cam, _, (x, y, a, b) = project(v, True)
    if not guide:
        y = max(0, y)
    # Tilted windows start at image row 0. Preserve the crop scale.
    scale = size[0] / (a - x)
    mat = cam.R[:2] * np.array([[1.0], [-1.0]]) * cam.scale * scale
    offset = (cam.offset[:2] - [x, y]) * scale
    return mat, offset


def solve(projections, observations, views):
    A = np.vstack([projections[v][0] for v in views])
    b = np.hstack([observations[v] - projections[v][1] for v in views])
    xyz, _, rank, _ = np.linalg.lstsq(A, b.T, rcond=None)
    if rank != 3:
        raise ValueError("Degenerate camera pair")
    return xyz.T


def check(projections, observations, held):
    xyz = solve(projections, observations, [v for v in LEVEL if v != held])
    R, xy = projections[held]
    predicted = xyz @ R.T + xy
    measured = observations[held]
    # Report the full miss. A translation-only sensitivity test distinguishes
    # a shared framing error from relative movement between nearby features.
    diff = predicted - measured
    shift = np.median(diff, axis=0)
    error = np.linalg.norm(diff, axis=1)
    relative = np.linalg.norm(diff - shift, axis=1)
    result = dict(
        pixels=np.percentile(error, [50, 90]).round(3).tolist(),
        shift=shift.round(3).tolist(),
        afterTranslation=np.percentile(relative, [50, 90]).round(3).tolist(),
    )
    for name, ids in FEATURES.items():
        result[name] = round(float(np.median(error[[POINTS.index(i) for i in ids]])), 3)
    return result, predicted


def measure(label, paths, *, guide=False):
    obs = {}
    pro = {}
    out = {}
    result = {}
    OUT.mkdir(exist_ok=True)
    for view in CHECK:
        with Image.open(paths[view]) as orig:
            im = orig.convert("RGB")
        points = np.asarray(landmarks(np.array(im)))
        if points.shape != (478, 2):
            out[view] = None
            continue
        obs[view] = points[POINTS]
        pro[view] = camera(view, im.size, guide=guide)
        if view == "front":
            result["pupilPx"] = round(
                float(np.linalg.norm(points[468] - points[473])), 2
            )
            result["dimensions"] = list(im.size)
    missing = [v for v in LEVEL if v not in obs]
    result["unavailable"] = sorted(set(CHECK) - obs.keys())
    if missing:
        result["unavailableBaseline"] = missing
        out = {v: None for v in CHECK}
    for view in [] if missing else obs:
        out[view], test = check(pro, obs, view)
        out[view]["medianInFrontalIPDs"] = round(
            out[view]["pixels"][0] / result["pupilPx"], 5
        )
        with Image.open(paths[view]) as orig:
            im = orig.convert("RGB")
        draw = ImageDraw.Draw(im)
        for a, b in zip(obs[view], test):
            draw.line([tuple(a), tuple(b)], fill="#19202D", width=4)
            draw.line([tuple(a), tuple(b)], fill="#FFF6CF", width=2)
            for (x, y), colour in [(b, "#ff8154"), (a, "#39e0bd")]:
                draw.ellipse(
                    (x - 5, y - 5, x + 5, y + 5),
                    fill=colour,
                    outline="#19202D",
                    width=1,
                )
        im.save(OUT / (label + "-" + view + ".png"), compress_level=3)
    result["views"] = out
    print(label, {v: d and d["pixels"] for v, d in out.items()}, flush=True)
    (OUT / (label + "-landmarks.json")).write_bytes(bank.encode(result))
    return result


def direct(prefix):
    for view in CHECK:
        verify(prefix + view)
    return measure(prefix, {v: HOME / (prefix + v + ".png") for v in CHECK})


def register_check(prefix):
    """Compare two exposures before choosing the origin of the final crop."""
    from krea_series import pixels
    from krea_camera import read, INPUT

    cases = {}
    for v in CAMERAS[6:]:
        R = project(v, True)[2]
        with Image.open(INPUT / read(prefix + v)["start"]["inputs"]["image"]) as pic:
            frame = np.asarray(pic.convert("RGB"))
        detail = pixels(prefix + v)
        if detail.shape != frame.shape:
            raise ValueError(v)
        raw = silhouette(detail)
        initial = silhouette(frame)
        error = round(min(0, R[1]) * detail.shape[1] / (R[2] - R[0]))
        steps = np.arange(error - 12, 13)
        # Ignore the top and bottom border in both tests.
        keep = slice(-error + 15, len(raw) + error - 15)
        region = initial[keep]
        scores = [overlap(region, np.roll(raw, dy, axis=0)[keep]) for dy in steps]
        cases[v] = dict(
            shift=error,
            original=scores[list(steps).index(0)],
            guide=scores[list(steps).index(error)],
            best=max(scores),
            bestShift=int(steps[np.argmax(scores)]),
        )
    (OUT / (prefix + "-join.json")).write_bytes(bank.encode(cases))
    print(cases)
    return measure(
        prefix + "-guide", {v: HOME / (prefix + v + ".png") for v in CHECK}, guide=True
    )


if __name__ == "__main__":
    for prefix in ("detail", "newcut", "redetail", "renewcut"):
        direct(prefix)
