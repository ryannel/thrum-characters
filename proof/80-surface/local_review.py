"""Paired, native-pixel checks for unsupported ridges and lost shape.

This module reads a sealed neutral export. The fitter never sees the review
windows. Each local aperture is determined in the camera of the reference,
including its denominator and every missed pixel. The full image is also
searched, to expose failures outside the repeatable landmarks.
"""

import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from surface_support import CACHE_ROOT, verify_mesh, read, require, name, sensor, sha
from clay.neutral_export import read as load
from depth.section import raster_camera
from depth.inspection import angle
from raster import interp
from base import unit


def turns(field, valid, step):
    """Maximum angular turn in a physical neighbourhood of a pixel.

    Never cross a missing ray in either input. Missing rays have a separate
    count and cannot contribute to the fraction of correct pixels.
    """
    step = max(1, int(round(step)))
    safe = (
        cv2.erode(
            np.uint8(valid),
            np.ones((2 * step + 1, 2 * step + 1), "uint8"),
            borderType=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        > 0
    )
    peak = np.zeros(valid.shape, "f")
    if min(valid.shape) > 2 * step:
        a = np.s_[step:-step, step:-step]
        for b in (
            np.s_[: -2 * step, step:-step],
            np.s_[step:-step, 2 * step :],
            np.s_[2 * step :, step:-step],
            np.s_[step:-step, : -2 * step],
        ):
            peak[a] = np.maximum(peak[a], angle(field[a], field[b]))
    return np.where(safe, peak, 0.0), safe


def worst_patch(field, radius):
    """Highest local mass in a fixed aperture. Missing support stays visible."""
    score = np.nan_to_num(field, copy=True).astype("f")
    radius = max(1, int(round(radius)))
    side = 2 * radius + 1
    total = cv2.boxFilter(
        score, -1, (side, side), normalize=False, borderType=cv2.BORDER_CONSTANT
    )
    y, x = map(int, np.unravel_index(np.argmax(total), score.shape))
    left, top = max(0, x - radius), max(0, y - radius)
    right, bottom = (
        min(score.shape[1], x + radius + 1),
        min(score.shape[0], y + radius + 1),
    )
    return dict(
        box=[left, top, right - left, bottom - top],
        mass=float(score[top:bottom, left:right].sum(dtype="d")),
    )


def quantile(values):
    return [float(x) for x in np.percentile(values, [50, 95])] if len(values) else None


def summary(
    error,
    normal_error,
    measured,
    seen,
    vd,
    vn,
    d_limits,
    n_limits,
    excess,
    lost,
    valid_turn,
    source_turn,
    span_px,
):
    """Depth and normals stay independent. A hit on the cap is not skin."""

    def measure(valid, residual, tol):
        hits = valid & seen
        q = np.abs(residual[hits])
        good = int(np.sum(q <= tol))
        return dict(
            valid=int(valid.sum()),
            missing=int((valid & ~seen).sum()),
            absoluteP50P95=quantile(q),
            passing=good,
            fraction=good / int(valid.sum()) if valid.any() else None,
        )

    pairs = measured & seen
    count = int(source_turn.sum())
    hist = dict(
        reference=count,
        missing=int((source_turn & ~valid_turn).sum()),
        excessDegrees=quantile(excess[valid_turn]),
        lostDegrees=quantile(lost[valid_turn]),
    )
    for key, value in (("extra", excess), ("lost", lost)):
        hist[key + "Peak"] = worst_patch(value, 0.08 * span_px)
        hist[key + "AreaPx"] = int((value > n_limits).sum())
    return dict(
        domain=int(measured.sum()),
        hits=int(pairs.sum()),
        spill=int((~measured & seen).sum()),
        uncovered=int((measured & ~seen).sum()),
        depth=measure(vd, error, d_limits),
        normal=measure(vn, normal_error, n_limits),
        turns=hist,
    )


def windows(c, shape, front, span):
    """Fixed bilateral windows for a second read of the lateral projections.

    A generous world-space box covers a side of the head and neighbouring
    skin. The centres are fixed relative to the pupil frame, with no search
    for an edge, feature or component in a candidate.
    """
    h, w = shape
    result = {"all": (0, 0, w, h)}
    side = c.R[2] @ front.R[0]
    for sign, label in [(1, "positiveX"), (-1, "negativeX")]:
        if sign * side < -0.25:
            continue
        point = np.array([[sign * 1.25, -0.40, -1.56]]) * span
        u, v = c.project(point)[0, :2]
        r = span * c.scale
        for part, lo, hi in [
            ("whole", -0.66, 0.66),
            ("top", -0.66, -0.20),
            ("bottom", 0.20, 0.66),
        ]:
            x0, y0 = np.maximum(0, np.rint([u - 0.46 * r, v + lo * r]).astype(int))
            x1, y1 = np.minimum([w, h], np.rint([u + 0.46 * r, v + hi * r]).astype(int))
            if x1 > x0 and y1 > y0:
                result[label + "-" + part] = tuple(map(int, [x0, y0, x1 - x0, y1 - y0]))
    return result


def ranked_turns(score, valid, reference, seen, domain, residual, radius, limit, boxes):
    """Rank distinct apertures in actual sensor coordinates, including each flank.

    Peaks are located on the positive part of the angular change. Each
    aperture reports both measured and missing support. No image is moved.
    """
    radius = max(1, int(round(radius)))
    side = 2 * radius + 1
    mass = cv2.boxFilter(
        np.float32(score),
        -1,
        (side, side),
        normalize=False,
        borderType=cv2.BORDER_CONSTANT,
    )
    height, width = score.shape
    result = []
    # Protect a localized failure from being crowded out by textured regions.
    # Require usable support, even if a camera crops through this window.
    areas = [b for label, b in boxes.items() if label.endswith(("-top", "-bottom"))]
    for x, y, w, h in areas + [(0, 0, width, height)] * 10:
        crop = mass[y : y + h, x : x + w]
        if not crop.size or crop.max() <= 0.0:
            continue
        cy, cx = map(int, np.unravel_index(np.argmax(crop), crop.shape))
        cx, cy = cx + x, cy + y
        x0, y0 = max(0, cx - radius), max(0, cy - radius)
        x1, y1 = min(width, cx + radius + 1), min(height, cy + radius + 1)
        s = np.s_[y0:y1, x0:x1]
        mass[
            max(0, cy - side) : cy + side + 1, max(0, cx - side) : cx + side + 1
        ] = -1.0
        supplied = int(reference[s].sum())
        measured = int(valid[s].sum())
        events = int((score[s] > limit).sum())
        if not events or not measured:
            continue
        values = residual[s][valid[s]]
        result.append(
            dict(
                box=[x0, y0, x1 - x0, y1 - y0],
                mass=float(score[s].sum(dtype="d")),
                mean=float(score[s].sum(dtype="d") / measured),
                measured=measured,
                supplied=supplied,
                events=events,
                tolerance=limit,
                missed=int((domain[s] & ~seen[s]).sum()),
                spill=int((~domain[s] & seen[s]).sum()),
                surface=dict(
                    median=float(np.median(values)),
                    p95=float(np.percentile(values, 95)),
                ),
            )
        )
    return sorted(result, key=lambda a: -a["mass"])


def install(result, folder):
    """Publish only small, export-bound viewport hints, never a new mesh."""
    key = result["export"]
    if len(key) != 16 or any(c not in "0123456789abcdef" for c in key):
        raise ValueError("Invalid surface key")
    data = {k: result[k] for k in ("export", "solver", "sheet", "glb", "turnStepMm")}
    data["views"] = {k: v["focus"] for k, v in result["views"].items()}
    live = folder / (key + ".turns.json")
    tmp = live.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False, separators=(",", ":")))
    tmp.replace(live)


def compare(
    c,
    ref,
    depth,
    observed,
    vd,
    vn,
    actual,
    d,
    seen,
    span,
    boxes,
    *,
    depth_limit,
    angle_limit,
    focus=None,
):
    scale = span * c.scale
    valid = vn & seen
    a, source = turns(ref, vn, scale * 0.024)
    b, shared = turns(actual, valid, scale * 0.024)
    delta = np.where(shared, b - a, 0.0)
    excess, lost = np.maximum(0.0, delta), np.maximum(0.0, -delta)
    residual = angle(ref, actual)
    difference = d - depth
    if focus is not None:
        for record, scores in (("ridges", excess), ("flattened", lost)):
            focus[record] = ranked_turns(
                scores,
                shared,
                source,
                seen,
                observed,
                residual,
                0.08 * scale,
                angle_limit,
                boxes,
            )
    report = {}
    for title, box in boxes.items():
        x, y, w, h = box
        s = np.s_[y : y + h, x : x + w]
        values = summary(
            difference[s],
            residual[s],
            observed[s],
            seen[s],
            vd[s],
            vn[s],
            depth_limit,
            angle_limit,
            excess[s],
            lost[s],
            shared[s],
            source[s],
            scale,
        )
        for key in ("extraPeak", "lostPeak"):
            peak = values["turns"][key]["box"]
            peak[0] += x
            peak[1] += y
        report[title] = dict(box=list(box), **values)
    return report


def review(case, seed, tag, stage, views):
    cache = CACHE_ROOT / "sheets" / case / f"{seed}-clean"
    folder = cache / f"{tag}-{stage:02d}" / "sculpt"
    stamp, card = verify_mesh(cache, folder, case, seed, stage)
    v, t, n = load(folder / "head.glb")
    last = card["baseDisk"]["triangles"]
    reg = cache / "registered" / "cameras.json"
    require(sha(reg) == stamp["startingCameras"], "Initial camera mismatch")
    span = read(reg)["span"]
    output = dict(
        person=case,
        solver=card["solverKey"],
        stage=stage,
        export=card["key"],
        glb=card["neutralGlb"]["sha256"],
        sheet=card["sheet"],
        calibration=stamp["calibrationHash"],
        views={},
        span=span,
        turnStepMm=0.024 * span,
        patchRadiusMm=0.08 * span,
    )
    from types import SimpleNamespace

    front = SimpleNamespace(R=np.array(card["cameras"]["front"]["R"]))
    for k in views or stamp["recipe"]["ordering"]:
        c, domain, vd, vn, z, raw, audit = sensor(cache, case, card, k, folder)
        hit, bc, d = raster_camera(
            c,
            np.float32(c.project(v)),
            t,
            *domain.shape[::-1],
            exterior_only=card["exteriorOnly"],
        )
        seen = (hit >= 0) & (hit < last)
        ref = (raw.astype("f") - 127.5) / np.float32([-127.5, 127.5, 127.5])
        actual = np.zeros_like(ref)
        actual[seen] = unit(interp(np.float32(n @ c.R.T), t, hit[seen], bc[seen]))
        focus = {}
        vals = compare(
            c,
            ref,
            z,
            domain,
            vd,
            vn,
            actual,
            d,
            seen,
            span,
            windows(c, domain.shape, front, span),
            depth_limit=audit["rays"]["agreement"]["depth"]["tolerance"],
            angle_limit=audit["rays"]["angle10"]["tolerance"],
            focus=focus,
        )
        output["views"][k] = dict(
            native=audit["source"],
            regions=vals,
            focus=focus,
            spanPx=span * c.scale,
            limits=dict(
                angle=audit["rays"]["angle10"]["tolerance"],
                depth=audit["rays"]["agreement"]["depth"]["tolerance"],
            ),
        )
        print(
            case,
            card["key"],
            k,
            *(
                f"{label} {val['turns']['extraAreaPx']}"
                for label, val in vals.items()
                if label.endswith("whole")
            ),
            flush=True,
        )
    return output


if __name__ == "__main__":
    pr = argparse.ArgumentParser(description=__doc__)
    pr.add_argument("people", nargs="+", type=name)
    pr.add_argument("--views", type=name, nargs="+")
    pr.add_argument("--seed", type=int, default=137)
    pr.add_argument("--stage", type=int, default=10)
    pr.add_argument("--tag", type=name, required=True)
    pr.add_argument("--out", type=Path, required=True)
    pr.add_argument("--show", action="store_true")
    args = pr.parse_args()
    if args.show and args.views:
        pr.error("Viewer reports require all cameras")
    args.out.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    for case in args.people:
        result = review(case, args.seed, args.tag, args.stage, args.views)
        path = args.out / f"{case}-{args.stage:02d}-turns.json"
        path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        if args.show:
            install(
                result, CACHE_ROOT / "sheets" / case / f"{args.seed}-clean" / "live"
            )
