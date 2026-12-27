"""Register unmarked retakes onto a calibrated facade, with a conservative review gate.

The fixed reference is made exclusively from views with explicit control points.
An automatic retake never becomes a control for the next one.
"""

import argparse
from pathlib import Path
import json
import os
from time import perf_counter

import cv2
import numpy as np
from ...receipts import atomic_write_json, sha256_file
from .observe import register


class Review(Exception):
    """Not enough independent detail to justify an automatic alignment."""


def transform(matrix, points):
    return cv2.perspectiveTransform(np.float64(points)[None], matrix)[0]


def features(image, stretch):
    # Horizontal foreshortening of a long elevation is substantial at a corner.
    # Descriptors are compared at several stretches, in original pixel coordinates.
    image = cv2.resize(image, None, fx=stretch, fy=1)
    mask = cv2.erode((image < 252).astype("uint8"), np.ones((7, 7), np.uint8))
    keypoints, descriptors = cv2.SIFT_create(
        nfeatures=6500, contrastThreshold=0.024
    ).detectAndCompute(image, mask)
    if len(keypoints) < 20:
        raise Review("Too few textured points")
    norm = descriptors / np.maximum(np.sum(descriptors, axis=1, keepdims=True), 1e-6)
    return (np.float32([q.pt for q in keypoints]) + 0.5) / [stretch, 1] - 0.5, np.sqrt(
        norm
    )


def fit(source, dest, tol, minimum):
    if len(source) < minimum:
        raise Review("Too few correspondences")
    matrix, mask = cv2.findHomography(
        source, dest, cv2.USAC_MAGSAC, tol, maxIters=20000, confidence=0.999
    )
    if (
        matrix is None
        or not np.isfinite(matrix).all()
        or abs(np.linalg.det(matrix)) < 1e-10
        or int(mask.sum()) < minimum
    ):
        raise Review("Insufficient agreement on one wall plane")
    return matrix, mask.ravel().astype(bool)


def coarse(src, keypoints, matcher, info, ppm):
    cv2.setRNGSeed(944)
    s, t = [], []
    for scale in (1, 1.56, 2.1):
        pk, desc = features(src, scale)
        matches = matcher.knnMatch(desc, k=2)
        for a, b in matches:
            if a.distance < 0.79 * b.distance:
                s.append(pk[a.queryIdx])
                t.append(keypoints[a.trainIdx])
    if len(s) < 20:
        raise Review("No distinctive overlap")
    # Do not let multiple detections of one corner vote for a transformation.
    _, idx = np.unique(np.rint(np.float32(s) / 4), axis=0, return_index=True)
    s, t = np.float32(s)[idx], np.float32(t)[idx]
    info["distinct"] = len(s)
    matrix, ok = fit(s, t, max(4, 0.143 * ppm), 20)
    info["inliers"] = int(ok.sum())
    if cv2.contourArea(cv2.convexHull(t[ok])) < 16 * ppm**2:
        raise Review("Matching points are concentrated in too small a patch")
    return matrix


def refine(src, ref, matrix, info, ppm):
    h, w = ref.shape
    for i in range(4):
        image = cv2.warpPerspective(src, matrix, (w, h), borderValue=255)
        valid = cv2.erode(
            ((ref < 250) & (image < 250)).astype("uint8"), np.ones((23, 23), np.uint8)
        )
        points = cv2.goodFeaturesToTrack(
            ref,
            maxCorners=4000,
            qualityLevel=0.002,
            minDistance=11,
            mask=valid,
            blockSize=7,
        )
        if points is None:
            raise Review("No overlap for registration")
        a = points[:, 0]
        params = dict(
            winSize=(21, 21), maxLevel=3 if not i else 2, criteria=(3, 24, 0.01)
        )
        b, ok, err = cv2.calcOpticalFlowPyrLK(ref, image, a, None, **params)
        back, good, _ = cv2.calcOpticalFlowPyrLK(image, ref, b, None, **params)
        k = (
            (ok.ravel() > 0)
            & (good.ravel() > 0)
            & (np.linalg.norm(back - a, axis=1) < 0.9)
            & (np.linalg.norm(b - a, axis=1) < (40 if i == 0 else 16))
            & (err.ravel() < 16)
        )
        fix, inlier = fit(b[k], a[k], max(3, 0.09 * ppm), 28)
        u, v = transform(np.linalg.inv(matrix), b[k][inlier]), a[k][inlier]
        matrix = fix @ matrix
        matrix /= matrix[2, 2]
    # Keep measured matches. The downstream registrar will fit these afresh.
    info.update(tracks=len(u), track_fraction=round(len(u) / int(k.sum()), 3))
    if info["track_fraction"] < 0.43:
        raise Review("Inconsistent local motion")
    matrix, _ = cv2.findHomography(u, v)
    if matrix is None or not np.isfinite(matrix).all():
        raise Review("Degenerate track geometry")
    hull = cv2.convexHull(v)
    across, up = np.ptp(v, axis=0) / ppm
    area = cv2.contourArea(hull) / ppm**2
    info["span_m"] = [round(float(across), 2), round(float(up), 2)]
    info["hull_m2"] = round(area, 2)
    if across < 7 or up < 3 or area < 24:
        raise Review("Support is too narrow to trust the rest of the plane")
    probes = np.array([[0, 0], [1, 0], [0, 1]], float)
    for center in cv2.convexHull(np.float32(u))[:, 0]:
        p, q, r = transform(matrix, center + probes)
        jacobian = np.stack((q - p, r - p))
        if (
            np.linalg.det(jacobian) < 1e-4
            or np.linalg.cond(jacobian) > 10
            or q[0] < p[0]
            or r[1] < p[1]
        ):
            raise Review("Inverted or extreme perspective")
    # Reject a well-matched isolated shop transplanted into an unrelated row.
    aligned = cv2.warpPerspective(src, matrix, (w, h), borderValue=255)
    valid = (ref < 250) & (aligned < 250)
    x, y = np.gradient(cv2.GaussianBlur(ref, (5, 5), 0).astype(float))
    textured = (np.hypot(x, y) > 8) & valid
    agreement = cv2.absdiff(aligned, ref)[textured]
    if not len(agreement):
        raise Review("No texture for independent appearance check")
    info["edge_agreement"] = round(float(np.mean(agreement < 40)), 3)
    if info["edge_agreement"] < 0.49:
        raise Review("Facade appearance disagrees outside the matched points")
    return u, v


def align(calibration, out):
    start = perf_counter()
    cfg = json.loads(calibration.read_text())
    root = calibration.parent
    out.mkdir(exist_ok=True, parents=True)
    if calibration.resolve() == (out / "calibration.json").resolve():
        raise ValueError("Keep the original calibration separate")
    views = cfg["views"]
    anchors = [i for i, v in enumerate(views) if v.get("pairs")]
    if not anchors or len(anchors) == len(views) or len(views) > 128:
        raise ValueError("Supply both anchored and unmarked views, up to 128 total")
    canvas, _, _ = register(cfg, root, anchors)
    ppm = cfg["ppm"]
    ref = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    cv2.setRNGSeed(944)
    try:
        keypoints, desc = features(ref, 1)
    except Review as exc:
        raise ValueError("Anchor elevation lacks sufficient texture") from exc
    matcher = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=64))
    matcher.add([desc])
    matcher.train()
    rows = []
    keep = []
    seen = set()
    for i, v in enumerate(views):
        path = (root / v["file"]).resolve()
        sha = sha256_file(path)
        if sha in seen or v.get("sha256", sha) != sha:
            raise ValueError("Repeated photo or changed source")
        seen.add(sha)
        view = dict(v, file=os.path.relpath(path, out.resolve()), sha256=sha)
        row = dict(index=i + 1, source=sha, status="anchor")
        rows.append(row)
        if i not in anchors:
            try:
                raw = cv2.imread(str(path))
                if raw is None:
                    raise ValueError(f"Cannot decode {path}")
                scale = raw.shape[1] / view.get("annotated_width", raw.shape[1])
                for poly in view.get("exclude", []):
                    cv2.fillPoly(
                        raw,
                        [np.rint(np.array(poly) * scale).astype(np.int32)],
                        (255, 255, 255),
                    )
                factor = min(1.0, 2400 / max(raw.shape[:2]))
                src = cv2.resize(
                    cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY),
                    None,
                    fx=factor,
                    fy=factor,
                    interpolation=cv2.INTER_AREA,
                )
                estimate = coarse(src, keypoints, matcher, row, ppm)
                source, target = refine(src, ref, estimate, row, ppm)
                points = (
                    (source + 0.5)
                    / ([src.shape[1] / raw.shape[1], src.shape[0] / raw.shape[0]])
                    - 0.5
                ) / scale
                metric = (target + [0.5, 0.5 - len(ref)]) / [ppm, -ppm]
                view["pairs"] = np.round(np.column_stack((points, metric)), 6).tolist()
                view["registration"] = "automatic"
                row["status"] = "automatic"
            except Review as e:
                row.update(status="review", reason=str(e))
                continue
        keep.append(view)
    result = dict(cfg, views=keep)
    # Re-run the actual consumer with saved units and relative paths.
    rectified, _, applied = register(result, out)
    for info, item in zip(
        [r for r in rows if r["status"] != "review"], applied, strict=True
    ):
        info["residual_m"] = round(item["rms_m"], 4)
    cv2.imwrite(str(out / "preview.png"), rectified)
    atomic_write_json(out / "calibration.json", result)
    report = dict(
        views=rows,
        seconds=round(perf_counter() - start, 3),
        input_sha256=sha256_file(calibration),
        output_sha256=sha256_file(out / "calibration.json"),
    )
    atomic_write_json(out / "alignment.json", report)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("calibration", type=Path)
    p.add_argument("out", type=Path)
    print(json.dumps(align(**vars(p.parse_args())), indent=2))
