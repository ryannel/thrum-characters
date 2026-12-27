"""Align a second, unmarked image against independent wall planes on an existing row.

This produces evidence, never geometry. The original measurements stay unchanged.
"""

import argparse
from collections import Counter
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from .detect import network, projected
from .scan import evidence
from ..addresses import read
from ..align import fit, Review, transform
from ..credits import fields
from ..research.cmp import matches
from ....receipts import atomic_write_json, sha256_file


def shrink(image, width):
    k = min(width / image.shape[1], 1.0)
    a = cv2.resize(image, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    return a, k


def contrast(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.createCLAHE(clipLimit=1.6, tileGridSize=(26, 18)).apply(gray)


def points(image, stretch=1.0, mask=None):
    if stretch != 1:
        image = cv2.resize(image, None, fx=stretch, fy=1)
    sift = cv2.SIFT_create(nfeatures=13800, contrastThreshold=0.024)
    kp, desc = sift.detectAndCompute(image, mask)
    if len(kp) < 12:
        raise Review("Too few textured points")
    coords = (np.float64([k.pt for k in kp]) + 0.5) / [stretch, 1] - 0.5
    return coords, np.sqrt(desc / np.maximum(np.sum(desc, axis=1, keepdims=True), 1e-6))


def correspondences(reference, query, mask):
    """Match descriptors across the entire frontage before considering local hypotheses."""
    cv2.setRNGSeed(854)
    xy, base = points(contrast(reference), mask=mask)
    search = cv2.FlannBasedMatcher(dict(algorithm=1, trees=6), dict(checks=88))
    search.add([base])
    search.train()
    pairs = []
    q = contrast(query)
    for stretch in (1, 1.58, 2.38):
        uv, test = points(q, stretch)
        for a, b in search.knnMatch(test, k=2):
            if a.distance < 0.79 * b.distance:
                pairs.append((a.distance, *xy[a.trainIdx], *uv[a.queryIdx]))
    # Keep one vote per destination and per input patch.
    out = []
    seen = set()
    for _, x, y, u, v in sorted(pairs):
        pa = (0, round(x / 4), round(y / 4))
        pb = (1, round(u / 4), round(v / 4))
        if pa in seen or pb in seen:
            continue
        seen.update((pa, pb))
        out.append([x, y, u, v])
    return np.float64(out).reshape(-1, 4)


def span(points, size):
    hull = cv2.convexHull(np.float32(points))
    area = cv2.contourArea(hull) / np.prod(size)
    return [float(v) for v in np.ptp(points, axis=0) / size], float(area)


def gate(h, width, height):
    """Positive, moderate local magnification at all four corners, no pole on the wall."""
    samples = np.float64(
        [[0, 0], [width, 0], [width, height], [0, height], [width / 2, height / 2]]
    )
    q = transform(h, samples)
    if not cv2.isContourConvex(np.float32(q[:4])):
        raise Review("Non-convex projection")
    dx = transform(h, samples + [1, 0]) - q
    dy = transform(h, samples + [0, 1]) - q
    J = np.stack((dx, dy), axis=1)
    if (
        not np.isfinite(J).all()
        or dx[:, 0].min() <= 0
        or dy[:, 1].min() <= 0
        or (np.linalg.det(J) < 0.012).any()
        or np.linalg.cond(J).max() > 6.2
        or np.max(np.abs(dx[:, 1]) / dx[:, 0]) > 0.62
        or np.max(np.abs(dy[:, 0]) / dy[:, 1]) > 0.55
        or np.ptp(np.linalg.norm(dy, axis=1)) > np.linalg.norm(dy, axis=1).min() * 0.56
    ):
        raise Review("Excessive foreshortening, tilt or distortion")


def similarity(a, b):
    # Local contrast normalisation tolerates different exposures and painted walls.
    def highpass(image):
        g = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
        h = cv2.GaussianBlur(g, (0, 0), 2) - cv2.GaussianBlur(g, (0, 0), 11)
        return h / np.sqrt(20 + cv2.GaussianBlur(h * h, (0, 0), 9))

    return np.clip(highpass(a) * highpass(b), -2, 2)


def solve(ref, query, pairs, bounds, info):
    left, low, right, high = bounds
    w, h = right - left, high - low
    region = (
        (pairs[:, 0] >= left)
        & (pairs[:, 0] < right)
        & (pairs[:, 1] >= low)
        & (pairs[:, 1] < high)
    )
    a = pairs[region, :2] - [left, low]
    b = pairs[region, 2:]
    info["distinct"] = len(a)
    M, ok = fit(b, a, 6.1, 10)
    take = np.linalg.inv(M)
    gate(take, w, h)
    (x, y), area = span(a[ok], (w, h))
    info.update(
        inliers=int(ok.sum()), hull=round(area, 3), spread=[round(x, 3), round(y, 3)]
    )
    if area < 0.16 or x < 0.45 or y < 0.38:
        raise Review("Matches cover too little of this wall")
    return refine(ref, query, M, bounds, info)


def refine(ref, query, M, bounds, info):
    """Check a local wall hypothesis against dense, bidirectional image tracks."""
    left, low, right, high = bounds
    w, h = right - left, high - low
    data = ref[low:high, left:right]
    code = cv2.COLOR_BGR2GRAY
    src = cv2.cvtColor(data, code)
    opts = dict(winSize=(23, 23), maxLevel=2, criteria=(3, 26, 0.016))
    corners = cv2.goodFeaturesToTrack(
        src, maxCorners=930, qualityLevel=0.008, minDistance=10, blockSize=7
    )
    if corners is None:
        raise Review("No independent detail")
    p = corners[:, 0]
    for _ in range(2):
        test = cv2.warpPerspective(query, M, (w, h))
        dst = cv2.cvtColor(test, code)
        q, seen1, _ = cv2.calcOpticalFlowPyrLK(src, dst, p, None, **opts)
        r, seen2, _ = cv2.calcOpticalFlowPyrLK(dst, src, q, None, **opts)
        passed = (
            (seen1.ravel() == 1)
            & (seen2.ravel() == 1)
            & (np.linalg.norm(p - r, axis=1) < 1.1)
            & (np.linalg.norm(p - q, axis=1) < 13.5)
        )
        offset, inlier = fit(q[passed], p[passed], 3.7, 30)
        keep = p[passed][inlier]
        _, area = span(keep, (w, h))
        if area < 0.32:
            raise Review("Tracks do not span this wall")
        M = offset @ M
        take = np.linalg.inv(M)
        gate(take, w, h)
    info.update(tracks=len(keep), track_hull=round(area, 3))
    warped = cv2.warpPerspective(query, M, (w, h))
    match = similarity(data, warped)
    parts = [
        float(b.mean())
        for k in np.array_split(match, 3)
        for b in np.array_split(k, 3, axis=1)
    ]
    info["similarity"] = round(float(match.mean()), 3)
    info["tiles"] = sum(k > 0.20 for k in parts)
    if match.mean() < 0.22 or info["tiles"] < 5:
        raise Review("Appearance inconsistent outside matched points")
    # Return a projection from full reference raster to scaled query pixels.
    return take @ np.float64([[1, 0, -left], [0, 1, -low], [0, 0, 1]])


def band(record, start, plate):
    top = record["eave"]
    ppm = plate.ppm
    return (
        round(start * ppm),
        round((plate.top - top) * ppm),
        round((start + record["width"]) * ppm),
        round((plate.top - 3.68) * ppm),
    )


def fit_row(row, plate, ref, query):
    ranges = [band(lot, x, plate) for x, lot in zip(row["cuts"], row["lots"])]
    mask = np.zeros(ref.shape[:2], dtype=np.uint8)
    for left, t, r, b in ranges:
        mask[t:b, left:r] = 255
    try:
        pairs = correspondences(ref, query, mask)
    except Review:
        pairs = np.empty((0, 4))
    records = []
    canvas = np.full_like(ref, 184)
    for lot, bounds in zip(row["lots"], ranges, strict=True):
        info = dict(id=lot["id"], bounds=bounds, accepted=False)
        records.append(info)
        left, t, r, b = bounds
        try:
            view = solve(ref, query, pairs, bounds, info)
        except (Review, np.linalg.LinAlgError) as exc:
            info["reason"] = str(exc)
            continue
        crop = cv2.warpPerspective(
            query, np.linalg.inv(view), (ref.shape[1], ref.shape[0])
        )
        canvas[:, left:r] = crop[:, left:r]
        info.update(accepted=True, matrix=(view / view[2, 2]).tolist())
    return canvas, records


def extent(record, origin, plate):
    x, z, w, h = record["box"]
    x += origin
    return (
        np.array([x - w * 0.5, plate.top - z - h, x + w * 0.5, plate.top - z])
        * plate.ppm
    )


def corners(rect):
    left, t, r, b = rect
    return np.float64([[left, t], [r, t], [r, b], [left, b]])


def diagnose(row, plate, records, detections, canvas, query):
    """Count corroborating detections. No new view can silently alter the layout."""
    out = []
    flat = canvas.copy()
    frame = query.copy()
    for i, rec in enumerate(records):
        target = [t for t in row["openings"] if t["lot"] == rec["id"]]
        boxes = np.float64([extent(t, row["cuts"][i], plate) for t in target]).reshape(
            -1, 4
        )
        aligned = rec["accepted"]
        results = {}
        if aligned:
            left, _, r, _ = rec["bounds"]
            xx = (detections[:, 0] + detections[:, 2]) / 2
            keep = detections[(xx >= left) & (xx < r) & (detections[:, 4] >= 0.4)]
            for j, k, iou in matches(keep, boxes):
                results[k] = dict(
                    iou=round(iou, 4),
                    score=round(float(keep[j, 4]), 4),
                    detection=np.round(keep[j, :4].astype(float), 2).tolist(),
                )
        for j, (pt, box) in enumerate(zip(target, boxes, strict=True)):
            address = f"{pt['lot']}.{pt['level']}.{pt['bay']}"
            summary = dict(
                id=address,
                lot=pt["lot"],
                level=pt["level"],
                bay=pt["bay"],
                prior=pt["state"],
                usable=aligned,
                hit=j in results,
            )
            out.append(summary)
            if not aligned:
                continue
            summary.update(results.get(j, {}))
            quad = transform(np.asarray(rec["matrix"]), corners(box))
            summary["projected"] = np.round(quad, 3).tolist()
            color = (46, 235, 118) if j in results else (28, 160, 252)
            if pt["state"] != "observed" and j in results:
                color = (250, 219, 36)
            for view, poly, thick in ((flat, corners(box), 4), (frame, quad, 2)):
                cv2.polylines(
                    view, [np.int32(np.rint(poly))], True, color, thick, cv2.LINE_AA
                )
    return out, flat, frame


def run(scan, layout, photo, weights, out, sequence=False):
    config = read(photo)
    source = photo.parent / config["image"]
    meta, plate, ref, _ = evidence(scan)
    row = read(layout)
    if (
        row.get("scan") != meta["key"]
        or row.get("source_sha256") != meta["digest"]
        or row["issues"]
        or len(row["lots"]) != len(row["cuts"]) - 1
    ):
        raise ValueError(
            "Check original scan and complete all party walls before registration"
        )
    if len(set(r["id"] for r in row["lots"])) != len(row["lots"]):
        raise ValueError("Repeated address")
    digest = sha256_file(source)
    if config["image_sha256"] != digest or digest == meta["digest"]:
        raise ValueError("Supply a different image and confirm its hash")
    if sha256_file(weights) != meta["weights"]:
        raise ValueError("Compare the same detector between views")
    owner = Path(__file__).parent
    dependencies = [
        Path(__file__),
        owner / "scan.py",
        owner / "detect.py",
        owner / "project.py",
        owner.parent / "align.py",
    ]
    dependencies.extend(
        owner.parent / "research" / f
        for f in ("cmp.py", "window_net.py", "benchmark.py")
    )
    if sequence:
        dependencies.append(owner / "sequence.py")
    key = dict(
        method="sequence" if sequence else "features",
        layout=sha256_file(layout),
        scan=meta["key"],
        photo=digest,
        credit=fields(config),
        detector=meta["weights"],
        code=[sha256_file(path) for path in dependencies],
    )
    saved = out / "report.json"
    if saved.is_file():
        before = read(saved)
        if before["inputs"] != key or any(
            sha256_file(out / f) != s for f, s in before["files"].items()
        ):
            raise ValueError(
                "Changed inputs or files. Use a separate comparison directory"
            )
        return before
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("Keep the previous partial comparison")
    out.mkdir(exist_ok=True, parents=True)
    cv2.setNumThreads(3)
    start = perf_counter()
    image = cv2.imread(str(source))
    if image is None:
        raise ValueError("Unreadable photo")
    query, scale = shrink(image, 2540)
    if sequence:
        from .detect import scan as detect_windows
        from .sequence import sequence as fit_sequence

        model = network(weights)
        raw = detect_windows(model, query, 2400, (580, 810))
        np.save(out / "raw.npy", raw, allow_pickle=False)
        canvas, records = fit_sequence(row, plate, ref, query, raw)
    else:
        canvas, records = fit_row(row, plate, ref, query)
    cv2.imwrite(str(out / "retake.png"), canvas)
    accepted = [r["id"] for r in records if r["accepted"]]
    aligned = perf_counter()
    detections = (
        projected(canvas, plate, model if sequence else network(weights))
        if accepted
        else np.zeros((0, 5))
    )
    np.save(out / "detections.npy", detections, allow_pickle=False)
    obs, flat, frame = diagnose(row, plate, records, detections, canvas, query)
    cv2.imwrite(str(out / "comparison.png"), flat)
    cv2.imwrite(str(out / "projected.png"), frame)
    details = dict(
        aligned=accepted,
        unusable=[r["id"] for r in records if not r["accepted"]],
        by_prior=Counter(t["prior"] for t in obs if t["hit"]),
        hits=sum(t["hit"] for t in obs),
        usable=sum(t["usable"] for t in obs),
        visible_draft=len(obs),
        alignment_s=round(aligned - start, 4),
        total_s=round(perf_counter() - start, 4),
    )
    report = dict(
        inputs=key,
        reference=fields(row),
        size=[query.shape[1], query.shape[0]],
        scale=scale,
        walls=records,
        observations=obs,
        summary=details,
        files={p.name: sha256_file(p) for p in out.iterdir() if p.is_file()},
    )
    atomic_write_json(saved, report)
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--sequence",
        action="store_true",
        help="Require continuous, matched window rows on at least two houses",
    )
    for name in ("scan", "layout", "photo", "weights", "out"):
        cli.add_argument(name, type=Path)
    print(run(**vars(cli.parse_args()))["summary"])
