"""Re-register a photographed street from repeated openings and shared party walls.

A different season, camera, occluder or repaint can defeat feature matching. Generate
several hypotheses for each observed wall. Reject isolated repeats and aliases one
bay or one storey off by demanding continuous joins at both ends of a vertical edge.
"""

from itertools import product

import cv2
import numpy as np
from scipy.spatial import cKDTree

from ..align import Review, transform
from .retake import band, extent, gate, refine, similarity

MAX_CANDIDATES = 96


def shape(boxes):
    return 0.5 * (boxes[:, :2] + boxes[:, 2:4]), boxes[:, 2:4] - boxes[:, :2]


def seeds(truth, proposals):
    """Match widely separated diagonal pairs. Do not assume the images have equal scale."""
    if len(truth) < 4 or len(proposals) < 4:
        return
    pts, size = shape(truth)
    q, dims = shape(proposals)
    order = np.argsort(-proposals[:, 4])[:450]
    q, dims, proposals = q[order], dims[order], proposals[order]
    i, j = np.where(
        (pts[:, None, 1] < pts[None, :, 1] - np.ptp(pts[:, 1]) * 0.7)
        & (np.abs(pts[:, None, 0] - pts[None, :, 0]) > 0.52 * np.ptp(pts[:, 0]))
    )
    # Limit work on broad palaces and repetitive office grids.
    if len(i) > 48:
        order = np.argsort(np.linalg.norm(pts[i] - pts[j], axis=1))[-48:]
        i, j = i[order], j[order]
    a, b = np.where(q[:, None, 1] < q[None, :, 1])
    diff = q[a] - q[b]
    magnify = 0.5 * (dims[a] + dims[b])
    tree = cKDTree(q)
    candidates = []
    for first, last in zip(i, j):
        direction = pts[first] - pts[last]
        scale = diff / direction
        factors = scale * ((size[first] + size[last]) * 0.5) / magnify
        valid = (
            (np.min(scale, axis=1) > 0.134)
            & (np.max(scale, axis=1) < 4.0)
            & (np.min(factors, axis=1) > 0.62)
            & (np.max(factors, axis=1) < 1.55)
        )
        valid &= (scale[:, 0] > 0.43 * scale[:, 1]) & (scale[:, 0] < 1.52 * scale[:, 1])
        s = scale[valid]
        if not len(s):
            continue
        origin = q[a[valid]] - pts[first] * s
        target = origin[:, None, :] + pts[None, :, :] * s[:, None, :]
        _, indices = tree.query(target)
        psize = size[None, :, :] * s[:, None, :]
        error = np.linalg.norm((q[indices] - target) / psize, axis=2)
        change = np.linalg.norm(np.log(dims[indices] / psize), axis=2)
        hit = (error < 0.52) & (change < 0.76)
        quality = (
            np.maximum(
                0, (1 - 0.9 * error - 0.45 * change + proposals[indices, 4] * 0.21)
            )
            * hit
        )
        score = quality.mean(axis=1)
        for k in np.flatnonzero(
            (score > 0.38) & (hit.mean(1) > 0.51) & (hit.sum(1) >= 4)
        ):
            if np.unique(indices[k][hit[k]]).size != hit[k].sum():
                continue
            candidates.append((score[k], target[k].mean(0), indices[k], hit[k]))
    centers = []
    for score, center, ix, hit in sorted(candidates, key=lambda s: -s[0]):
        radius = 0.78 * np.median(dims[ix, 0])
        if any(np.linalg.norm(center - t) < radius for t in centers):
            continue
        A, _ = cv2.estimateAffine2D(
            pts[hit],
            q[ix[hit]],
            ransacReprojThreshold=0.19 * np.median(size),
            refineIters=10,
        )
        if A is None or not np.isfinite(A).all():
            continue
        centers.append(center)
        yield score, np.vstack([A, [0, 0, 1.0]]), int(hit.sum())
        if len(centers) >= MAX_CANDIDATES:
            break


def chroma(a):
    return cv2.cvtColor(a, cv2.COLOR_BGR2LAB)[:, :, 1:].astype(float)


def check(ref, query, bounds, local, info):
    left, top, right, bottom = bounds
    gate(local, right - left, bottom - top)
    M = np.linalg.inv(local)
    warped = cv2.warpPerspective(query, M, (right - left, bottom - top))
    if similarity(ref[top:bottom, left:right], warped).mean() < 0.02:
        raise Review("Weak local appearance")
    final = refine(ref, query, M, bounds, info)
    info.update(matrix=(final / final[2, 2]).tolist(), bounds=bounds)
    return info


def options(ref, query, bounds, truth, box):
    left, top, right, bottom = bounds
    short = []
    target = ref[top:bottom, left:right]
    # Colour and texture are hints. Confirmation comes from new image tracks.
    ratio = 0.23
    small = cv2.resize(target, None, fx=ratio, fy=ratio)
    tone = chroma(small)
    for score, H, n in seeds(truth, box):
        local = H @ np.float64([[1, 0, left], [0, 1, top], [0, 0, 1]])
        mat = local @ np.diag([1 / ratio, 1 / ratio, 1.0])
        patch = cv2.warpPerspective(
            query,
            mat,
            (small.shape[1], small.shape[0]),
            flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR,
        )
        colour = np.median(np.linalg.norm(chroma(patch) - tone, axis=2))
        edge = similarity(small, patch).mean()
        priority = score * 0.45 + edge - 0.023 * colour
        short.append((priority, local, n))
    for _, local, n in sorted(short, key=lambda a: -a[0])[:5]:
        try:
            yield check(
                ref, query, bounds, local, dict(method="windows", matched_seeds=n)
            )
        except (Review, np.linalg.LinAlgError):
            continue


def edge(plane, x, plate):
    # Compare both upper and lower portions of the shared edge, well above the shops.
    y = (plate.top - 5.5) * plate.ppm
    v = (plate.top - 9.5) * plate.ppm
    return transform(np.float64(plane["matrix"]), [[x, y], [x, v]])


def seam(left, right, plate):
    """Approximate discrepancy in local wall metres, normalised for distance."""
    x = left["bounds"][2]
    a, b = edge(left, x, plate), edge(right, x, plate)
    normal = min(np.linalg.norm(a[1] - a[0]), np.linalg.norm(b[1] - b[0]))
    return float(np.linalg.norm(a - b, axis=1).max() * 4 / max(normal, 1e-4))


def bridge(ref, query, bounds, plate, left, right):
    """Try a single gap. Two proposed walls merely initialise an independent track check."""
    x, t, u, b = bounds
    quad = np.float32(
        [
            [x, (plate.top - 5.5) * plate.ppm],
            [x, (plate.top - 9.5) * plate.ppm],
            [u, (plate.top - 5.5) * plate.ppm],
            [u, (plate.top - 9.5) * plate.ppm],
        ]
    )
    corners = np.vstack([edge(left, x, plate), edge(right, u, plate)])
    if np.min(corners[2:, 0] - corners[:2, 0]) <= 0:
        raise Review("Crossed placements")
    local = cv2.getPerspectiveTransform(quad - np.float32([x, t]), np.float32(corners))
    return check(ref, query, bounds, local, dict(method="neighbours"))


def path(sets, plate):
    """Choose one continuous run. An isolated match cannot identify a repetitive row."""
    best = []
    previous = []
    for i, options in enumerate(sets):
        current = []
        for k in options:
            own = 0.45 + k["similarity"]
            score, route = own, [(i, k)]
            for total, chain in previous:
                separation = seam(chain[-1][1], k, plate)
                new = total + own - 0.26 * separation
                if separation < 0.73 and new > score:
                    score = new
                    route = chain + [(i, k)]
            current.append((score, route))
            if len(route) >= 2:
                best.append((score, route))
        previous = current
    if not best:
        return {}
    return dict(max(best, key=lambda r: r[0])[1])


def sequence(row, plate, ref, query, raw):
    cv2.setRNGSeed(307)
    box = raw[raw[:, 4] > 0.234]
    sets = []
    ranges = []
    for lot, start in zip(row["lots"], row["cuts"]):
        bounds = band(lot, start, plate)
        ranges.append(bounds)
        truth = np.float64(
            [extent(t, start, plate) for t in row["openings"] if t["lot"] == lot["id"]]
        )
        sets.append(
            sorted(
                options(ref, query, bounds, truth, box), key=lambda p: -p["similarity"]
            )
        )
    # Only use directly found neighbours. Never propagate an interpolation.
    direct = [s[:2] for s in sets]
    for i in range(1, len(sets) - 1):
        for left, right in product(direct[i - 1], direct[i + 1]):
            if any(
                max(seam(left, r, plate), seam(r, right, plate)) < 0.5 for r in sets[i]
            ):
                continue
            try:
                sets[i].append(bridge(ref, query, ranges[i], plate, left, right))
            except (Review, np.linalg.LinAlgError):
                continue
    chosen = path(sets, plate)
    records = []
    canvas = np.full_like(ref, 184)
    for i, (lot, bounds) in enumerate(zip(row["lots"], ranges, strict=True)):
        info = dict(
            id=lot["id"], bounds=bounds, accepted=i in chosen, hypotheses=len(sets[i])
        )
        records.append(info)
        if i not in chosen:
            info["reason"] = "No continuous, image-supported sequence"
            continue
        plane = chosen[i]
        info.update(plane)
        if i - 1 in chosen:
            info["join_error_m"] = round(seam(chosen[i - 1], plane, plate), 4)
        left, _, right, _ = bounds
        shift = np.float64([[1, 0, left], [0, 1, 0], [0, 0, 1]])
        warp = np.float64(plane["matrix"]) @ shift
        canvas[:, left:right] = cv2.warpPerspective(
            query,
            warp,
            (right - left, ref.shape[0]),
            flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR,
        )
    return canvas, records
