"""Estimate projected limb sizes and cross-scale shape agreement. No nonrigid warp."""

import cv2
import numpy as np
from measure import iou
from texture import rgb


def mask(frame):
    return rgb(frame, "mask")[:, :, 0] > 128


def pose(front):
    """Fit the two centre lines through isolated arm sections, not through the fingers."""
    m = mask(front)
    x, y, w, h = front["box"]
    result = []
    for side in [m, m[:, ::-1]]:
        rows = []
        for j in range(round(y + 0.26 * h), round(y + 0.44 * h)):
            u = np.where(side[j, : round(side.shape[1] / 2 - 0.108 * h)])[0]
            if len(u) > 0 and u[-1] - u[0] < 0.10 * h:
                rows.append([j, float((u[0] + u[-1]) * 0.5)])
        if len(rows) < h * 0.04:
            result.append(None)
            continue
        a = np.polyfit(*np.array(rows).T, 1)[0]
        result.append(round(float(np.degrees(np.arctan(-a))), 2))
    return result


def toe(frame, body):
    m = mask(frame)
    x, y, w, h = frame["box"]
    floor = y + h - 1
    strip = m[round(floor - h * (0.059 if body else 0.26)) : floor + 1]
    cols = np.where(strip.any(0))[0]
    length = cols[-1] - cols[0] + 1
    # Hold the ground line fixed. Body and close-up must both point right.
    s = 300 / length
    M = np.array([[s, 0, 10 - s * cols[0]], [0, s, 146 - s * floor]])
    chip = cv2.warpAffine(m.astype("uint8"), M, (320, 157), flags=cv2.INTER_NEAREST) > 0
    return chip, int(length)


def palm(front, body):
    """Find a transverse waist proximal to the fingers. Exclude the opposite limb."""
    m = mask(front)
    x, y, w, h = front["box"]
    if body:
        bin = m[
            round(y + 0.38 * h) : round(y + 0.68 * h), : round(x + w * 0.5 - 0.158 * h)
        ]
        yy, xx = np.where(bin)
        yy += round(y + 0.38 * h)
        # A wide hand can be angled away from vertical. The distal third of
        # the forearm supplies the reference direction.
        a = (yy > y + 0.39 * h) & (yy < y + 0.465 * h)
        lo, hi = 0.078 * h, 0.127 * h
    else:
        yy, xx = np.where(m)
        a = yy < y + 0.2 * h
        lo, hi = 0.58 * h, 0.91 * h
    if a.sum() < 50:
        raise ValueError("Arm not isolated")
    vx = np.polyfit(yy[a], xx[a], 1)[0]
    theta = np.arctan(np.clip(vx, -0.85, 0.85))
    rotation = np.array(
        [[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]]
    )
    u, v = rotation @ np.stack([xx, yy])
    t = np.rint(v.max() - v).astype(int)
    start, stop = round(lo), min(round(hi), t.max())
    small = np.full(t.max() + 1, np.inf)
    big = np.full(t.max() + 1, -np.inf)
    np.minimum.at(small, t, u)
    np.maximum.at(big, t, u)
    width = big - small
    width[~np.isfinite(width)] = max(width[np.isfinite(width)])
    kernel = max(3, round(lo * 0.035))
    smooth = np.convolve(width, np.ones(kernel) / kernel, mode="same")
    if stop <= start + kernel:
        raise ValueError("Missing wrist section")
    wrist = int(start + smooth[start:stop].argmin())
    center = 0.5 * (small[wrist] + big[wrist])
    point = rotation.T @ [center, v.max() - wrist]
    # Render equivalent length crops. A rotation search is allowed, and
    # handedness, digit lengths and gaps stay unchanged.
    s = 280 / wrist
    R = rotation * s
    M = np.column_stack([R, [190, 28] - R @ point])
    chip = cv2.warpAffine(m.astype("uint8"), M, (380, 350), flags=cv2.INTER_NEAREST) > 0
    return chip, dict(
        wrist=point.round(2).tolist(),
        length=wrist,
        width=round(float(smooth[wrist]), 1),
        edge=wrist in (start, stop - 1),
    )


def align(a, b):
    def score(angle):
        r = cv2.getRotationMatrix2D((190, 28), angle, 1)
        other = (
            cv2.warpAffine(b.astype("uint8"), r, (380, 350), flags=cv2.INTER_NEAREST)
            > 0
        )
        return iou(a[28:], other[28:])

    best = max((score(t), t) for t in range(-35, 36))
    return dict(iou=round(best[0], 4), degrees=best[1])


def inspect(body, detail, height):
    f = body["frames"]["Front"]
    a, body_wrist = palm(f, True)
    p = detail["frames"]["Palm"]
    b, part_wrist = palm(p, False)
    hand = align(a, b)
    projected = body_wrist["length"] * height * 1000 / f["box"][3]
    thumb = detail["frames"]["Thumb edge"]
    side = thumb["box"][2] * projected / part_wrist["length"]
    depth = rgb(p, "depth").mean(2)
    raw = np.percentile(depth[mask(p) & (depth > 8)], [5, 95])
    foot, span = toe(body["frames"]["Right"], True)
    lateral, px = toe(detail["frames"]["Outside"], False)
    short_range = detail["role"] not in (
        "fine-detail",
        "fine-extremities",
        "shaded-extremities",
    )
    unit = 10 / 9 if short_range else 1000 / 224
    return dict(
        armDegrees=pose(f),
        projectedHandMm=round(projected, 1),
        palm=hand,
        wristUncertain=body_wrist["edge"]
        or part_wrist["edge"]
        or abs(hand["degrees"]) == 35,
        bodyWrist=body_wrist,
        detailWrist=part_wrist,
        thumbEdgeWidthMm=round(side, 1),
        nominalPalmRangeMm=round(float(np.ptp(raw) * unit), 1),
        footIoU=round(iou(foot, lateral), 4),
        bodyFootPx=span,
        detailFootPx=px,
        projectedFootMm=round(
            float(span * height * 1000 / body["frames"]["Right"]["box"][3]), 1
        ),
    )


if __name__ == "__main__":
    from texture import sheet
    import sys
    import json

    for name in sys.argv[1:]:
        body, _ = sheet(name, "fine")
        detail, _ = sheet(name, "fine-detail")
        print(json.dumps({name: inspect(body, detail, body["inputs"]["height"])}))
