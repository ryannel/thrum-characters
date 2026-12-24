"""Associate independent image patches with a fixed, articulated template.

A tooth number describes a slot on our template. No true labels are assumed
for generated views. Reject cross-arch, unstable and foreshortened matches.
Never recompute the assignments when measuring a new sculpt.
"""

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from inspection.tooth_depth import order
from inspection.visibility import dice
from raster import raster


def crown_ids(pose):
    n = np.zeros(len(pose.tri), int)
    for k in (5, 6):
        group = pose.part == k
        row, _ = order(pose.neutral, pose.tri[group])
        n[group] = row + (0 if k == 5 else 20)
    return n


def name(i):
    if i == 0:
        return "?"
    k = i - 20 if i > 10 else i
    if not 1 <= abs(k) <= 7:
        raise ValueError("Check dental ID")
    return ("U" if i < 10 else "L") + ("R" if k < 0 else "L") + str(abs(k))


def screen(shot, pose, mode="visible"):
    proj = shot.plane.clip(shot.camera.project(pose.action))
    faces = crown_ids(pose)
    if mode == "crowns":
        use = faces != 0
    elif mode == "arch":
        use = (faces != 0) | (pose.part == 8)
    elif mode == "visible":
        use = np.ones(len(faces), bool)
    else:
        raise ValueError("Check occluders")
    hit, _, _ = raster(proj, pose.tri[use], *shot.plane.size)
    return np.where(hit < 0, 0, faces[use][hit])


def measures(m):
    y, x = np.nonzero(m)
    if not len(y):
        raise ValueError("Empty crown")
    return np.array([y.mean(), x.mean()]), len(y)


def anchored(readings):
    """For centred, front-facing legacy crops only. Never read a label."""
    if len(readings) < 6:
        raise ValueError("Not enough teeth")
    size = readings[0].likely.shape
    if any(r.likely.shape != size or r.arch != 5 for r in readings):
        raise ValueError("Check source")
    x = np.array([measures(r.likely)[0][1] for r in readings]) - size[1] / 2
    result = {}
    for side in (-1, 1):
        ids = np.flatnonzero(side * x > 0)
        if len(ids) < 3:
            raise ValueError("Missing half-arch")
        for i, k in enumerate(ids[np.argsort(abs(x[ids]))[:3]]):
            result[side * (i + 1)] = int(k)
    return result


def match_matrix(readings, projected, exposed, pitch):
    options = np.setdiff1d(np.unique(projected), [0])
    sizes = [measures(r.likely) for r in readings]
    score = np.full((len(readings), len(options)), -1.0)
    radius = max(1, int(round(0.80 / pitch)))
    kernel = np.ones((2 * radius + 1,) * 2, "B")
    for j, key in enumerate(options):

        def match(m):
            if not m.any():
                return np.zeros(len(readings))
            center, area = measures(m)
            wide = cv2.dilate(m.astype("B"), kernel) > 0
            return np.array(
                [
                    0.52 * dice(r.likely, m)
                    + 0.25 * (r.likely & wide).sum() / n
                    + 0.23 * np.exp(-np.linalg.norm(center - c) * pitch / 3.5)
                    for r, (c, n) in zip(readings, sizes, strict=True)
                ]
            )

        p = match(projected == key)
        q = match(exposed == key)
        permitted = np.array([(r.arch == 5) == (key < 10) for r in readings], bool)
        score[permitted, j] = (0.70 * p + 0.14 * np.maximum(p, q) + 0.16 * q)[permitted]
    return options, score


def identify(readings, projected, exposed, pitch, profile=0):
    if not readings:
        return []
    if (
        not 0.04 <= pitch <= 0.32
        or projected.shape != exposed.shape
        or profile not in (-1, 0, 1)
        or any(
            r.likely.shape != projected.shape or r.arch not in (5, 6) for r in readings
        )
    ):
        raise ValueError("Check calibrated tooth photos")
    options, score = match_matrix(readings, projected, exposed, pitch)
    score = np.hstack([score, np.full((len(score), len(score)), 0.30)])
    a, b = linear_sum_assignment(-score)
    result = []
    for u, j in zip(a, b, strict=True):
        if j >= len(options):
            continue
        choice = int(options[j])
        confidence = float(score[u, j])
        margin = float(score[u, j] - np.delete(score[u], j).max())
        r = readings[u]
        k = choice if choice < 10 else choice - 20
        reason = []
        if profile and k * profile > 0:
            reason.append("far")
        # From profile a single blob at the tip often covers both incisors
        # and a canine. Even large overlap cannot certify one tooth's outline.
        if profile and abs(k) <= 3:
            reason.append("overlap")
        if confidence < 0.56 or margin < 0.12:
            reason.append("match")
        if r.agreement < 0.86 or r.repeats < 3:
            reason.append("support")
        if r.core.sum() * pitch * pitch < 9:
            reason.append("area")
        result.append(
            dict(
                number=choice,
                index=int(u),
                score=confidence,
                margin=margin,
                disputed=reason,
            )
        )
    # Assigning two neighboring outlines in the wrong order must not squeeze
    # one tooth into the slot next to it. Catch reversals on the near arch.
    for i, x in enumerate(result):
        for y in result[:i]:
            p, q = x["number"], y["number"]
            if (p > 10) != (q > 10) or (x["disputed"] or y["disputed"]):
                continue
            u, v = [measures(readings[z["index"]].likely)[0][1] for z in (x, y)]
            if (p - q) * (u - v) <= 0:
                x["disputed"].append("order")
                y["disputed"].append("order")
    return result


def corroborate(frames):
    seen = {}
    for frame in frames:
        for x in frame["assignments"]:
            if not x["disputed"]:
                seen.setdefault(x["number"], set()).add(frame["bearing"])
    for frame in frames:
        for x in frame["assignments"]:
            if len(seen.get(x["number"], [])) < 2:
                x["disputed"].append("single view")
    return {name(k): sorted(v) for k, v in sorted(seen.items())}
