"""Visible crown hypotheses from the frozen source, with an independent mirror check."""

import cv2
import numpy as np
from dataclasses import dataclass
from inspection.records import checksum, token
from inspection.sam import stamp
from inspection.visibility import dice


@dataclass(frozen=True)
class Patch:
    mask: np.ndarray
    arch: int
    quality: float
    repeats: int


@dataclass(frozen=True)
class Reading:
    arch: int
    core: np.ndarray
    likely: np.ndarray
    possible: np.ndarray
    agreement: float
    quality: float
    repeats: int


def choices(d, rgb, step, flip=False, g=None):
    if not 0.04 <= step <= 0.32:
        raise ValueError("Check scale")
    stamp(rgb)
    pos = d["points"]
    if (
        pos.ndim != 2
        or pos.shape[1:] != (2,)
        or d["masks"].shape != (len(pos), 3, 256, 32)
        or d["masks"].dtype != np.uint8
        or any(d[q].shape != (len(pos), 3) for q in ["scores", "stability"])
    ):
        raise ValueError("Check SAM outputs")
    masks = np.unpackbits(d["masks"], axis=-1).reshape(-1, 256, 256)
    score = d["scores"].ravel()
    stab = d["stability"].ravel()
    if (
        not np.isfinite(score + stab).all()
        or not np.isfinite(pos).all()
        or np.any((stab < 0) | (stab > 1))
    ):
        raise ValueError("Check predicted masks")
    r, green, b = (
        cv2.resize(rgb, (256, 256), interpolation=cv2.INTER_AREA)
        .astype(float)
        .transpose(2, 0, 1)
    )
    w, h = np.array(rgb.shape[1::-1]) * step / 256.0
    points = d["points"] * 256.0 / rgb.shape[1::-1]
    if np.any(points < 0) or np.any(points >= 256):
        raise ValueError("Point outside crop")
    if g is not None:
        cues = np.stack(
            [
                cv2.resize(
                    g[name].likely.astype("f"), (256, 256), interpolation=cv2.INTER_AREA
                )
                for name in ("upper_teeth", "lower_teeth")
            ]
        )
    candidates = []
    for i in np.flatnonzero((score >= 0.7) & (stab >= 0.78)):
        m = masks[i]
        u, v = points[i // 3].astype(int)
        _, cc = cv2.connectedComponents(m)
        if not cc[v, u]:
            continue
        one = cc == cc[v, u]
        if flip:
            one = one[:, ::-1].copy()
        y, x = np.nonzero(one)
        area = len(x) * w * h
        if not 3.2 < area < 132.0:
            continue
        dw = (np.ptp(x) + 1) * w
        dh = (np.ptp(y) + 1) * h
        if (
            not 0.15 < dw / dh < 1.82
            or dw > 12.2
            or dh > 14.1
            or area / (dw * dh) < 0.36
        ):
            continue
        chroma = np.median(green[y, x] / np.maximum(1.0, r[y, x]))
        if chroma < 0.52 or np.median(green[y, x]) < 40:
            continue
        if g is None:
            # Canonical legacy crop. Reject lower row candidates prior to
            # scoring against the old annotation. No per-person settings.
            if y.mean() / 256.0 > 0.54 or chroma < 0.66:
                continue
            arch = 5
        else:
            evidence = cues[:, one].mean(1)
            if np.max(evidence) < 0.42 or abs(evidence[0] - evidence[1]) < 0.19:
                continue
            arch = int(5 + np.argmax(evidence))
        candidates.append((float(score[i] + 0.34 * stab[i]), arch, one, i // 3))
    keep = []
    support = []
    for value, arch, m, index in sorted(candidates, key=lambda x: -x[0]):
        repeated = False
        for j, (best, label, n) in enumerate(keep):
            over = np.sum(n & m)
            if over > 0.27 * min(n.sum(), m.sum()):
                if label == arch and over > 0.70 * max(n.sum(), m.sum()):
                    support[j].add(index)
                repeated = True
                break
        if not repeated:
            keep.append((value, arch, m))
            support.append({index})
    return [
        Patch(m, arch, value, len(indices))
        for (value, arch, m), indices in zip(keep, support, strict=True)
    ]


def consensus(x, y, size):
    from scipy.optimize import linear_sum_assignment

    if not len(x) or not len(y):
        return []
    cost = np.array(
        [[dice(q.mask, p.mask) if p.arch == q.arch else 0.0 for q in y] for p in x]
    )
    i, j = linear_sum_assignment(-cost)
    out = []
    for a, b in zip(i, j):
        if cost[a, b] < 0.68:
            continue
        p, q = x[a], y[b]
        area = lambda m: cv2.resize(m.astype("f"), size, interpolation=cv2.INTER_LINEAR)
        m, n = area(p.mask), area(q.mask)
        out.append(
            Reading(
                p.arch,
                (m > 0.6) & (n > 0.6),
                m + n >= 1.0,
                (m > 0.18) | (n > 0.18),
                float(cost[a, b]),
                0.5 * (p.quality + q.quality),
                int(p.repeats + q.repeats),
            )
        )
    return out


def decode(directory, entry, rgb, g):
    if entry["crop"] != stamp(rgb) or len(entry["runs"]) != 2:
        raise ValueError("Different survey input")
    views = []
    for flip, r in zip((False, True), entry["runs"], strict=True):
        file = directory / token(r["file"])
        if checksum(file) != r["hash"] or r["mirror"] != flip:
            raise ValueError("Check mask receipt")
        with np.load(file, allow_pickle=False) as data:
            views.append(choices(data, rgb, entry["step"], flip, g))
    return consensus(*views, rgb.shape[1::-1])
