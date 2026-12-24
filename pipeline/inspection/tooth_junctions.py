"""Visible edge junctions, ordered from the midline without a mesh projection.

The end of the visible seam is an image landmark. It can slide with viewing
angle. Names label hypotheses, never certified tooth identities. For steep
profiles a clipped or fused front pair makes even the first rank uncertain.
"""

import numpy as np


def junction(left, right, slack):
    """Last row where adjacent regions approach, in pixel-centre coordinates."""
    if (
        left.shape != right.shape
        or left.ndim != 2
        or left.dtype != bool
        or right.dtype != bool
        or not 0 <= slack <= 40
    ):
        raise ValueError("Check silhouettes and pixel allowance")
    shared = left.any(1) & right.any(1)
    if not shared.any():
        return None
    y = np.where(shared)[0]
    x0 = left.shape[1] - 1 - left[y, ::-1].argmax(1)
    x1 = right[y].argmax(1)
    valid = np.where(abs(x1 - x0) <= 1 + slack)[0]
    if len(valid) < 6:
        return None
    i = valid[-1]
    return np.array([0.5 * (x0[i] + x1[i]), y[i] + 0.5])


def track_name(code):
    return "R" + str(-code) if code < 0 else ("L" + str(code) if code > 0 else "M")


def ordered(segments, step, profile, mark=None):
    if not 0.04 <= step <= 0.32 or profile not in (-1, 0, 1):
        raise ValueError("Check exposure")
    if not profile and (np.shape(mark) != (2,) or not np.isfinite(mark).all()):
        raise ValueError("Supply upper lip centre in the same crop")
    if not segments:
        return {}, {}
    area = segments[0].likely.shape
    for m in segments:
        if (
            m.likely.shape != area
            or any(
                r.shape != area or r.dtype != bool
                for r in (m.likely, m.core, m.possible)
            )
            or not m.likely.any()
            or not 0 <= m.agreement <= 1
            or m.arch not in (5, 6)
        ):
            raise ValueError("Check evidence for each tooth")
    ids = sorted(
        (int(i) for i, m in enumerate(segments) if m.arch == 5 and m.agreement >= 0.85),
        key=lambda i: np.median(np.where(segments[i].likely)[1]),
    )
    spans = {i: np.ptp(np.where(segments[i].likely)[1]) * step for i in ids}
    if len(ids) < 2:
        return {}, {}
    if profile:
        if profile > 0:
            ids = ids[::-1]
        # An extra narrow sliver past the foremost incisor can be its partner.
        if spans[ids[0]] < 0.62 * spans[ids[1]]:
            ids = ids[1:]
        names = {i: -profile * (j + 1) for j, i in enumerate(ids)}
        if profile > 0:
            ids = ids[::-1]
    else:
        centers = np.array([np.median(np.where(segments[i].likely)[1]) for i in ids])
        j = int(np.searchsorted(centers, mark[0]))
        if j == 0 or j == len(centers):
            return {}, {}
        names = {i: k - j + int(k >= j) for k, i in enumerate(ids)}
    contacts = {}
    for i, j in zip(ids, ids[1:]):
        if names[i] < 0 and names[j] > 0:
            code = 0
        elif names[i] < 0:
            code = names[j]
        else:
            code = names[i]
        h = []
        for w in ["likely", "core", "possible"]:
            for slack in [0.32, 0.64, 1.12]:
                v = junction(
                    getattr(segments[i], w), getattr(segments[j], w), slack / step
                )
                if v is not None:
                    h.append(v)
        if not h:
            continue
        vs = np.array(h)
        contacts[code] = dict(
            xy=np.median(vs, axis=0),
            span=np.ptp(vs, axis=0),
            samples=len(vs),
            segs=(i, j),
        )
    return contacts, names
