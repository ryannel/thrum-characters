"""Read the same ray in each state, with no shape or camera fit."""

import numpy as np
import cv2
from cache100 import read
from correspond import REF, ORDER, RELATED, PAIRS
from paths102 import Photos
from harness.stage import apply, invert
from fixed_skull import anchors, source, person
from inspection.dense_match import sample
from inspection.ray_motion import strip

STATES = ("neutral", "smile", *RELATED)
CONTROL = ("calm2", "clay2", *["clay" + k for k in RELATED])
EDGES = tuple((a, b) for a, b in PAIRS if "right" not in (a, b))


def reference(face):
    return read(REF)["pairs"][face]["tests"]["neutral"]["live"]


def area(face, *, omit_mouth=False):
    key = reference(face) if face != "left45" else "cleft45"
    rgb, m, _ = source(key)
    h, w = rgb.shape[:2]
    base = person(key, (w, h))
    band = cv2.erode(base.astype("B"), np.ones((23, 23), "B"))
    band[:150] = 0
    band[int(m[152, 1]) - 6 :] = 0
    if omit_mouth:
        a = m[[0, 13, 14, 61, 291, 17]]
        cv2.rectangle(
            band, np.int32(a.min(0) - [65, 48]), np.int32(a.max(0) + [65, 48]), 0, -1
        )
    return band


def samples(k, step=14):
    head, site = anchors(reference(k))
    mask = area(k)
    y, x = np.mgrid[8:1650:step, 8:1950:step]
    p = np.c_[x.ravel(), y.ravel()].astype(float)
    p = p[sample(mask, p) > 0.99]
    mouth = np.linalg.norm((p - site) / [250, 136], axis=1) < 1.0
    upper = (sample(head.astype("B"), p) > 0.99) & ~mouth
    return p, dict(mouth=mouth, head=upper, other=~(upper | mouth)), site


def mapping(tag, view):
    tests = read(REF)["pairs"][view]["tests"]
    if tag == "neutral":
        return np.eye(2, 3)
    t = tests["neutral"]
    if not t["reliable"]:
        raise ValueError("Check registration")
    post = invert(np.asarray(t["matrix"]))
    if tag == "smile":
        return post
    u = tests[tag]
    if not u["reliable"] or u["fixed_sha"] != t["fixed_sha"]:
        raise ValueError("Check action")
    return post @ np.vstack([np.asarray(u["matrix"]), [0.0, 0.0, 1.0]])


class Sequence:
    def __init__(self, names, base="field1", mirror="flip1", *, known=False):
        if len(names) != len(STATES) or len(set(names)) != len(names) or base == mirror:
            raise ValueError("Check exposures")
        self.base = [Photos(base, n) for n in names]
        self.mirror = [Photos(mirror, n) for n in names]
        self.known = known
        self.transforms = [
            {k: np.eye(2, 3) if known else mapping(act, k) for k in item.sources}
            for item, act in zip(self.base, STATES)
        ]
        if known:
            from correspond import BASE

            meta = [read(BASE / n / "control.json") for n in names]
            common = dict(meta[0]["identity"])
            for state, row in zip(STATES, meta):
                identity = dict(row["identity"])
                act = identity.pop("action", "smile")
                expected = "smile" if state == "neutral" else state
                if (
                    row["neutral"] != (state == "neutral")
                    or act != expected
                    or identity != common
                    or row["lights"] != meta[0]["lights"]
                ):
                    raise ValueError("Mixed control inputs")

    def follow(self, p, a, b, tol=6.0, only=False):
        rows = []
        for seq, r, tf in zip(self.base, self.mirror, self.transforms):
            if a not in tf or b not in tf:
                rows.append(np.full_like(p, np.nan, dtype=float))
                continue
            u = apply(invert(tf[a]), p)
            x = seq.transfer([a, b], u)
            y = r.transfer([a, b], u)
            if seq.sample[:2] != r.sample[:2] or seq.sample[2] or not r.sample[2]:
                raise ValueError("Check reflection pair")
            q = x.q if only else (x.q + y.q) / 2
            ok = x.keep & y.keep & (np.linalg.norm(x.q - y.q, axis=1) < tol)
            rows.append(np.where(ok[:, None], apply(tf[b], q), np.nan))
        return np.stack(rows, axis=1)

    def inputs(self, a, b):
        return {
            state: {k: d.inputs[k] for k in (a, b)}
            for state, d in zip(STATES, self.base)
            if a in d.inputs and b in d.inputs
        }

    def receipts(self):
        return [v.fingerprints for v in [*self.base, *self.mirror]]


def paired(x, y):
    mask = np.isfinite(x).all(2) & np.isfinite(y).all(2)
    return np.where(mask[..., None], x, np.nan), np.where(mask[..., None], y, np.nan)
