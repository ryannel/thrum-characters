"""Concern: can registration error account for off-line motion?"""

import argparse
from time import monotonic
import cv2
import numpy as np
from cache100 import valid, write
from inspection.records import checksum
from PIL import Image, ImageDraw
from ray_plot import label, BG, MINT, INK, ring
from ray_check import CACHE
from correspond import REF, read
from ray_tracks import (
    mapping,
    Sequence,
    STATES,
    CONTROL,
    paired,
    strip,
    apply,
    invert,
    anchors,
)
from fixed_skull import points as sift
from inspection.rigid_drift import Head
from outline_run import calibration
from pose_audit import lift, sampled, VARY
from registered import performance


def anchors3d(name, action):
    prev = read(REF)["pairs"][name]["tests"]
    tr = prev[action]
    mask, site = anchors(prev["neutral"]["live"])
    p, q = sift(tr["fixed"]).mutual(sift(tr["live"]))
    x, y = p.astype(int).T
    keep = mask[y, x]
    p, q = p[keep], q[keep]
    _, ids = np.unique(np.rint(p / 3).astype(int), axis=0, return_index=True)
    p, q = p[ids], q[ids]
    train = np.linalg.norm(apply(np.array(tr["matrix"]), q) - p, axis=1) < 3.0
    p, q = apply(mapping("smile", name), p), apply(mapping(action, name), q)
    test = np.arange(len(p)) % 4 == 0
    if len(p) != tr["distinct"] or test.sum() != tr["tested"]:
        raise ValueError("Check spatial support")
    return (
        p,
        q,
        train & ~test,
        test,
        site + np.array([[0, 0], [150.0, 0], [0.0, 120.0]]),
        0.0,
        np.eye(2, 3),
        np.eye(2, 3),
    )


def movement(data, cam, z, ref, scale, depth, zoom):
    src, query, train, test = lift(cam, data, z, ref, depth, scale)
    a = Head(cam, data[-2], src, data[1], query, train, test, 0.0, zoom=zoom)
    f = a.solve()
    A = np.c_[a.initial, np.ones(3)]
    motion = a.project(np.asarray(f["x"]), query)
    inv = np.linalg.solve(A, motion).T
    return inv, dict(f, ntrain=int(train.sum()), ntest=int(test.sum()))


def maps(pose, cal, angles, states):
    tracks = {(a, s): anchors3d(a, s) for a in angles for s in states if s != "smile"}
    for mode, c in cal.items():
        fields = {a: sampled(c[a], pose) for a in angles}
        for d, w in VARY:
            for zoom in (False, True):
                motion = {}
                quality = {}
                for (a, s), data in tracks.items():
                    x, record = movement(data, c[a], *fields[a], w, d, zoom)
                    motion[a, s] = x
                    quality[a + "_" + s] = record
                yield dict(mode=mode, depth=d, scale=w, zoom=zoom), motion, quality


def remap(sequence, original, correction):
    for j, k in enumerate(STATES):
        for a, x in original[j].items():
            if (a, k) in correction:
                sequence.transforms[j][a] = invert(correction[a, k]) @ np.vstack(
                    [x, [0.0, 0.0, 1.0]]
                )


def info(home, a, b):
    manifest = read(home / "audit.json")
    if checksum(home / "audit.json") != read(home / "report.json")["meta"]["receipt"]:
        raise ValueError("Check ray audit")
    file = home / (a + "_" + b + ".npz")
    if manifest["samples"][file.name] != checksum(file):
        raise ValueError("Check transfer samples")
    with np.load(file) as z:
        x, y = paired(z["photos"], z["rig"])
        x[:, 0] = np.nan
        sel = z["mouth"] & np.isfinite(x[:, 1, 0]) & (strip(x).count >= 4)
        return z["p"][sel], x[sel], y[sel]


def rgb(seq, j, k):
    with Image.open(seq.base[j].sources[k]) as im:
        return np.asarray(im.convert("RGB"))


def warped(actor, j, a, b, p):
    po = actor.transforms[j]
    direct, inverse = actor.base[j].pair(a, b)
    shift, _ = actor.mirror[j].pair(a, b)
    u = apply(invert(po[a]), p)
    q = np.mean(
        [v.at((u + 0.5) * 2 / [2048, 2560] - 1.0)[0] for v in [direct, shift]], 0
    )
    return u, (q + 1.0) * [1024, 1280] - 0.5


def color(src, xy, res):
    img = cv2.remap(src, xy.reshape(*res, 2).astype("f"), None, cv2.INTER_LINEAR)
    return img


def patches(home, out):
    a, b = "front", "right45"
    p, x, y = info(home, a, b)
    if len(p) < 12:
        raise ValueError("Sparse ray selection")
    seq = Sequence(STATES)
    obs, rig = paired(
        seq.follow(p, a, b), Sequence(CONTROL, known=True).follow(p, a, b)
    )
    np.testing.assert_allclose(obs[:, 1:], x[:, 1:], equal_nan=True)
    t = p.mean(0)
    h, w = np.ceil(2 * np.max(abs(p - t), 0)[::-1]).astype(int) + 112
    Y, X = np.mgrid[0:h, 0:w]
    pos = np.c_[X.ravel(), Y.ravel()] + t - [w / 2, h / 2]
    frame = Image.new("RGB", (5 * (w + 2), 4 * (h + 2) + 28), BG)
    d = ImageDraw.Draw(frame)
    snaps = []
    for j in range(1, len(STATES)):
        x0 = (w + 2) * (j - 1)
        label(d, (x0 + 2, 3), STATES[j], 19, INK, True)
        u, q = warped(seq, j, a, b, pos)
        gray = []
        for k, (eye, points) in enumerate([(a, u), (b, q)]):
            r = color(rgb(seq, j, eye), points, (h, w))
            base = Image.fromarray(r)
            mask = np.isfinite(x[:, j, 0])
            for dot in p[mask]:
                pt = dot - t + [w / 2, h / 2]
                ring(ImageDraw.Draw(base), pt, MINT, 3)
            frame.paste(base, (x0, 28 + k * (h + 2)))
            value = cv2.cvtColor(r, cv2.COLOR_RGB2GRAY).astype("f")
            gray.append(value)
            sharp = cv2.GaussianBlur(value, (0, 0), 1.0) - cv2.GaussianBlur(
                value, (0, 0), 6.0
            )
            frame.paste(
                Image.fromarray((sharp * 6 + 128).clip(0, 255).astype("B")),
                (x0, 28 + (k + 2) * (h + 2)),
            )
        snaps.append((gray, q.reshape(h, w, 2)))
    frame.save(out / "check.jpg", quality=97, subsampling=0)
    summary = {}
    for detail, scale, rad in [(0.6, 2.0, 14), (1.0, 6.0, 21), (2.0, 13.0, 30)]:
        corrected = np.full_like(x, np.nan)
        results = {}
        for j, (gray, q) in enumerate(snaps, 1):
            S, T = [
                cv2.GaussianBlur(c, (0, 0), detail) - cv2.GaussianBlur(c, (0, 0), scale)
                for c in gray
            ]
            part = []
            for i, v in enumerate(p):
                if not np.isfinite(x[i, j, 0]):
                    continue
                u0, v0 = np.rint(v - t + [w / 2, h / 2]).astype(int)

                def window(f, z):
                    return f[v0 - z : v0 + z + 1, u0 - z : u0 + z + 1]

                margin = 19
                z = cv2.matchTemplate(
                    window(T, rad + margin), window(S, rad), cv2.TM_CCOEFF_NORMED
                )
                score = z.max()
                dv, du = np.unravel_index(z.argmax(), z.shape)
                y0, x0 = np.indices(z.shape)
                other = z[np.hypot(y0 - dv, x0 - du) > 5].max()
                band = score - other
                du, dv = du - margin, dv - margin
                idiff = np.hypot(du, dv)
                part.append([score, band, idiff, z[margin, margin]])
                if score > 0.55 and band > 0.08 and idiff < 8:
                    correction = apply(
                        seq.transforms[j][b], q[[v0 + dv, v0], [u0 + du, u0]]
                    )
                    corrected[i, j] = x[i, j] + correction[0] - correction[1]
            results[STATES[j]] = dict(
                examined=len(part),
                medians=np.median(part, axis=0).tolist() if part else [],
                passed=int(np.isfinite(corrected[:, j, 0]).sum()),
            )
        X, Y = strip(corrected), strip(np.where(np.isfinite(corrected), x, np.nan))
        ids = np.isfinite(X.radius)
        summary[str(detail)] = dict(
            records=results,
            three=int(ids.sum()),
            four=int(sum(X.count >= 4)),
            errors=X.radius[ids].tolist(),
            prior=Y.radius[ids].tolist(),
        )
        print(detail, summary[str(detail)]["three"], summary[str(detail)]["four"])
    return summary


def evaluate(home):
    a, b = "front", "right45"
    p, x, y = info(home, a, b)
    active = np.isfinite(x).all(2)
    xs = Sequence(STATES)
    _, pose = next(performance("contour3", ["smile"], 1))
    info0, cal = calibration("origin2")
    old = [d.copy() for d in xs.transforms]
    runs = []
    for desc, motion, quality in maps(pose, cal, (a, b), STATES[2:]):
        remap(xs, old, motion)
        q = xs.follow(p, a, b)
        data = np.where(active[..., None], q, np.nan)
        ok = (np.isfinite(data).all(2) == active).all(1)
        med = (
            [
                float(np.median(strip(v).radius[ok]))
                for v in [x, data, np.where(active[..., None], y, np.nan)]
            ]
            if ok.any()
            else None
        )
        runs.append(
            dict(settings=desc, control=quality, kept=int(ok.sum()), medians=med)
        )
    return runs


def run(label, source="rays4"):
    started = monotonic()
    out = CACHE / valid(label)
    out.mkdir()
    home = CACHE / valid(source)
    raw = patches(home, out)
    moved = evaluate(home)
    tested = [row["medians"] for row in moved if row["medians"]]
    if tested:
        print(len(tested), np.min(tested, axis=0), np.max(tested, axis=0))
    write(
        out / "uncertainty.json",
        dict(
            input=checksum(home / "audit.json"),
            texture=raw,
            results=moved,
            seconds=round(monotonic() - started, 2),
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("label")
    cli.add_argument("--source", default="rays4")
    run(**vars(cli.parse_args()))
