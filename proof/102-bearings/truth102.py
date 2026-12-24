"""Known surface experiment for property transfers across a turn."""

import argparse
from time import monotonic
import numpy as np
from PIL import Image, ImageDraw
from cache100 import valid, read, write
from correspond import BASE, ORDER, PAIRS, EXTRA
from paths102 import Photos
from known import load_geometry, front, extended
from inspection.dense_match import epipolar, fundamental, sample
from inspection.crown_address import crown_ids, name
from plates import label, INK, BG, MUTED, AMBER, MINT


class Rig:
    def __init__(self, src):
        meta = read(BASE / valid(src) / "control.json")
        a = meta["identity"]
        pose, cams, identity = load_geometry(
            a["master"], a["setting"], a["mode"], a["level"], a.get("action", "smile")
        )
        if a != identity:
            raise ValueError("Check rig calibration")
        self.v = pose.neutral if meta["neutral"] else pose.action
        self.t = pose.tri
        self.part = pose.part
        self.cams = extended(cams)
        self.slot = crown_ids(pose)
        self.view = {}
        self.proj = {}
        for k, c in self.cams.items():
            h, _, z = front(self.v, self.t, c)
            self.view[k] = (h, z)
            self.proj[k] = c.project(self.v)

    def back(self, k, p):
        """Use true perspective interpolation on a covering triangle.
        Misses at subpixel features are unknown.
        """
        c = self.cams[k]
        h, z = self.view[k]
        i, j = np.floor(p).astype(int).T
        a = self.proj[k]
        best = np.full(len(p), -np.inf)
        hit = np.full(len(p), -1)
        for x, y in [(i, j), (i + 1, j), (i, j + 1), (i + 1, j + 1)]:
            ok = (x >= 0) & (x < h.shape[1]) & (y >= 0) & (y < h.shape[0])
            ix = np.flatnonzero(ok)
            f = h[y[ok], x[ok]]
            x0, x1, x2 = a[self.t[f]].transpose(1, 0, 2)
            ax, ay = (x1 - x0)[:, :2].T
            bx, by = (x2 - x0)[:, :2].T
            rx, ry = (p[ok] - x0[:, :2]).T
            det = ax * by - ay * bx
            den = np.where(abs(det) > 1.0e-9, det, np.nan)
            u = (by * rx - bx * ry) / den
            v = (ax * ry - ay * rx) / den
            w = np.c_[1 - u - v, u, v]
            dz = a[self.t[f], 2]
            perspective = w / (1 - c.inverse * dz)
            d = np.sum(perspective * dz, axis=1) / np.sum(perspective, axis=1)
            use = (w.min(1) > -1.0e-6) & (f >= 0) & (d > best[ix])
            best[ix[use]] = d[use]
            hit[ix[use]] = f[use]
        v = c.back(np.c_[p, np.where(hit >= 0, best, 0.0)])
        return v, hit

    def labels(self, k, p):
        raw = np.rint(np.where(np.isfinite(p), p, -1)).astype(int)
        x, y = raw.T
        h, _ = self.view[k]
        ok = (x >= 0) & (x < h.shape[1]) & (y >= 0) & (y < h.shape[0])
        r = np.zeros(len(x), int)
        f = h[y[ok], x[ok]]
        r[ok] = np.where(f >= 0, self.slot[f], 0)
        return r

    def truth(self, a, b, p):
        w, f = self.back(a, p)
        q = self.cams[b].project(w)[:, :2]
        u, g = self.back(b, q)
        vis = (f >= 0) & (g >= 0) & (np.linalg.norm(w - u, axis=1) < 0.01)
        return (
            np.where(f >= 0, self.part[f], 0),
            np.where(f >= 0, self.slot[f], 0),
            q,
            vis,
        )


def summary(error, mask, correct, vis):
    selected = mask & vis
    out = dict(accepted=int(mask.sum()), visible=int(selected.sum()))
    if selected.any():
        subset = error[selected]
        out.update(
            median=float(np.median(subset)),
            p90=float(np.quantile(subset, 0.90)),
            correct=int(sum(correct[selected])),
            near=int(sum(subset < 6.0)),
        )
    return out


def evaluate(actor, rig, a, b, via=None):
    tracks = actor.track(a, b)
    p = tracks.p
    tags, slots, q, vis = rig.truth(a, b, p)
    modes = {"direct": actor.transfer([a, b], p)}
    if via:
        modes["through"] = actor.transfer([a, via, b], p)
    shared = np.logical_and.reduce([item.keep for item in modes.values()])
    evals = {}
    for title, r in modes.items():
        dest = rig.labels(b, r.q)
        e = np.linalg.norm(r.q - q, axis=1)
        stats = {}
        for zone, area in [
            ("skin", tags == 1),
            ("upper", tags == 5),
            ("lower", tags == 6),
        ]:
            stats[zone] = summary(e, area & r.keep, dest == slots, vis)
            if via:
                stats[zone + "_shared"] = summary(e, area & shared, dest == slots, vis)
        evals[title] = stats
    common = shared & vis & (tags == 5)
    item = None
    if via and common.any():
        direct, through = modes.values()
        # Pick the median direct miss on shared upper support.
        e = np.linalg.norm(direct.q - q, axis=1)
        ids = np.flatnonzero(common)
        i = ids[np.argsort(e[common])[len(ids) // 2]]
        item = dict(source=p[i].tolist(), projection=q[i].tolist(), slot=name(slots[i]))
        for title, r in modes.items():
            item[title] = dict(
                xy=r.q[i].tolist(),
                error=float(np.linalg.norm(r.q[i] - q[i])),
                slot=name(rig.labels(b, r.q[i : i + 1])[0]),
                cycle=float(r.cycle[i]),
                overlap=float(r.reliability[i]),
            )
    return dict(scores=evals, witness=item)


def crop(path, center, points):
    w, h = 420, 270
    with Image.open(path) as im:
        if im.size != (1024, 1280):
            raise ValueError("Check render")
        org = np.rint((np.asarray(center) + 0.5) * 0.5 - 0.5 - [w / 4, h / 4]).astype(
            int
        )
        region = im.crop((*org, *(org + [w // 2, h // 2]))).resize(
            (w, h), Image.Resampling.LANCZOS
        )
    d = ImageDraw.Draw(region)
    for p, c in points:
        x, y = np.asarray(p) - 2 * org
        d.ellipse((x - 6, y - 6, x + 6, y + 6), outline=BG, width=4)
        d.ellipse((x - 5, y - 5, x + 5, y + 5), outline=c, width=2)
    return region


def example(actor, row, a, b, via):
    q = row["witness"]
    center = np.array(q["projection"])
    canvas = Image.new("RGB", (1302, 434), BG)
    brush = ImageDraw.Draw(canvas)
    label(
        brush, (12, 10), "The same rigid teeth    /    " + a + " to " + b, 25, INK, True
    )
    label(brush, (927, 15), "Known point", 18, MINT, True)
    label(brush, (1108, 15), "Prediction", 18, AMBER, True)
    for i, k in enumerate(["source", "direct", "through"]):
        x = 12 + 430 * i
        pts = (
            [(q["projection"], MINT), (q[k]["xy"], AMBER)]
            if i
            else [(q["source"], MINT)]
        )
        tile = crop(actor.sources[b if i else a], center if i else q["source"], pts)
        canvas.paste(tile, (x, 85))
        title = (
            "Start   ·   " + q["slot"]
            if i == 0
            else ("Direct" if i == 1 else "Through " + via) + "    ·    " + q[k]["slot"]
        )
        label(brush, (x, 54), title, 19, INK, True)
        if i:
            label(
                brush,
                (x, 369),
                "Miss   %.1f px    /    cycle   %.1f px"
                % (q[k]["error"], q[k]["cycle"]),
                18,
                AMBER,
                True,
            )
    n = row["scores"]["direct"]["upper_shared"]["visible"]
    label(brush, (12, 369), "%d shared upper samples" % n, 18, MINT, True)
    label(
        brush,
        (12, 404),
        "Representative of the shared pixels at median direct error. Distance in 2048 × 2560 image coordinates.",
        16,
        MUTED,
    )
    return canvas


def run(label, tag="field1", master="clay2"):
    t = monotonic()
    out = BASE / valid(label)
    out.mkdir()
    actor = Photos(tag, master, True)
    rig = Rig(master)
    result = {}
    for a, b in actor.pairs:
        via = (
            "right45"
            if b in ("low", "right") and a in ("front", "low")
            else "left45" if b == "left" and a in ("front", "low") else None
        )
        row = evaluate(actor, rig, a, b, via)
        key = a + "_" + b
        result[key] = row
        print(
            key,
            [
                {
                    k: v
                    for k, v in r["upper"].items()
                    if k in ("visible", "correct", "median")
                }
                for r in row["scores"].values()
            ],
            flush=True,
        )
        if row["witness"] is not None:
            example(actor, row, a, b, via).save(
                out / (key + ".jpg"), quality=97, subsampling=0
            )
    elapsed = round(monotonic() - t, 2)
    write(
        out / "control.json",
        dict(inputs=actor.fingerprints, results=result, seconds=elapsed),
    )
    print(label, elapsed)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("label")
    cli.add_argument("--master", default="clay2")
    cli.add_argument("--tag", default="field1")
    run(**vars(cli.parse_args()))
