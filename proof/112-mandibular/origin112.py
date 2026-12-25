"""Locate the first stage changing incisal and cervical spacing of the lower row."""

from time import monotonic
import argparse
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation
from cache100 import ROOT, valid, write, digest
from harness.dental import arches
from harness.crown_chain import split, Layout, Spacing
from harness.paired_bite import transfer
from inspection.tooth_depth import order
from inspection.proximal import Facing
from inspection.projection import Screen, directions
from joints111 import IDS, PAIRS, ARCH
from bite107 import read_fit, source, jaws
from trace107 import load
from bind107 import Stage
from plates import label, clay, MINT, AMBER, MUTED, INK, BG
from raster import raster

OUT = ROOT / ".cache/review112"
CENTRAL = PAIRS[4:-4]


def labels(s):
    m = s.m
    j = m["teeth"]
    t = m["tri"][m["part"] == 6]
    q = np.searchsorted(j, t)
    if not np.array_equal(j[q], t) or not m["moving"][q].all():
        raise ValueError("Check lower ownership")
    slot = order(m["rest"][j], q)[0]
    return {i: q[slot == i] for i in IDS}


def probe(p, ts, step=0.035, pairs=CENTRAL):
    records = {}
    for pair in pairs:
        a, b = pair
        first, second = [p[np.unique(ts[k])] for k in pair]
        n, d = split(first, second)
        if d < 0.0:
            records[str(pair)] = dict(separable=False)
            continue
        f = Facing.locate(first, second, n, up=(0, -1.0, 0))
        scan = f.scan(p, ts[a], ts[b], step=step)
        height = min(np.ptp(f.local(row)[:, 1]) for row in (first, second))
        z = (scan.origin[1] + np.arange(len(scan.gaps)) * step) / height
        slit = scan.gaps.min(1)
        coeff = [0.05, 0.20, 0.40, 0.60, 0.80]
        bins = [float(slit[(z >= u) & (z < u + 0.15)].min()) for u in coeff]
        if not np.isfinite(bins).all():
            raise ValueError("Check visible opposing surfaces")
        records[str(pair)] = dict(
            separable=True,
            closest=scan.summary(),
            normal=n.tolist(),
            z=float(z[slit.argmin()]),
            bins=bins,
            height=float(height),
            plane=d,
        )
    return records


def render(p, ts, angle=0, light=-46):
    # A rigid display translation and common orthographic magnification.
    t = np.vstack([ts[i] for i in IDS])
    x = p[np.unique(np.vstack([ts[i] for i in (-1, 1)]))].mean(0)
    R = Rotation.from_rotvec([0, np.deg2rad(angle), 0]).as_matrix()
    q = (p - x) @ R.T
    h, b, d = raster(q * [27.0, -27.0, 1.0] + [536, 177, 0], t, 1072, 354)
    n = directions(p, t)
    s = Screen(h, b, d, None, np.where(h < 0, 0, 6))
    s.normal = (s.sample(n, t) @ R.T).astype("f")
    return clay(s, 1.0 / 27.0, light=light)


def cards(folder, ts, items, data):
    w = 529
    out = Image.new("RGB", (2 * w + 24, 44 + 204 * len(items)), BG)
    ink = ImageDraw.Draw(out)
    label(ink, (10, 10), "Lower arch    /    Facing surfaces", 21, INK, True)
    label(ink, (w + 14, 11), "Closest point from cutting edge to neck", 18, MUTED)
    for i, (tag, p) in enumerate(items.items()):
        y = 46 + 204 * i
        out.paste(render(p, ts).resize((w, 174), Image.Resampling.LANCZOS), (9, y))
        label(ink, (13, y + 176), tag, 17, INK, True)
        x = w + 16
        for j, pair in enumerate(CENTRAL):
            r = data[tag][str(pair)]
            y0 = y + 1 + j * 33
            label(ink, (x, y0), "%+d    %+d" % pair, 16, MUTED)
            if r["separable"]:
                f = float(r["z"])
                ink.rectangle((x + 87, y0 + 5, x + 392, y0 + 14), fill=(43, 60, 67))
                xx = round(x + 87 + f * 305)
                ink.rectangle(
                    (xx - 2, y0 + 2, xx + 2, y0 + 17), fill=MINT if f < 0.5 else AMBER
                )
                label(ink, (x + 406, y0), "%d%%" % round(100 * f), 15, INK)
            else:
                label(ink, (x + 90, y0), "Cannot separate by plane", 16, AMBER)
        r = data[tag][str((-1, 1))]
        if r["separable"]:
            label(
                ink,
                (x + 2, y + 176),
                "Centre   /   %.2f mm in first 5–20%% of height" % r["bins"][0],
                16,
                MUTED,
            )
    out.save(folder / "comparison.jpg", quality=96, subsampling=0)


class Transfer:
    def __init__(self, src="ridge3", prior="seat1"):
        s = self.s = Stage(src, "travel6")
        m = s.m
        j = self.j = m["teeth"]
        doc, z = load(prior, "jaws")
        f = source("fields1")
        arc, t, lab = jaws(f.poses[doc["host"]])
        low = self.low = Layout.from_mesh(arc.rest[arc.moving], t, lab)
        high, x = read_fit(f, doc["prior"], "contour3_" + doc["lens"] + "_lift_14_all")
        if (
            doc["inputs"] != f.meta["seal"]
            or not np.array_equal(arc.moving, m["moving"])
            or not np.array_equal(s.m["rest"][j], arc.rest)
            and np.max(abs(m["rest"][j] - arc.rest)) > 5e-5
        ):
            raise ValueError("Check parent geometry")
        self.base = s.position(s.names.index("rest"))[j]
        self.ts = labels(s)
        self.moving = arc.moving
        self.original = arc.rest.copy()
        self.high = high
        self.x = x
        self.seal = dict(
            study=src,
            shape=digest(ARCH / src / "bind.json"),
            source=digest(ARCH / prior / "jaws.json"),
        )
        self.levels = {}
        for use, k in ((False, "direct"), (True, "coupled")):
            q = transfer(high, x, low, spacing=use)
            saved = z["lift14_" + k]
            if np.max(abs(saved[arc.moving] - q)) > 1.0e-6:
                raise ValueError("Check transfer")
            self.levels[k] = saved
        for k in ("settled", "travel"):
            self.levels[k] = z["lift14_" + k]
        self.seat = (
            self.levels["travel"][arc.moving] - self.levels["coupled"][arc.moving]
        )
        if np.max(np.ptp(self.seat, axis=0)) > 1.0e-6:
            raise ValueError("Expected rigid settling")
        self.seat = self.seat.mean(0)
        if (
            np.max(abs(self.levels["travel"][arc.moving] - self.base[arc.moving]))
            > 5e-5
        ):
            raise ValueError("Lower row was edited by a later stage")
        mat = high.matrices(x)
        A = self.A = mat[:, :3].transpose(0, 2, 1)
        inv = np.linalg.inv(A)
        fix = Spacing(low)
        n = np.einsum("ni,nij->nj", fix.n, inv[fix.left] + inv[fix.right])
        n /= np.linalg.norm(n, axis=1)[:, None]
        lower = self.levels["coupled"][arc.moving]
        gap = []
        for i, k, u in zip(fix.left, fix.right, n, strict=True):
            left = low.slots[i]
            right = low.slots[k]
            gap.append(
                (lower[low.owners == right] @ u).min()
                - (lower[low.owners == left] @ u).max()
            )
        if np.max(abs(fix.gap - gap)) > 1.0e-5:
            raise ValueError("Check transferred support")
        self.support = dict(prior=fix.gap.tolist(), coupled=[float(g) for g in gap])


def run(tag):
    root = OUT / valid(tag)
    root.mkdir()
    t = monotonic()
    tx = Transfer()
    _, parts = arches(root)
    piece = parts["Teeth"]
    tri = piece["q"][piece["low"][piece["q"][:, 0]]]
    slot = order(piece["p"], tri)[0]
    if any(not np.array_equal(tri[slot == i], tx.ts[i]) for i in IDS):
        raise ValueError("Check crown identity and winding")
    items = {
        "Generated prior": piece["p"],
        "Before transfer": tx.original,
        "Direct transform": tx.levels["direct"],
        "Separated": tx.levels["coupled"],
        "Seated": tx.levels["settled"],
        "Installed proposal": tx.base,
    }
    rows = {}
    for key, u in items.items():
        rows[key] = probe(u, tx.ts)
        print(
            key,
            [
                (round(q["z"], 3), round(q["bins"][0], 3)) if q["separable"] else None
                for q in rows[key].values()
            ],
            flush=True,
        )
    cards(root, tx.ts, items, rows)
    secs = round(monotonic() - t, 2)
    write(
        root / "origin.json",
        dict(source=tx.seal, records=rows, support=tx.support, seconds=secs),
    )
    print(tag, secs)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    run(**vars(cli.parse_args()))
