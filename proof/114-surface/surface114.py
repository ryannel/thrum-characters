"""Preserve a registered first-hit outline while refining an editable moving surface."""

import argparse
from time import monotonic
from copy import copy
import numpy as np
from PIL import Image, ImageDraw
from scipy.stats import qmc
from cache100 import ROOT, valid, write, read, digest
from trace113 import Source, volume, KEYS
from fit113 import Camera
from target import HOME, SUBJECT
from inspect_master import open_file, bpy
from inspection.contacts import Contacts
from inspection.lingual_profile import edge
from inspection.paired_evidence import refusal
from inspection.visibility import dice
from harness.limit_fit import Limit
from harness.lingual_volume import closed
from base import ramp
from select108 import measure
from proof109 import picture
from plates import label, INK, BG, MUTED

OUT = ROOT / ".cache/review114"


class Surface:
    def __init__(self, x, master="phoneme1", level=2, steps=4):
        folder = HOME / valid(master)
        doc = read(folder / "master.json")
        if (
            digest(folder / SUBJECT.blend) != doc["sha256"]
            or doc["paired_arch"]["study"] != x.ref.base
        ):
            raise ValueError("Check rig")
        open_file(folder)
        obj = bpy.data.objects["Tongue"]
        q = np.array([list(f.vertices) for f in obj.data.polygons])
        self.L = Limit(len(x.z), q, level)
        self.x = x
        self.rest = x.s.position(x.s.names.index("rest"))[x.z] - x.o
        self.before = volume(self.rest, x.tr)
        self.steps = steps
        self.cams = {k: Camera(x, k) for k in x.views}
        for c in self.cams.values():
            c.tr = self.L.tri
        self.cases = {}
        for name, p in dict(rest=self.rest, aa=x.v).items():
            self.cases[name] = p, self.L.fitted(p, steps) - p
        # The control surface is in material coordinates. Positive longitudinal
        # distance is posterior. Every action receives the same weights.
        t = (x.r[:, 2].max() - x.r[:, 2]) / np.ptp(x.r[:, 2])
        up = x.r[:, 1]
        l, r = np.percentile(up[t < 0.5], [10, 90])
        m = ramp(0.72, 0.36, t)
        apex = ramp(0.31, 0.01, t)
        dorsal = ramp(l, r, up)
        center = np.exp(
            -np.square((x.r[:, 0] - np.median(x.r[:, 0])) / (0.15 * np.ptp(x.r[:, 0])))
        )
        self.functions = np.c_[np.ones(len(t)), m, apex, dorsal * m, center * m]
        self.seal = dict(ancestor=x.seal, file=doc["sha256"], level=level, steps=steps)

    def geometry(self, w, key):
        p, d = self.cases[key]
        return self.L.surface @ (p + w[:, None] * d)

    def render(self, v, tri=None, action="aa"):
        # Build a projection and contact proxy only. The cage motion bank
        # does not have addresses for the new vertices.
        x = self.x
        m = copy(x.m)
        body = x.ref.positions[action]
        if tri is None:
            tri = self.L.tri
        free = x.m.part != 7
        m.t = np.vstack([m.t[free], tri + len(body)])
        m.m = dict(part=np.r_[m.m["part"][free], np.full(len(tri), 7, np.uint8)])
        m.part = np.r_[x.m.part[free], np.full(len(tri), 7, np.uint8)]
        m.m["tri"] = m.t
        m.chart = np.vstack([m.chart, np.zeros((len(v), m.chart.shape[1]))])
        p = np.vstack([body, v + x.o])
        slot = np.r_[x.ref.slot[free], np.zeros(len(tri), int)]
        return m, p, slot

    def inspect(self, v, tri=None, action="aa"):
        x = self.x
        m, p, slot = self.render(v, tri, action)
        desk = copy(x.ref.inspector)
        desk.m = m
        desk.a = action
        with Contacts(p, m.t) as tree:
            m.tree = tree
            hits = len(m.hits(p))
        report, merit = measure(m, action, p, x.ref.baseline[action], slot)
        desk_fail = desk.reject(p, slot)
        disagree = refusal(report, tolerance=0.008, identity=0.008)
        return dict(
            contact=hits, desk=desk_fail, deny=disagree, measures=report, merit=merit
        )

    def fast(self, v):
        rows = {k: c.evaluate(v) for k, c in self.cams.items()}
        return rows

    def assess(self, w):
        v = self.geometry(w, "aa")
        neutral = self.geometry(w, "rest")
        V = volume(neutral, self.L.tri)
        opening = volume(v, self.L.tri) / V - 1.0
        rest = V / self.before - 1.0
        rows = self.fast(v)
        r = rows["low"]
        lo, aim, hi = self.x.edge.dip()
        good = [z for z in rows.values() if "gain" in z]
        safety = all(
            z["lower"] >= -0.008
            and z["area_excess"] < 0.0001
            and z["enamel_error"] < 0.001
            and z["hidden_error"] < 0.0001
            and z["span_excess"] < 0.001
            for z in good
        )
        guard = all(z.get("growth", 0) == 0 for z in rows.values())
        safe = (
            abs(rest) <= 0.008
            and abs(opening) < 0.0035
            and safety
            and guard
            and lo < r["drop"] < hi
        )
        score = float(
            -np.mean([z["gain"] for z in good])
            + 0.0012 * abs(r["drop"] - aim)
            + 0.001 * r["abs_error"]
            + 0.002 * r["unsupported"]
            + 0.22 * abs(rest)
            + 1.2 * abs(opening)
        )
        return dict(score=score, views=rows, opening=opening, rest=rest, ok=bool(safe))

    def grid(self, n):
        # Include uniform controls and the uncompensated surface as controls.
        for u in np.linspace(0, 1, 41):
            yield np.array([u, 0.0, 0.0, 0.0, 0.0])
        code = qmc.Sobol(5, scramble=True, seed=114).random_base2(n)
        for w in code:
            yield np.array([0.56, 0.0, 0.0, 0.0, 0.0]) + (w - 0.5) * [
                0.34,
                0.5,
                0.5,
                0.55,
                0.44,
            ]


def card(folder, S, items):
    x = S.x
    w, h = 324, 216
    pad = 7
    cols = ("front", "low", "right45", "left")
    im = Image.new(
        "RGB", (len(cols) * (w + pad) + pad, (len(items) + 1) * (h + 28) + 44), BG
    )
    ink = ImageDraw.Draw(im)
    for i, k in enumerate(cols):
        left = pad + i * (w + pad)
        view = x.views[k]
        ys, xs = np.where(view.z["opening_likely"])
        cx, cy = int(np.mean([xs.min(), xs.max()])), int(np.mean([ys.min(), ys.max()]))
        X = int(max(0, min(cx - w // 2, view.z["rgb"].shape[1] - w)))
        Y = int(max(0, min(cy - h // 2, view.z["rgb"].shape[0] - h)))
        label(
            ink,
            (left, 8),
            ["Front", "Below", "Turn", "Profile"][i] + "   /   Tongue only",
            20,
            INK,
            True,
        )
        im.paste(Image.fromarray(view.z["rgb"]).crop((X, Y, X + w, Y + h)), (left, 37))
        label(ink, (left, 38 + h), "Reference", 16, MUTED)
        for j, (name, model) in enumerate(items.items()):
            m, p, _ = model
            top = 37 + (j + 1) * (h + 28)
            rgb, lab = picture(m, view, p, 51 if k == "left" else -54)
            tip = lab == 6
            im.paste(rgb.crop((X, Y, X + w, Y + h)), (left, top))
            txt = (
                name
                + "   "
                + (
                    "%.1f%%" % (100 * dice(tip, view.z["tongue_likely"]))
                    if view.z["tongue_core"].any()
                    else "unscored"
                )
            )
            if k == "low":
                txt += "   %.1f px" % x.edge.read(edge(tip))["drop"]
            label(ink, (left, top + h + 3), txt, 16, MUTED)
    im.save(folder / "compare.jpg", quality=96)


def run(tag, n=10):
    tick = monotonic()
    out = OUT / valid(tag)
    out.mkdir()
    x = Source("live6", "shift3")
    try:
        S = Surface(x)
        rows = []
        skipped = 0
        for code in S.grid(n):
            w = S.functions @ code
            if np.any((w < 0) | (w > 1)):
                skipped += 1
                continue
            r = S.assess(w)
            rows.append(dict(r, weights=code.tolist()))
        path = out / "screen.json"
        write(path, dict(seal=S.seal, n=n, skipped=skipped, rows=rows))
        print(
            "grid",
            len(rows),
            sum(int(r["ok"]) for r in rows),
            round(monotonic() - tick, 2),
            flush=True,
        )
        checks = []
        for i, row in sorted(enumerate(rows), key=lambda x: x[1]["score"]):
            if not row["ok"]:
                continue
            w = S.functions @ np.array(row["weights"])
            v = S.geometry(w, "aa")
            report = S.inspect(v)
            checks.append(dict(index=i, inspection=report))
            print(i, report["deny"], report["contact"], report["desk"], flush=True)
            if report["deny"] or report["contact"] or report["desk"]:
                if len(checks) > 20:
                    break
                continue
            card(
                out,
                S,
                {
                    "Cage": (x.m, x.p, x.ref.slot),
                    "Subdivision": S.render(S.geometry(w * 0.0, "aa")),
                    "Fitted": S.render(v),
                },
            )
            file = out / "surface.npz"
            np.savez(file, weights=w, quads=S.L.quads)
            seconds = round(monotonic() - tick, 2)
            write(
                out / "result.json",
                dict(
                    seal=S.seal,
                    file=digest(file),
                    screen=digest(path),
                    chosen=i,
                    checks=checks,
                    seconds=seconds,
                ),
            )
            print(tag, seconds, row, flush=True)
            return
        write(out / "refused.json", dict(checks=checks))
        raise SystemExit("No acceptable surface")
    finally:
        x.close()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("--n", type=int, default=10)
    run(**vars(cli.parse_args()))
