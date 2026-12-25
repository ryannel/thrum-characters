"""Trace a transverse feature to the first operation that can explain it."""

import argparse
from time import monotonic
import numpy as np
from scipy.linalg import orthogonal_procrustes
from PIL import Image, ImageDraw
from cache100 import ROOT, read, valid, digest, write
from harness.dental import blade
from harness.lingual_volume import calibrate, volume, closed
from harness.mandible import Path, follow
from harness.articulator import Blade
from inspection.lingual_profile import UpperEdge, edge, coronal
from inspection.visibility import dice
from target import HOME, SUBJECT
from forms111 import Reference
from proof109 import picture
from plates import label, INK, BG, MUTED, MINT, AMBER
from local108 import STEP

OUT = ROOT / ".cache/review113"
KEYS = ("front", "low", "right45", "left")


def register(a, b):
    S, _ = orthogonal_procrustes(a - a.mean(0), b - b.mean(0))
    if np.linalg.det(S) < 0.999999:
        raise ValueError("Check handedness")
    return S, b.mean(0) - a.mean(0) @ S


def exposure(v):
    return UpperEdge.from_masks(
        *(v.z["tongue_" + k] for k in ["core", "likely", "possible"])
    )


class Source:
    def __init__(self, src="live5", ledger="shift2"):
        ref = self.ref = Reference(src, ledger)
        self.m = m = ref.m
        self.s = s = m.s
        self.z = z = m.m["tongue"]
        self.tr = m.t[m.part == 7] - z[0]
        if not np.all(np.diff(z) == 1) or len(np.unique(self.tr)) != len(z):
            raise ValueError("Expected complete tongue")
        closed(self.tr, len(z))
        self.o = m.m["anchor"]
        self.p = ref.positions["aa"]
        self.v = self.p[z] - self.o
        self.r = m.m["rest"][z] - self.o
        self.a = s.names.index("target/aa")
        self.raw = (m.m["rest"] + m.m["d"][self.a])[z] - self.o
        self.views = m.views["aa"]
        self.edge = exposure(self.views["low"])
        frame = s.op[z].tocsr(copy=True)
        frame.sum_duplicates()
        frame.eliminate_zeros()
        if not np.all(np.diff(frame.indptr) == 1) or not np.all(frame.data == 1):
            raise ValueError("Changed attachment stencil")
        self.j = frame.indices.copy()
        if len(set(self.j)) != len(z):
            raise ValueError("Bad attachment map")
        for key in [
            "Detail Aa",
            "Detail Ee",
            "Detail Bite",
            "Detail Smile",
            "Detail Labial",
        ]:
            channel = s.doc["report"]["channels"].index([key])
            if not all(
                s.F[s.names.index("target/" + name), channel]
                == (name == key[7:].lower())
                for name in m.views
            ):
                raise ValueError("Cross-coupled target")
        self.seal = dict(geometry=m.seal, records=ref.inspector.seal, prior=ref.base)

    def geometry(self, v):
        x = self.p.copy()
        x[self.z] = v + self.o
        return x

    def inspect(self, t):
        p = self.geometry(t)
        scores = {}
        for k in KEYS:
            v = self.views[k]
            _, labels = self.m.project(v, p)
            x = labels == 6
            scores[k] = dict(
                dice=float(dice(x, v.z["tongue_likely"])),
                area=int(x.sum()),
                core=int(v.z["tongue_core"].sum()),
            )
            if k == "low":
                y = edge(x)
                try:
                    scores[k].update(self.edge.read(y))
                except ValueError:
                    scores[k]["missing"] = True
        return dict(
            volume=volume(t, self.tr),
            section=coronal(t, self.tr),
            views=scores,
            hits=len(self.m.hits(p)),
            tip=t[t[:, 2].argmax()].tolist(),
        )

    def close(self):
        self.m.close()


class Replay:
    """Hold later controls and the learned arch displacements fixed for an ablation."""

    def __init__(self, src, tag="paired2"):
        from master import AXES
        from inspect_master import open_file, bpy
        from canthus100 import shape

        self.src = src
        self.f = f = read(HOME / valid(tag) / "master.json")
        opt = read(HOME / tag / "recipes.json")["options"]
        folder = HOME / opt["src"]
        rig = HOME / read(folder / "acting.json")["src"]
        history = HOME / f["lingual"]["source"]
        files = [
            history / SUBJECT.blend,
            folder / "basis.npz",
            HOME / "lenses/controls.npz",
            rig / "oral.npz",
            HOME / tag / "master.json",
        ]
        self.seal = {str(i.relative_to(HOME)): digest(i) for i in files}
        if (
            self.seal[str(files[0].relative_to(HOME))] != f["lingual"]["parent"]
            or f["paired_arch"]["study"] != src.ref.base
        ):
            raise ValueError("Changed prior")
        self.native = np.load(files[2])["Tongue__base"]
        self.oral = dict(np.load(files[3]))
        basis = np.load(files[1])
        self.seam = basis["limit"][[474, 493]].mean(0)
        ground = float(basis["ground"])
        open_file(history)
        key = bpy.data.objects["Tongue"].data.shape_keys.key_blocks

        def coord(k):
            return shape(key[k].data) @ AXES * 1000 + [0.0, ground, 0.0]

        base = self.base = coord("Basis")
        self.goal = base + 0.68 * (coord("jawOpen") - base) + coord("tongueOut") - base
        self.stock = blade(self.native)["p"]
        d = base - self.stock @ self.oral["basis"] * self.oral["scale"] * 1000
        if np.max(abs(d - d.mean(0))) > 0.0002:
            raise ValueError("Check procedural tongue")
        e = self.prepare(base)
        self.S, self.b = register(e["Basis"], src.r)
        new = self.new = f["mandible"]
        self.swing = Path(
            np.array(new["pivot"]) + [0.0, ground, 0.0],
            self.oral["basis"][0],
            np.deg2rad(new["angle_deg"]),
            np.array(new["travel"]),
        )
        t = src.s.rec["states"]["target/aa"]["controls"]
        if (
            t.get("Detail Aa") != 1.0
            or t.get("tongueOut", 0.0)
            or t.get("jawForward", 0.0)
        ):
            raise ValueError("Unexpected action")
        self.w = t["jawOpen"]
        current = self.stages()
        self.errors = {
            k: float(np.linalg.norm(current[k] - a, axis=1).max())
            for k, a in [("rest", src.r), ("vocal", src.raw)]
        }
        if self.errors["rest"] > 0.0003 or self.errors["vocal"] > 0.06:
            raise ValueError(("Replay drift", self.errors))
        self.live = src.v - current["vocal"]

    def prepare(self, p):
        return calibrate(
            p,
            self.src.tr,
            self.seam,
            self.oral,
            self.goal,
            **self.f["lingual"]["settings"]
        )

    def stages(self, sides=1.0, midline=1.0):
        relief = blade(self.native, sides=sides, midline=midline)["p"] - self.stock
        first = self.base + relief @ self.oral["basis"] * self.oral["scale"] * 1000
        B = self.prepare(first)["Basis"]
        o = self.seam
        new = self.new
        F, M = follow(
            B, self.src.tr, o, self.swing, new["lift"], new["reach"], new["vertical"]
        )
        t = self.w
        P = B + t * F + 4 * t * (1 - t) * M
        V = (
            Blade(B - o, P - o, self.src.tr).shape(
                np.asarray(self.f["vowel"]["controls"])
            )
            + o
        )
        return {
            k: x @ self.S + self.b
            for k, x in dict(seated=first, rest=B, hinged=P, vocal=V).items()
        }


def card(out, src, options, rows):
    W, H = 331, 208
    im = Image.new("RGB", (3 * W + 28, len(options) * (H + 37) + 50), BG)
    ink = ImageDraw.Draw(im)
    for i, k in enumerate(("front", "low", "right45")):
        v = src.views[k]
        ys, xs = np.where(v.z["opening_likely"])
        cx, cy = int(np.mean([xs.min(), xs.max()])), int(np.mean([ys.min(), ys.max()]))
        x = int(max(0, min(cx - W // 2, v.z["rgb"].shape[1] - W)))
        y = int(max(0, min(cy - H // 2, v.z["rgb"].shape[0] - H)))
        label(ink, (7 + i * (W + 7), 9), ["Front", "Below", "Turn"][i], 21, INK, True)
        for j, (key, q) in enumerate(options.items()):
            left = 7 + i * (W + 7)
            top = 43 + j * (H + 37)
            if q is None:
                rgb = Image.fromarray(v.z["rgb"])
                txt = "Reference"
            else:
                rgb, mask = picture(src.m, v, src.geometry(q), -54)
                row = rows[key]["views"][k]
                txt = key + "   %.1f%%" % (row["dice"] * 100)
                if k == "low" and "drop" in row:
                    txt += "    %.1f px" % row["drop"]
            im.paste(rgb.crop((x, y, x + W, y + H)), (left, top))
            label(
                ink, (left + 1, top + H + 6), txt, 16, MUTED if q is not None else INK
            )
    im.save(out, quality=95)


def run(tag):
    tick = monotonic()
    out = OUT / valid(tag)
    out.mkdir()
    x = Source()
    try:
        prior = Replay(x)
        rows = {}
        photos = {"Reference": None, "Installed": x.v}
        for name, a, b in [
            ("both", 1.0, 1.0),
            ("Remove groove", 1.0, 0.0),
            ("Remove ridges", 0.0, 1.0),
            ("Remove both", 0.0, 0.0),
        ]:
            data = prior.stages(a, b)
            final = data["vocal"] + prior.live
            if name != "both":
                photos[name] = final
            rows[name] = dict(
                stages={k: coronal(v, x.tr) for k, v in data.items()},
                final=x.inspect(final),
            )
            q = rows[name]["final"]
            print(
                name,
                np.round(
                    [
                        np.mean([z["drop"] for z in sec[:3]])
                        for sec in list(rows[name]["stages"].values()) + [q["section"]]
                    ],
                    3,
                ),
                q["hits"],
                q["views"]["low"],
                flush=True,
            )
        keep = {k: v["final"] for k, v in rows.items()}
        keep["Installed"] = keep.pop("both")
        card(out / "ablation.jpg", x, photos, keep)
        seconds = round(monotonic() - tick, 2)
        write(
            out / "origin.json",
            dict(
                parent=x.seal,
                source=prior.seal,
                drift=prior.errors,
                reference=x.edge.dip(),
                cases=rows,
                seconds=seconds,
                step=STEP,
            ),
        )
        print(tag, x.edge.dip(), seconds)
    finally:
        x.close()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    run(**vars(cli.parse_args()))
