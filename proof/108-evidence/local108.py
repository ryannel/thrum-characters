"""An oral geometry surrogate whose predictions can be compared to reopened files."""

from dataclasses import dataclass
import argparse
from time import monotonic
import numpy as np
from scipy import sparse
from data107 import Frame, OUT as ARCH
from screens108 import OUT, valid, write, digest, load, grids
from bind107 import Stage
from lip_rings import BOOTH
from conform import islands
from inspection.projection import Screen
from mouth import label_mesh, GROUPS
from depth_inputs import draw
from harness.silhouette_motion import studio_edge, contour
from inspection.visibility import dice
from inspection.oral_checks import challenge
from inspection.paired_evidence import source_alerts
from inspection.contacts import Contacts
from trace107 import masks, forbidden

STEP = 0.16
C7 = "cam_inspect1c7"


def chart(s):
    raw = sparse.load_npz(ARCH / s.tag / "operator.npz")
    q, _, group = islands()
    if raw.shape[1] != q.max() + 1 or raw.shape[0] != len(s.m["skin"]):
        raise ValueError("Check skin material map")
    val = np.zeros((raw.shape[1], 2))
    val[:, 0] = 12.0
    val[np.unique(q[group == 1]), 0] = -1.0
    for patch in BOOTH:
        val[patch, 0] = np.arange(len(patch))[:, None]
        val[patch, 1] = np.arange(patch.shape[1]) - 12.0
    u = np.zeros((len(s.m["rest"]), 2))
    u[s.m["skin"]] = raw @ val
    return u


def block(z):
    cue = challenge(z["rgb"], STEP, z["opening_possible"], z["enamel_likely"])
    names = ["enamel", "opening", "whole"]
    hierarchy = source_alerts(
        cue.evidence,
        cue.missed,
        cue.status,
        {k: (z[k + "_likely"], z[k + "_possible"]) for k in names},
        STEP,
    )
    return {k for k in hierarchy if hierarchy[k]["blocked"]}


@dataclass
class View:
    name: str
    z: dict
    frame: Frame
    sign: int
    exclude: set
    edge: np.ndarray | None
    shell: dict | None = None

    @classmethod
    def build(cls, k, z, lens):
        h, w = z["rgb"].shape[:2]
        frame = Frame(lens, z["affine"], (w, h))
        sign = {"left": -1, "right": 1}.get(k, 0)
        ref = None
        if sign:
            ref = studio_edge(z["rgb"][:, ::sign].copy(), (0, 0, w, h))
            ref[(ref > w - 31) | (ref < 1)] = np.nan
        return cls(k, z, frame, sign, block(z), ref)

    @property
    def clip(self):
        # The same studio-plane anchor as cast101.sources for both profiles.
        y = (
            np.arange(self.frame.shape[1]) - 0.5 * (self.frame.shape[1] - 1)
        ) * STEP + 7.5
        return (y >= -13.0) & (y < 32.0)

    def context(self, mask):
        x = contour(mask[:, :: self.sign].astype("f") - 0.5)
        use = self.clip & np.isfinite(x) & np.isfinite(self.edge)
        if use.sum() < self.clip.sum() * 0.98:
            raise ValueError("Missing silhouette rows")
        return use, x

    def trace(self, mask):
        use, x = self.context(mask)
        return (x[use] - self.edge[use]) * STEP


class Model:
    def __init__(
        self,
        src="shade1",
        travel="travel8",
        photo="other1",
        lens=C7,
        observations=None,
        back="auto",
    ):
        self.s = Stage(src, travel)
        self.m = self.s.m
        self.chart = chart(self.s)
        self.t = self.m["tri"]
        self.part = masks(self.m)
        self.op = self.s.op
        self.tree = Contacts(self.m["rest"], self.t)
        f, db = grids(photo) if observations is None else observations
        self.f = f
        self.views = {
            a: {k: View.build(k, z, f.lenses[lens][k]) for k, z in v.items()}
            for a, v in db.items()
        }
        self.lens = lens
        self.seal = dict(
            geometry=digest(ARCH / src / "bind.json"),
            motion=digest(ARCH / travel / "travel.json"),
            lens=lens,
            photo=digest(ARCH / photo / "other.json"),
        )

        if back:
            from outside108 import outside

            tag = ("back" + str(self.s.level)) if back == "auto" else back
            cache = outside(tag, self.seal)
            self.seal["shell"] = digest(OUT / tag / "outside.json")
            for a, b in self.views.items():
                for k, v in b.items():
                    v.shell = cache[a + "_" + k]

    def close(self):
        self.tree.close()

    def hits(self, p):
        return forbidden(self.tree.pairs(p), self.part)

    def geometry(self, action):
        i = self.s.names.index("rest" if action == "rest" else "target/" + action)
        return self.s.position(i), self.m["rest"] + self.m["d"][i]

    def project(self, v, p):
        c = v.frame
        h, b, d = draw(p, self.t, c.lens, c.affine, c.shape)
        parts = np.where(h >= 0, self.m["part"][h], 0)
        s = Screen(h, b, d, None, parts)
        lab = label_mesh(s, self.t, self.chart)
        if v.shell is not None:
            e = v.shell
            use = (e["part"] > 0) & ((h < 0) | (e["depth"] > d))
            lab[use] = e["labels"][use]
            s.part[use] = e["part"][use]
            s.depth[use] = e["depth"][use]
            s.hit[use] = -1
        return s, lab

    def score(self, a, p, k):
        v = self.views[a][k]
        s, lab = self.project(v, p)
        results = {
            q: dice(np.isin(lab, codes), v.z[q + "_likely"])
            for q, codes in GROUPS.items()
        }
        if v.sign:
            err = v.trace(s.part > 0)
            results.update(
                rms=float(np.mean(err**2) ** 0.5),
                bias=float(err.mean()),
                peak=float(abs(err).max()),
            )
        return results


def profile(s, v):
    use, x = v.context(s.part > 0)
    err = (x[use] - v.edge[use]) * STEP
    rows = np.flatnonzero(use)
    ix = np.floor(x[use]).astype(int)
    material = s.part[:, :: v.sign][rows, ix]
    trace = []
    for part in np.unique(material):
        e = err[material == part]
        trace.append(
            dict(
                code=int(part),
                rows=len(e),
                rms=float(np.mean(e**2) ** 0.5),
                avg=float(e.mean()),
                mse=float(np.sum(e**2) / len(err)),
            )
        )
    return dict(
        rms=float(np.mean(err**2) ** 0.5), peak=float(np.max(abs(err))), parts=trace
    )


def run(
    tag,
    source="pixels1",
    src="press2",
    master="occlude4",
    travel="travel8",
    partial=False,
):
    tick = monotonic()
    out = OUT / valid(tag)
    out.mkdir()
    d, f, db, views = load(source)
    model = Model(
        src, travel, d["photo"], d["lens"], (f, db), back=None if partial else "auto"
    )
    results = {}
    try:
        if model.s.level != d["level"]:
            raise ValueError("Compare at one level")
        for a, b in model.views.items():
            trial, prev = model.geometry(a)
            for k, v in b.items():
                key = a + "_" + k
                rec = {}
                results[key] = rec
                for role, p, actual in [
                    ("prior", prev, "corneas2"),
                    ("after", trial, master),
                ]:
                    s, lab = model.project(v, p)
                    truth = views[actual][a, k]
                    r = {
                        name: dice(np.isin(lab, codes), np.isin(truth["labels"], codes))
                        for name, codes in GROUPS.items()
                    }
                    if v.sign:
                        e = v.trace(s.part > 0) - v.trace(truth["part"] > 0)
                        r.update(
                            delta_rms=float(np.mean(e**2) ** 0.5),
                            delta_peak=float(abs(e).max()),
                            profile=profile(s, v),
                        )
                    rec[role] = r
                if v.sign:
                    # Causal swap only. No intersections are cleared here.
                    for what in ["skin", "teeth", "tongue"]:
                        x = prev.copy()
                        ix = model.m[what]
                        x[ix] = trial[ix]
                        s, _ = model.project(v, x)
                        rec[what] = dict(profile=profile(s, v), hits=len(model.hits(x)))
                    print(
                        key,
                        [round(rec[m]["profile"]["rms"], 2) for m in rec],
                        flush=True,
                    )
    finally:
        model.close()
    write(
        out / "local.json",
        dict(
            source=source,
            receipt=digest(OUT / source / "screens.json"),
            inputs=model.seal,
            src=src,
            master=master,
            results=results,
            seconds=round(monotonic() - tick, 2),
        ),
    )
    print(tag, round(monotonic() - tick, 2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("--source", default="pixels1")
    cli.add_argument("--src", default="press2")
    cli.add_argument("--master", default="occlude4")
    cli.add_argument("--travel", default="travel8")
    cli.add_argument("--partial", action="store_true")
    run(**vars(cli.parse_args()))
