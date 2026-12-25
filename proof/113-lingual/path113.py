"""Install an editable tongue target and test its in-betweens before writing a master."""

import argparse
from time import monotonic
import numpy as np
from trace113 import Source, OUT, valid, write, read, digest, volume, card
from fit113 import Search, evaluate, ARCH
from harness.proximal_shape import qualities, safe
from bind107 import Stage
from trace107 import tally, masks, forbidden
from inspection.contacts import Contacts


def pose_modes(x, basis, v):
    s = x.s
    names = s.doc["report"]["channels"]
    full = names.index(["Detail Aa"])
    path = names.index(["Detail Aa", "Detail Aa"])
    mid = s.names.index("pose/aa/0.5")
    if s.F[mid, path] != 1.0 or s.F[mid, full] != 0.5:
        raise ValueError("Check pose calibration")
    w = s.F[:, full]
    if not np.allclose(s.F[:, path], 4 * w * (1 - w), atol=1.0e-8, rtol=0.0):
        raise ValueError("Check driven motion")
    half = s.position(mid)[x.z] - x.o
    delta = v - x.v
    between = basis.between(half, delta)
    change = np.zeros_like(s.model["shape"])
    change[full, x.j] = delta
    change[path, x.j] = between
    return change, [full, path]


class Travel:
    def __init__(self, x, channels, level):
        stage = Stage(x.ref.base, level)
        if not np.array_equal(stage.F, x.s.F):
            raise ValueError("Incompatible motion")
        self.z = stage.m["tongue"]
        self.j = x.j
        if not np.array_equal(stage.op[self.z].toarray(), x.frame):
            raise ValueError("Incompatible tongue binding")
        tags = masks(stage.m)
        tri = stage.m["tri"]
        self.faces = tri[tags == 7] - self.z[0]
        self.parts = tags
        self.labels = stage.names
        use = np.flatnonzero((stage.F[:, channels] != 0).any(1))
        self.poses = {i: stage.position(i) for i in use}
        self.F = stage.F
        self.volume = volume(
            stage.position(stage.names.index("rest"))[self.z], self.faces
        )
        self.tree = Contacts(stage.m["rest"], tri)

    def evaluate(self, change):
        shifts = (self.F @ change[:, self.j].reshape(len(change), -1)).reshape(
            -1, len(self.j), 3
        )
        idx = set(np.flatnonzero(np.any(shifts, axis=(1, 2))))
        if idx != set(self.poses):
            raise ValueError("Unexpected active channels")
        errors = {}
        volume_errors = []
        angles = []
        hits = {}
        for i, p in self.poses.items():
            current = p.copy()
            current[self.z] += shifts[i]
            name = self.labels[i]
            q = qualities(p[self.z], current[self.z], self.faces)
            before, after = (
                volume(a[self.z], self.faces) / self.volume - 1.0 for a in (p, current)
            )
            volume_errors.append([before, after])
            angles.append([q["cosine"], q["area_min"], q["area_max"]])
            bad = forbidden(self.tree.pairs(current), self.parts)
            if len(bad):
                hits[name] = tally(bad, self.parts)
            if not safe(q):
                errors[name] = q
        r = np.abs(volume_errors)
        return dict(
            samples=len(self.poses),
            hits=hits,
            strain=errors,
            volume_max=r.max(0).tolist(),
            volume_mean=r.mean(0).tolist(),
            cosine=float(np.min(angles, 0)[0]),
            min_area=float(np.min(angles, 0)[1]),
            max_area=float(np.max(angles, 0)[2]),
            states={
                self.labels[i]: v
                for i, v in zip(self.poses, volume_errors, strict=True)
            },
        )

    def close(self):
        self.tree.close()


def run(tag, fit, limit=8):
    tick = monotonic()
    out = OUT / valid(tag)
    out.mkdir()
    folder = OUT / valid(fit)
    doc = read(folder / "candidates.json")
    idx = read(folder / "result.json")
    if (
        idx["pool"] != digest(folder / "candidates.json")
        or doc["omitted"]
        or not doc["guard"]
    ):
        raise ValueError("Invalid source or missing guard")
    x = Source()
    travel = {}
    try:
        search = Search(x)
        if doc["parent"] != x.seal or doc["source"] != search.source:
            raise ValueError("Changed inputs")
        checked = []
        for i, row in enumerate(
            doc["pool"][idx["index"] : idx["index"] + limit], idx["index"]
        ):
            trial, v = evaluate(x, search, row)
            q = trial["inspection"]
            checked.append(dict(idx=i, metrics=trial))
            if q["desk"] or q["deny"] or q["contact"]:
                continue
            if any(z["growth"] for z in [a.evaluate(v) for a in search.guard.values()]):
                raise ValueError("Unexpected exposure")
            change, c = pose_modes(x, search.basis, v)
            checks = checked[-1]["layers"] = {}
            for level in ("travel6", "travel7", "travel8"):
                if level not in travel:
                    travel[level] = Travel(x, c, level)
                report = checks[level] = travel[level].evaluate(change)
                print(
                    i,
                    level,
                    report["samples"],
                    len(report["hits"]),
                    len(report["strain"]),
                    report["volume_max"],
                    round(monotonic() - tick, 2),
                    flush=True,
                )
                if (
                    report["hits"]
                    or report["strain"]
                    or report["volume_max"][1] > report["volume_max"][0]
                ):
                    break
            else:
                record = dict(
                    parent=x.seal,
                    input=fit,
                    weights=digest(folder / "candidates.json"),
                    channels=c,
                    index=i,
                    checked=checked,
                    seconds=round(monotonic() - tick, 2),
                )
                write(out / "result.json", record)
                card(
                    out / "selection.jpg",
                    x,
                    {"Reference": None, "Earlier": x.v, "Selected": v},
                    {"Earlier": x.inspect(x.v), "Selected": trial["observed"]},
                )
                dst = ARCH / valid(tag)
                dst.mkdir()
                file = dst / "bind.npz"
                np.savez_compressed(
                    file, **dict(x.s.model, shape=x.s.model["shape"] + change)
                )
                write(
                    dst / "bind.json",
                    dict(
                        x.s.doc,
                        parent=x.ref.base,
                        parent_sha=x.m.seal["geometry"],
                        file=digest(file),
                        lingual=dict(
                            study=tag,
                            index=i,
                            fit=fit,
                            receipt=digest(out / "result.json"),
                        ),
                    ),
                )
                print(tag, round(monotonic() - tick, 2), flush=True)
                return
        write(out / "refused.json", dict(parent=x.seal, checked=checked))
        raise SystemExit("No safe path")
    finally:
        for t in travel.values():
            t.close()
        x.close()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("fit")
    cli.add_argument("--limit", type=int, default=8)
    run(**vars(cli.parse_args()))
