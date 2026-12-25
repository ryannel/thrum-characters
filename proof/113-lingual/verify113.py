"""Reproject the saved target, check jaw/lip isolation and measure both imports."""

import argparse
from time import monotonic
import numpy as np
from trace113 import Source, OUT, KEYS, valid, write, read, digest, volume, card
from check106 import load as decoded, OUT as CLIPS
from inspection.take_difference import matching
from harness.lingual_volume import closed


def peak(d):
    return float(np.linalg.norm(d, axis=-1).max())


def reopen(tag, before="live5", after="live6", ledger="shift2", next_ledger="shift3"):
    folder = OUT / valid(tag)
    folder.mkdir()
    tick = monotonic()
    x = Source(before, ledger)
    y = Source(after, next_ledger)
    try:
        if (
            not np.array_equal(x.tr, y.tr)
            or not np.array_equal(x.m.t, y.m.t)
            or not np.array_equal(x.m.m["ix"], y.m.m["ix"])
            or x.m.seal["motion"] != y.m.seal["motion"]
        ):
            raise ValueError("Check pose correspondence")
        pd = y.s.model["shape"] - x.s.model["shape"]
        full, mid = (
            y.s.doc["report"]["channels"].index(["Detail Aa"] * i) for i in [1, 2]
        )
        allowed = np.zeros(pd.shape[:2], bool)
        allowed[np.ix_([full, mid], x.j)] = True
        if (
            not np.any(pd)
            or np.any(pd[~allowed])
            or not np.array_equal(x.s.model["dental"], y.s.model["dental"])
        ):
            raise ValueError("Unexpected change")
        residual = {}
        for name, position in x.ref.positions.items():
            d = y.ref.positions[name] - position
            if name == "aa":
                d[x.z] -= pd[full, x.j]
            residual[name] = peak(d)
        delta = np.zeros_like(x.p)
        delta[x.z] = y.v - x.v
        report = x.ref.inspect(delta, ["aa"])["aa"]
        old, new = x.inspect(x.v), y.inspect(y.v)
        ok = max(residual.values()) <= 0.0005 and not (
            report["deny"] or report["contact"] or report["desk"]
        )
        card(
            folder / "confirmed.jpg",
            x,
            {"Reference": None, "Earlier": x.v, "Reopened": y.v},
            {"Earlier": old, "Reopened": new},
        )
        seconds = round(monotonic() - tick, 2)
        write(
            folder / "confirmed.json",
            dict(
                files=[x.seal, y.seal],
                residual=residual,
                metrics=report,
                previous=old,
                measured=new,
                seconds=seconds,
                ok=ok,
            ),
        )
        print(tag, residual, new["views"], ok, seconds)
        if not ok:
            raise SystemExit("Failed pose replay")
    finally:
        x.close()
        y.close()


def audit(a, b):
    matching(a[1:3], b[1:3])
    r = b[2]
    tri = r["tri"][r["part"] == 5]
    z = np.unique(tri)
    if not np.array_equal(tri, a[2]["tri"][a[2]["part"] == 5]) or not np.all(
        np.diff(z) == 1
    ):
        raise ValueError("Changed tongue triangles")
    t = tri - z[0]
    closed(t, len(z))
    on = np.array([h["controls"].get("Detail Aa", 0.0) for h in b[1]["frames"]]) > 0.0
    outside = np.ones(len(r["neutral"]), bool)
    outside[z] = False
    if not on.any() or on.all():
        raise ValueError("Check mixed schedule")
    stats = {}
    for i, k in ((3, "live"), (4, "decoded")):
        x, y = a[i], b[i]
        drift = 0.0
        for j in range(0, len(y), 12):
            sl = slice(j, j + 12)
            drift = max(
                drift, peak(x[sl][:, outside].astype(float) - y[sl][:, outside])
            )
        inner, outer = x[:, z].astype(float), y[:, z].astype(float)
        curves = []
        for p in (inner, outer):
            q = np.array([volume(u, t) for u in p])
            if not np.all(q > 0):
                raise ValueError("Bad volume")
            curves.append(q / q[0] - 1.0)
        err = np.abs(curves)[:, on]
        stats[k] = dict(
            frames=len(x),
            active=int(on.sum()),
            peak=peak(inner - outer),
            other=drift,
            quiet=peak((inner - outer)[~on]),
            mean=err.mean(1).tolist(),
            worst=err.max(1).tolist(),
            time=int(np.where(on)[0][err[1].argmax()]),
            curves=np.array(curves).tolist(),
        )
    return stats


def motion(tag, before, after):
    folder = OUT / valid(tag)
    folder.mkdir()
    tick = monotonic()
    r = {}
    for k in ("blender", "three"):
        r[k] = audit(decoded(before, k), decoded(after, k))
        print(k, {j: q for j, q in r[k]["decoded"].items() if j != "curves"})
    seconds = round(monotonic() - tick, 2)
    ok = all(
        row["peak"] > 0.001
        and max(row["other"], row["quiet"]) < 0.0005
        and row["worst"][1] < row["worst"][0]
        for values in r.values()
        for row in values.values()
    )
    write(
        folder / "volume.json",
        dict(
            inputs={
                s: digest(CLIPS / valid(s) / "portrait.glb") for s in (before, after)
            },
            results=r,
            seconds=seconds,
            ok=ok,
        ),
    )
    print(tag, seconds, ok)
    if not ok:
        raise SystemExit("Inspect movement")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    task = cli.add_subparsers(dest="action", required=True)
    file = task.add_parser("reopen")
    file.add_argument("tag")
    for k, name in zip(
        ("before", "after", "ledger", "next-ledger"),
        ("live5", "live6", "shift2", "shift3"),
        strict=True,
    ):
        file.add_argument("--" + k, default=name)
    clip = task.add_parser("motion")
    for k in ("tag", "before", "after"):
        clip.add_argument(k)
    a = vars(cli.parse_args())
    {"motion": motion, "reopen": reopen}[a.pop("action")](**a)
