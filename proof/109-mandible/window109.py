"""What can be seen with the rigid upper arch and the photographed lip opening?"""

from time import monotonic
import argparse
import numpy as np
from poses109 import OUT, valid, digest, write, load
from local108 import Model, STEP
from separate109 import pose, material
from proof109 import edges
from inspection.arch_window import window
from trace107 import tally


def extract(v):
    z = v.z

    def support(label):
        return z[label + "_core"], z[label + "_possible"]

    upper = support("upper_teeth")
    lower = support("lower_teeth")
    span = np.flatnonzero(z["upper_teeth_likely"].any(0))
    if len(span) < 2 or v.exclude.intersection(["enamel", "opening"]):
        return None
    return window(upper, lower, z["opening_possible"], np.median(span), STEP)


def control(v, labels, millimetres):
    top = labels == 7
    low = labels == 3
    inside = labels >= 3
    ref = v.z["upper_teeth_likely"]
    if not ref.any():
        return None
    test = window(
        (top, top), (low, low), inside, np.median(np.flatnonzero(ref.any(0))), STEP
    )
    j = round(millimetres / STEP)
    # Exact self comparison, followed by newly extending the top into
    # the gap and occluding whatever lies underneath it.
    extend = top.copy()
    if j > 0:
        for i in range(1, j + 1):
            extend[i:] |= top[:-i]
    e = test.check(extend, low & ~extend, inside | extend)
    return e


def run(tag, cache, actions=("aa", "ee", "smile"), modes=("inside", "live", "rigid")):
    tick = monotonic()
    out = OUT / valid(tag)
    out.mkdir()
    d, db = load(cache)
    m = Model(d["src"], d["travel"])
    if m.seal["geometry"] != d["shape"] or m.seal["motion"] != d["motion"]:
        raise ValueError("Check rig receipts")
    res = {}
    try:
        for a in actions:
            z = db[a]
            tests = {k: extract(v) for k, v in m.views[a].items()}
            lev = {}
            for k, ref in tests.items():
                if ref is None or ref.width < 2.0:
                    continue
                v = m.views[a][k]
                row = dict(
                    width=ref.width,
                    median_gap=np.median(ref.gaps, axis=1).tolist(),
                    median_height=np.median(ref.exposure, axis=1).tolist(),
                    chords=edges(v, None),
                    series={},
                )
                lev[k] = row
                for mode in modes:
                    row["series"][mode] = []
            report = []
            for mode in modes:
                for i, u in enumerate(z["t"]):
                    p = pose(m, z, i, mode)
                    pairs = m.hits(p)
                    contact = tally(pairs, m.part) if len(pairs) else {}
                    report.append(dict(u=float(u), mode=mode, index=i, hits=contact))
                    for k, row in lev.items():
                        v = m.views[a][k]
                        ref = tests[k]
                        s, b = m.project(v, p)
                        args = b == 7, b == 3, b >= 3
                        item = ref.check(*args)
                        if i == 0 and mode == modes[0]:
                            row["clearance"] = {
                                str(j): ref.check(*args, allowance=j)
                                for j in (0.32, 0.64, 1.0)
                            }
                            row["controls"] = {
                                str(j): control(v, b, j) for j in (0.0, 2.56, 4.0)
                            }
                            check = row["controls"]["0.0"]
                            if check is not None and (
                                check["possible"]["rejected_mm"]
                                or check["actual"]["rejected_mm"]
                            ):
                                raise ValueError("Self comparison failed")
                            print(
                                a,
                                k,
                                "source / both seen / upper fixed / generous / generous plus .64",
                                [
                                    round(j, 2)
                                    for j in [
                                        ref.width,
                                        item["both_mm"],
                                        item["actual"]["rejected_mm"],
                                        item["possible"]["rejected_mm"],
                                        row["clearance"]["0.64"]["possible"][
                                            "rejected_mm"
                                        ],
                                    ]
                                ],
                                flush=True,
                            )
                        r = material(v, s, b)["fields"]
                        item.update(
                            u=float(u),
                            index=i,
                            hits=contact,
                            chords=edges(v, b),
                            dice={q: w["dice"] for q, w in r.items()},
                        )
                        row["series"][mode].append(item)
            res[a] = dict(views=lev, contacts=report)
            print(a, round(monotonic() - tick, 2), flush=True)
    finally:
        m.close()
    write(
        out / "window.json",
        dict(
            cache=cache,
            sha=digest(OUT / cache / "study.json"),
            targets=m.seal,
            results=res,
            seconds=round(monotonic() - tick, 2),
        ),
    )
    print(tag, round(monotonic() - tick, 2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("cache")
    cli.add_argument("--actions", nargs="+", default=["aa", "ee", "smile"])
    cli.add_argument("--modes", nargs="+", default=["inside", "live", "rigid"])
    run(**vars(cli.parse_args()))
