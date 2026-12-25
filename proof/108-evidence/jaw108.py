"""What jaw controls could have put lower enamel on these image rays?"""

from time import monotonic
import argparse
import numpy as np
from screens108 import OUT, valid, write, digest, ARCH, grids
from local108 import C7, View, STEP
from inspection.tooth_depth import order
from depth_inputs import draw
from bind107 import Stage
from raster import raster


def samples(s):
    out = []
    for j in range(41):
        name = (
            "rest"
            if not j
            else "control/jawOpen" if j == 40 else f"path/jawOpen/{j}_40"
        )
        i = s.names.index(name)
        state = s.rec["states"][name]["controls"]
        if abs(state.get("jawOpen", 0) - j / 40) > 1.0e-6 or any(
            v and k != "jawOpen" for k, v in state.items()
        ):
            raise ValueError("Check isolated jaw opening")
        out.append((j / 40, i))
    return out


def describe(s):
    m = s.m
    row = m["tri"][m["part"] == 6]
    labels, _ = order(m["rest"], row)
    pts, t = np.unique(row, return_inverse=True)
    t = t.reshape(-1, 3)
    if not np.all(np.isin(pts, m["teeth"][m["moving"]])):
        raise ValueError("Mixed arches")
    return pts, t, labels


def board(v, p, t, labels):
    h = raster(v.frame.project(p), t, *v.frame.shape)[0]
    return np.where(h >= 0, labels[h], 0)


def coverage(hit, mask):
    q = np.abs(hit[mask])
    n = len(q)
    if not n:
        return None
    return dict(
        n=n,
        any=float((q > 0).mean()),
        front=float(((q >= 1) & (q <= 3)).mean()),
        rear=float((q > 3).mean()),
        ranks=np.bincount(q, minlength=8).tolist(),
    )


def _summary(s, p, v, sub, part, points, t, labels, seen):
    h, b, d = draw(p[points], t, v.frame.lens, v.frame.affine, v.frame.shape)
    hit = np.where(h >= 0, labels[h], 0)
    if not np.array_equal(hit, board(v, p[points], t, labels)):
        raise ValueError("Raster mismatch")
    core = (hit != 0) & sub
    z = seen[1] - d
    gap = z[core]
    if np.any(gap < -0.02) or np.any(~np.isfinite(gap)):
        raise ValueError("Invalid ray ordering")
    return dict(
        start=coverage(hit, sub),
        observed=coverage(hit, part),
        cleared=int((core & (seen[0] == 6)).sum()),
        millimetres=np.quantile(gap, [0.15, 0.5, 0.85]).tolist() if len(gap) else None,
        blockers={
            int(k): int((seen[0][core] == k).sum()) for k in np.unique(seen[0][core])
        },
        exposed=int(part.sum()),
    )


def scan(s, db, f, lens, source_lens):
    points, t, labels = describe(s)
    poses = samples(s)
    result = {}
    controls = {a: s.names.index("target/" + a) for a in db}
    pos = {i: s.position(i) for _, i in poses}
    for i in controls.values():
        pos[i] = s.position(i)
    for act, views in db.items():
        rows = {}
        idx = controls[act]
        ctrl = s.rec["states"]["target/" + act]["controls"]
        g = float(ctrl.get("jawOpen", 0.0))
        if any(v for k, v in ctrl.items() if k.startswith("jaw") and k != "jawOpen"):
            raise ValueError("Check jaw-only action")
        p = pos[idx]
        for k, z in views.items():
            v = View.build(k, z, f.lenses[lens][k])
            camera = f.lenses[source_lens][k]
            h, _, depth = draw(p, s.m["tri"], camera, z["affine"], v.frame.shape)
            first = np.where(h < 0, 0, s.m["part"][h])
            plate = first == 6
            core = z["lower_teeth_core"]
            if lens == source_lens:
                desc = _summary(s, p, v, core, plate, points, t, labels, (first, depth))
            else:
                hit = board(v, p[points], t, labels)
                desc = dict(
                    start=coverage(hit, core),
                    observed=coverage(hit, plate),
                    exposed=int(plate.sum()),
                )
            rows[k] = dict(
                view=v,
                actual=g,
                core=core,
                plate=plate,
                report=dict(
                    start=g,
                    blocked="enamel" in v.exclude,
                    base=desc,
                    photo=[],
                    control=[],
                ),
            )
        result[act] = rows
    for u, i in poses:
        p = pos[i][points]
        for act, db0 in result.items():
            for k, entry in db0.items():
                v = entry["view"]
                h = board(v, p, t, labels)
                r = entry["report"]
                r["photo"].append(coverage(h, entry["core"]))
                r["control"].append(coverage(h, entry["plate"]))
    return {a: {k: z["report"] for k, z in row.items()} for a, row in result.items()}


def summaries(table, labels):
    # The control uses exactly the visible part of the unaltered lower row.
    # This gives the favourable case of perfect segmentation.
    result = {}
    for mode in ["photo", "control"]:
        for attr in ["any", "front"]:
            values = []
            for k, r in table.items():
                if (
                    not r[mode][0]
                    or r[mode][0]["n"] * STEP**2 < 4.0
                    or (mode == "photo" and r["blocked"])
                ):
                    continue
                q = r["base"]["start" if mode == "photo" else "observed"][attr]
                values.append((k, np.r_[q, [v[attr] for v in r[mode]]]))
            if not values:
                continue
            u = np.array([next(iter(table.values()))["start"], *labels])
            scores = np.array([row[1] for row in values])
            orders = []
            for cut in [None] + list(range(len(scores))):
                use = (
                    np.arange(len(scores)) != cut
                    if cut is not None
                    else np.ones(len(scores), bool)
                )
                if not use.any():
                    continue
                support = scores[use].mean(0)
                best = support.max()
                choice = np.flatnonzero(support >= best - 1.0e-8)
                j = choice[int(np.argmin(abs(u[choice] - u[0])))]
                ok = support >= best - 0.02
                orders.append(
                    dict(
                        exclude=values[cut][0] if cut is not None else None,
                        chosen=float(u[j]),
                        lo=float(np.min(u[ok])),
                        hi=float(np.max(u[ok])),
                        before=float(support[0]),
                        after=float(support[j]),
                        held=(
                            [float(scores[cut, 0]), float(scores[cut, j])]
                            if cut is not None
                            else None
                        ),
                    )
                )
            result[mode + "_" + attr] = dict(
                curves=orders, bearings=[k for k, _ in values]
            )
    return result


def run(
    tag,
    src="transit2",
    lenses=(C7, "cam_inspect1c1", "recorded"),
    source_lens=C7,
    photo="other1",
):
    tick = monotonic()
    out = OUT / valid(tag)
    out.mkdir()
    f, db = grids(photo)
    s = Stage(src, "travel6")
    grid = [u for u, _ in samples(s)]
    report = {}
    for lens in lenses:
        data = scan(s, db, f, lens, source_lens)
        table = {a: summaries(q, grid) for a, q in data.items()}
        for a, b in table.items():
            if "photo_any" in b:
                r = b["photo_any"]["curves"][0]
                print(
                    lens,
                    a,
                    [round(r[k], 3) for k in ["before", "after", "lo", "hi"]],
                    flush=True,
                )
        report[lens] = dict(measures=data, results=table)
    write(
        out / "jaw.json",
        dict(
            source=src,
            source_lens=source_lens,
            labels=grid,
            report=report,
            grid=digest(ARCH / photo / "other.json"),
            geometry=digest(ARCH / src / "bind.json"),
            step=STEP,
            seconds=round(monotonic() - tick, 2),
        ),
    )
    print(tag, round(monotonic() - tick, 2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("--src", default="transit2")
    cli.add_argument("--lenses", nargs="+", default=[C7, "cam_inspect1c1", "recorded"])
    run(**vars(cli.parse_args()))
