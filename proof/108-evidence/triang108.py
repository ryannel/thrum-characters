"""Do exposed edges in front and low predict the turn? Use two independent controls."""

import argparse
from time import monotonic
from types import SimpleNamespace
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from screens108 import OUT, valid, write, digest, ARCH, grids
from local108 import C7, View, STEP
from inspection.edge_triangulation import Plane, cross, segments, agreement
from inspection.incisal_edge import Edge, lower_boundary
from inspection.tooth_depth import order
from jaw108 import board
from bind107 import Stage

C1 = "cam_inspect1c1"
KEYS = ("front", "low", "right45", "left", "right")
FIT = KEYS[:2]


def exposure(z, top):
    move = slice(None, None, 1 if top else -1)

    def ev(k):
        return SimpleNamespace(
            likely=z[k + "_likely"][move], possible=z[k + "_possible"][move]
        )

    field = "upper_teeth" if top else "lower_teeth"
    out = []
    for expand, blur in [(9, 1.35), (5, 0.8), (13, 2.1)]:
        w = lower_boundary(
            z["rgb"][move], ev(field), ev("opening"), expand=expand, blur=blur
        )
        out.append(Edge(w.y if top else z["rgb"].shape[0] - 1 - w.y, w.valid))
    return segments(out)


def synthetic(mask, top):
    y = (
        len(mask) - 1 - np.argmax(mask[::-1], axis=0)
        if top
        else np.argmax(mask, axis=0)
    )
    return segments([Edge(y, mask.sum(0) >= 3)], minimum=8, span=2, jump=6.0)


def state(s, a, banks, views):
    m = s.m
    p = s.position(s.names.index("target/" + a))
    out = {}
    for part in (5, 6):
        t = m["tri"][m["part"] == part]
        who = order(m["rest"], t)[0]
        direct = {}
        exposed = {}
        for k, v in views.items():
            first = board(v, p, m["tri"], m["part"])
            ids = board(v, p, t, who)
            mask = (ids != 0) & (abs(ids) <= 3)
            direct[k] = synthetic(mask, part == 5)
            exposed[k] = synthetic(mask & (first == part), part == 5)
        rows = {
            role: {k: q[part] for k, q in table.items()}
            for role, table in banks.items()
        }
        out[part] = dict(**rows, isolated=direct, visible=exposed)
    return out


def lift(obs, planes, anchor):
    v, w = FIT
    z = []
    stats = dict(query=0, multiple=0, absent=0, rejected=0, points=0)
    for curve in obs[v]:
        p = cross(planes[v], planes[w], curve, obs[w], anchor, 52.0)
        stats["multiple"] += int((p.hits > 1).sum())
        stats["absent"] += int((p.hits == 0).sum())
        stats["rejected"] += int((p.hits == 1).sum()) - len(p.index)
        stats["query"] += len(curve)
        stats["points"] += len(p.index)
        if len(p.index):
            z.append(p.world)
    return (np.vstack(z) if z else np.empty((0, 3))), stats


def metrics(values):
    q = values[np.isfinite(values)]
    out = dict(available=len(values), used=len(q))
    if len(q):
        out.update(
            bias=float(np.median(q)),
            rms=float(np.mean(q**2) ** 0.5),
            p90=float(np.quantile(abs(q), 0.9)),
            mad=float(np.median(abs(q))),
        )
    return out


def match(obs, xy, step, shift=0.0, tolerance=0.48):
    parts = []
    all_values = []
    for line in obs:
        target = line + np.array([0.0, shift / step])
        e = agreement(xy, target, step, allowance=tolerance)
        parts.append(
            dict(
                x=[float(line[:, 0].min()), float(line[:, 0].max())],
                y=float(np.median(line[:, 1])),
                **metrics(e)
            )
        )
        all_values.append(e)
    return dict(
        **metrics(np.concatenate(all_values) if all_values else np.array([])),
        branches=parts
    )


def chart(views, row, projections, out, a):
    W, H = 460, 292
    paper = (21, 30, 36)
    sheet = Image.new("RGB", (len(views) * W, 2 * H + 95), paper)
    pen = ImageDraw.Draw(sheet)
    fn = ImageFont.load_default(size=18)
    for j, k in enumerate(views):
        pen.text(
            (j * W + 8, 7),
            k + ("   /   input" if k in FIT else "   /   prediction"),
            fill="white",
            font=fn,
        )
        for i, role in enumerate(("photo", "isolated")):
            v = views[k]
            img = (
                Image.fromarray(v.z["rgb"].copy())
                if not i
                else Image.new("RGB", v.z["rgb"].shape[1::-1], (37, 50, 59))
            )
            ink = ImageDraw.Draw(img)
            for part in (5, 6):
                color = (253, 182, 89) if part == 5 else (57, 222, 193)
                for q in row[part][role][k]:
                    ink.line([tuple(p) for p in q], fill=color, width=5)
                for x, y in projections[part, role][k]:
                    ink.ellipse(
                        (x - 1.3, y - 1.3, x + 1.3, y + 1.3), fill=(255, 255, 255)
                    )
            sheet.paste(img.crop((70, 54, 70 + W - 4, 54 + H - 4)), (j * W, 36 + i * H))
    pen.text(
        (8, 2 * H + 41),
        a.upper()
        + "     Amber   upper edge       Green   lower edge       White   reconstructed from the first two views",
        fill="white",
        font=fn,
    )
    pen.text(
        (8, 2 * H + 67),
        "Top   photographs     /     Bottom   same camera test on six exposed teeth in each row",
        fill="white",
        font=fn,
    )
    sheet.save(out / (a + ".png"))


def run(
    tag,
    src="transit2",
    photo="other1",
    control=C7,
    lenses=(C7, C1, "recorded"),
    actions=("aa", "ee", "smile", "bite"),
):
    tick = monotonic()
    out = OUT / valid(tag)
    out.mkdir()
    f, db = grids(photo)
    s = Stage(src, "travel6")
    anchor = s.m["anchor"]
    results = {}
    for a in actions:
        views = {
            k: View.build(k, db[a][k], f.lenses[control][k]) for k in KEYS if k in db[a]
        }
        live = {k: {i: exposure(v.z, i == 5) for i in [5, 6]} for k, v in views.items()}
        for k, v in views.items():
            if "enamel" in v.exclude:
                live[k] = {5: [], 6: []}
        records = state(s, a, dict(photo=live), views)
        results[a] = {}
        for lens in lenses:
            planes = {
                k: Plane(f.lenses[lens][k], v.z["affine"]) for k, v in views.items()
            }
            tracks = {}
            projected = {}
            for part in (5, 6):
                record = {}
                tracks[str(part)] = record
                for role, bands in records[part].items():
                    points, stats = lift(bands, planes, anchor)
                    xy = {k: w.project(points) for k, w in planes.items()}
                    projected[part, role] = xy
                    record[role] = dict(totals=stats)
                    for k in views:
                        fields = match(bands[k], xy[k], STEP)
                        fields["strict"] = match(bands[k], xy[k], STEP, tolerance=STEP)
                        if k not in FIT:
                            fields["injected"] = match(
                                bands[k], xy[k], STEP, shift=-4.0
                            )
                        record[role][k] = fields
            results[a][lens] = tracks
            if lens == control:
                chart(views, records, projected, out, a)
            for part in ["5", "6"]:
                rep = {n: r["right45"] for n, r in tracks[part].items()}
                print(
                    a,
                    lens,
                    part,
                    [
                        (k, q["used"], round(q.get("bias", 0.0), 2))
                        for k, q in rep.items()
                    ],
                    flush=True,
                )
    write(
        out / "reprojection.json",
        dict(
            source=src,
            sha=digest(ARCH / src / "bind.json"),
            grid=digest(ARCH / photo / "other.json"),
            lenses=lenses,
            control=control,
            inputs=FIT,
            step=STEP,
            anchor=anchor.tolist(),
            results=results,
            seconds=round(monotonic() - tick, 2),
        ),
    )
    print(tag, round(monotonic() - tick, 2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("--control", default=C7)
    cli.add_argument("--src", default="transit2")
    run(**vars(cli.parse_args()))
