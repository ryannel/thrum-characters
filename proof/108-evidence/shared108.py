"""A permissive check of shared tooth support, independent of edge correspondence."""

from time import monotonic
import argparse
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from triang108 import (
    Plane,
    C1,
    C7,
    exposure,
    grids,
    View,
    STEP,
    FIT,
    OUT,
    ARCH,
    valid,
    digest,
    write,
    Stage,
    board,
    synthetic,
)
from inspection.shared_support import probe


def stats(b):
    def q(t):
        return [float(v) for v in np.quantile(t, [0.0, 0.1, 0.5, 0.9, 1.0])]

    return dict(
        n=len(b.lower),
        lower=q(b.lower),
        upper=q(b.upper),
        speed=q(np.max(b.speed, axis=1)),
        near=int((b.upper <= 0.48).sum()),
        rejected=int((b.lower > 0.48).sum()),
        beyond=int((b.lower > 1.5).sum()),
        separate=int((np.max(b.individual, axis=1) > 0.48).sum()),
    )


def screenshot(out, a, db, tissue, results):
    row = Image.new("RGB", (3 * 446, 366), (20, 30, 37))
    pen = ImageDraw.Draw(row)
    fn = ImageFont.load_default(size=17)
    key = tissue + "_possible"
    for j, k in enumerate([*FIT, "right45"]):
        z = db[a][k]
        src = Image.fromarray(z["rgb"])
        ink = ImageDraw.Draw(src)
        if k in FIT:
            mask = z[key]
            rim = mask & ~(
                np.roll(mask, 1, 1)
                & np.roll(mask, -1, 1)
                & np.roll(mask, 1, 0)
                & np.roll(mask, -1, 0)
            )
            y, x = np.nonzero(rim)
            ink.point(list(zip(x.tolist(), y.tolist())), fill=(251, 217, 98))
        for xy, probe0, planes in results:
            points = xy if k not in FIT else planes[k].project(probe0.nearest)
            for (x, y), lo, hi in zip(points, probe0.lower, probe0.upper, strict=True):
                c = (
                    (238, 75, 92)
                    if lo > 0.48
                    else (27, 239, 183) if hi <= 0.48 else (227, 220, 181)
                )
                ink.ellipse((x - 1.6, y - 1.6, x + 1.6, y + 1.6), fill=c)
        row.paste(src.crop((79, 47, 520, 353)), (446 * j, 28))
        pen.text(
            (j * 446 + 8, 4),
            k
            + (
                "    /    closest joint projection"
                if k in FIT
                else "    /    tested rays"
            ),
            fill="white",
            font=fn,
        )
    pen.text(
        (10, 338),
        a.upper()
        + "     "
        + tissue.replace("_", " ")
        + "     Yellow   possible region       Pink   outside both-view test       Green   possible in both",
        font=fn,
        fill="white",
    )
    row.save(out / (a + "_" + tissue + ".png"))


def run(
    tag,
    source="transit2",
    photo="other1",
    actions=("aa", "ee", "smile"),
    spacing=0.125,
    lenses=(C7, C1, "recorded"),
):
    tick = monotonic()
    out = OUT / valid(tag)
    out.mkdir()
    f, db = grids(photo)
    s = Stage(source, "travel6")
    anchor = s.m["anchor"]
    log = {}
    for a in actions:
        frame = {k: View.build(k, db[a][k], f.lenses[C7][k]) for k in (*FIT, "right45")}
        p = s.position(s.names.index("target/" + a))
        for part, tissue in [(5, "upper_teeth"), (6, "lower_teeth")]:
            top = part == 5
            label = a + "_" + tissue
            src = frame["right45"]
            se = exposure(src.z, top)
            if not se:
                continue
            log[label] = {}
            arch = s.m["tri"][s.m["part"] == part]
            clear = {
                k: board(v, p, arch, np.ones(len(arch), int)) != 0
                for k, v in frame.items()
            }
            bare = synthetic(clear["right45"], top)
            real = {k: v.z[tissue + "_possible"] for k, v in frame.items()}
            on_screen = {
                k: board(v, p, s.m["tri"], s.m["part"]) == part
                for k, v in frame.items()
            }
            live = synthetic(on_screen["right45"], top)
            draw = []
            for lens in lenses:
                planes = {
                    k: Plane(f.lenses[lens][k], v.z["affine"]) for k, v in frame.items()
                }
                report = {}
                log[label][lens] = report
                for role, edges, masks in [
                    ("photo", se, real),
                    ("isolated", bare, clear),
                    ("injected", bare, clear),
                    ("visible", live, on_screen),
                ]:
                    cases = []
                    report[role] = cases
                    if not all(masks[k].any() for k in FIT):
                        continue
                    targets = [(planes[k], masks[k], STEP) for k in FIT]
                    for line in edges:
                        trials = []
                        for offset in ([2, 4, 8] if role == "photo" else [4]):
                            xy = line + [0.0, offset * (-1.0 if top else 1.0)]
                            x, y = np.rint(xy).astype(int).T
                            ok = (
                                (x >= 0)
                                & (x < masks["right45"].shape[1])
                                & (y >= 0)
                                & (y < masks["right45"].shape[0])
                            )
                            ii = np.flatnonzero(ok)
                            use = masks["right45"][y[ii], x[ii]]
                            xy = xy[ii[use]]
                            if not len(xy):
                                continue
                            if role == "injected":
                                xy[:, 1] += (1 if top else -1) * 4.0 / STEP
                            z = probe(
                                planes["right45"],
                                xy,
                                targets,
                                anchor,
                                64.0,
                                spacing=spacing,
                            )
                            record = stats(z)
                            if role == "photo":
                                ix, iy = xy.astype(int).T
                                record["strong"] = int(
                                    src.z[tissue + "_core"][iy, ix].sum()
                                )
                                if lens == C7 and offset == 4:
                                    draw.append((xy, z, planes))
                            trials.append(dict(offset=offset, **record))
                        cases.append(
                            dict(
                                start=float(line[0, 0]),
                                end=float(line[-1, 0]),
                                trials=trials,
                            )
                        )
                print(
                    label,
                    lens,
                    [
                        (r["n"], r["strong"], r["rejected"], round(r["lower"][2], 2))
                        for c in report["photo"]
                        for r in c["trials"]
                        if r["offset"] == 4
                    ],
                    round(monotonic() - tick, 2),
                    flush=True,
                )
            if draw:
                screenshot(out, a, db, tissue, draw)
    write(
        out / "audit.json",
        dict(
            source=source,
            receipt=digest(ARCH / source / "bind.json"),
            grid=digest(ARCH / photo / "other.json"),
            spacing=spacing,
            control=C7,
            radius=64.0,
            step=STEP,
            anchor=anchor.tolist(),
            results=log,
            seconds=round(monotonic() - tick, 2),
        ),
    )
    print(tag, round(monotonic() - tick, 2), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("--spacing", type=float, default=0.125)
    run(**vars(cli.parse_args()))
