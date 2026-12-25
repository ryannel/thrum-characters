"""Show what isolated arch coverage means once lips, gums and bite return."""

import argparse
from time import monotonic
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import ConvexHull
from data107 import valid, read, write, digest, source, OUT
from evidence107 import evidence, patch, mark
from inspection.projection import directions, Screen, unit
from raster import interp
from depth_inputs import draw
from smile104 import panel
from plates import label, clay, MINT, INK, BG, MUTED, AMBER
from fit107 import vector, contacts


def full(f, mesh, x, lens, k, key="action"):
    p = f.poses[mesh]
    t = p["tri"]
    part = p["part"]
    v = p[key].copy()
    v[p["points"]] = x
    frame = f.project(lens, k)
    hit, b, z = draw(v, t, frame.lens, frame.affine, frame.shape)
    norm = unit(interp(directions(v, t), t, hit, b) @ frame.lens.R.T).astype("f")
    ids = np.where(hit >= 0, part[hit], 0)
    z[hit < 0] = -1.0e4
    norm[hit < 0] = 0
    return Screen(hit, b, z.astype("f"), norm, ids), np.where(
        ids == 5, p["slot"][hit], 0
    )


def score(a, q):
    r = a.compare(q)
    return 100.0 * (1 - r["wrong"] / r["labelled"])


def overview(variants, t, lab):
    s = 2
    w, h = 414, 455
    board = Image.new("RGB", (len(variants) * w * s, h * s), BG)
    g = ImageDraw.Draw(board)
    for i, (name, x) in enumerate(variants):
        offset = w * i
        label(g, ((offset + 15) * s, 14 * s), name, 22 * s, INK, True)
        form = vector(x, t, lab)
        d = form["by_rank"][2]["depth"]
        label(
            g,
            ((offset + 15) * s, 44 * s),
            "Incisor to canine    %.1f mm" % d,
            17 * s,
            MINT,
        )
        for j in np.unique(lab):
            if j == 0:
                continue
            pp = x[np.unique(t[lab == j])][:, [0, 2]]
            points = (pp - np.asarray(form["front"])[[0, 2]]) * [5.25, -5.25] + [
                offset + w / 2.0,
                118.0,
            ]
            hull = ConvexHull(points)
            color = MINT if abs(j) == 1 else AMBER if abs(j) == 3 else MUTED
            g.polygon(
                [tuple(y) for y in points[hull.vertices] * s],
                fill=color,
                outline=BG,
                width=s,
            )
        for k in (0, d):
            y = (118 + k * 5.25) * s
            for xx in range(offset + 23, offset + 396, 10):
                g.line((xx * s, y, (xx + 6) * s, y), fill=INK, width=1 * s)
        g.line(
            [(s * (offset + 20), 425 * s), (s * (offset + 20 + 52.5), 425 * s)],
            fill=INK,
            width=3 * s,
        )
        label(g, ((offset + 81) * s, 413 * s), "10 mm", 16 * s)
    return board.resize((board.width // s, board.height // s), Image.Resampling.LANCZOS)


def run(
    tag,
    fit_name="real1",
    prior="contour3",
    lens="cam_inspect1c7",
    mode="photo",
    gate=False,
    views=("left", "front", "right", "low", "right45"),
):
    tick = monotonic()
    out = OUT / valid(tag)
    out.mkdir()
    folder = OUT / valid(fit_name)
    doc = read(folder / "fits.json")
    f = source(doc["source"])
    if f.meta["seal"] != doc["inputs"] or digest(folder / "fits.npz") != doc["file"]:
        raise ValueError("Check prior and solution")
    base, t, lab = f.arch(prior)
    cur = "slip3" if mode == "photo" else "contour3"
    if not np.array_equal(f.arch(cur)[1], t) or not np.array_equal(f.arch(cur)[2], lab):
        raise ValueError("Check upper assembly")
    cases = []
    with np.load(folder / "fits.npz") as file:
        for kind, name in [
            ("rigid", "Rigid placement"),
            ("arch", "Flexible arch trial"),
        ]:
            key = "_".join((prior, lens, kind))
            r = doc["results"][key]
            if r["mode"] != mode:
                raise ValueError("Check evidence")
            cases.append((name, file[key]))
    variants = [("Starting arch", base)] + cases
    overview(variants, t, lab).save(out / "arch.png")
    rows, hidden = [], []
    scores = {}
    for k in views:
        z = f.images[k]
        a = evidence(z, mode)
        y, x = np.where(a.positive)
        center = np.array([np.median(x), np.median(y)])
        rgb = (
            z["rgb"]
            if mode == "photo"
            else np.uint8(np.clip(np.nan_to_num(z["known_normal"]) * 70 + 135, 0, 255))
        )
        start = patch(Image.fromarray(rgb), center, (176, 94))
        row = [(start, k)]
        comparisons = [(start, k)]
        rec = {}
        for name, v in variants:
            q = f.project(lens, k).labels(v, t, lab)
            s, hit = full(f, cur, v, lens, k)
            if np.any((hit != 0) & (hit != q)):
                raise ValueError("Full face disagrees with upper arch")
            rr = clay(s, 0.16, light=43 if k == "left" else -43)
            row.append(
                (patch(rr, center, (176, 94)), f"Visible match   {score(a,hit):.1f}%")
            )
            comparisons.append(
                (
                    patch(mark(rgb, a, q), center, (176, 94)),
                    f"Upper arch alone   {score(a,q):.1f}%",
                )
            )
            rec[name] = dict(
                isolated=a.compare(q),
                visible=a.compare(hit),
                lost=int(((a.labels != 0) & (a.labels == q) & (hit == 0)).sum()),
            )
            print(k, name, round(score(a, q), 1), round(score(a, hit), 1))
        rows.append(row)
        hidden.append(comparisons)
        scores[k] = rec
    columns = ["Reference"] + [n for n, _ in variants]
    for name, pages in [("full", rows), ("isolated", hidden)]:
        sheet = panel(columns, (352, 188), pages)
        sheet.save(out / (name + ".jpg"), quality=96, subsampling=0)
        panel(
            [columns[j] for j in (0, 2, 3)],
            (352, 188),
            [[r[j] for j in (0, 2, 3)] for r in pages[:3]],
        ).save(out / (name + "_short.jpg"), quality=96, subsampling=0)
    hits = {name: contacts(f.poses[cur], v) for name, v in variants}
    veto = {
        name: sum(sum(row.values()) for row in states.values())
        for name, states in hits.items()
    }
    for name, value in veto.items():
        print(name, "intersecting pairs", value)
    write(
        out / "visible.json",
        dict(
            source=fit_name,
            inputs=digest(folder / "fits.json"),
            cur=cur,
            prior=prior,
            lens=lens,
            mode=mode,
            results=scores,
            contacts=hits,
            seconds=round(monotonic() - tick, 2),
        ),
    )
    if gate and veto[variants[-1][0]]:
        raise SystemExit(2)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("--fit-name", default="real1")
    cli.add_argument("--prior", default="contour3")
    cli.add_argument("--lens", default="cam_inspect1c7")
    cli.add_argument("--mode", choices=["photo", "known"], default="photo")
    cli.add_argument("--gate", action="store_true")
    run(**vars(cli.parse_args()))
