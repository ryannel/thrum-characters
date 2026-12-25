"""Show the opposed incisor sections and the interior turn at the lip on reload."""

import argparse
from time import monotonic
import numpy as np
from PIL import Image, ImageDraw
from target import read, write, HOME, SUBJECT
from correspond import valid, BASE, checksum
from perform import setup, change
from path_probe import surface
from inspection.tissue_gap import sections, closest, point
from inspection.contacts import Contacts
from inspection.face_orientation import compare
from inspection.crown_address import name
from path_fit import J, F
from lip_rings import BOOTH
from plates import label, INK, MUTED, BG, MINT, AMBER

RED = (255, 139, 145)
DIM = (74, 95, 113)
NAVY = (26, 36, 45)


def readout(master, amount):
    src = HOME / valid(master)
    sha = checksum(src / SUBJECT.blend)
    if sha != read(src / "master.json")["sha256"]:
        raise ValueError("Check file")
    keys, _, _, _, _ = setup(src, 0)
    ix, t, r, arch = surface(keys)
    a = change(keys, {J: amount})[ix].astype(float)
    b = change(keys, {F: 1.0})[ix].astype(float)
    keys["Corrective contour rest"].value = 0.0
    # Inspect the untreated control before any endpoint repair.
    if "Corrective funnel release" in keys:
        keys["Corrective funnel release"].mute = True
    control = change(keys, {F: 1.0})[ix].astype(float)
    keep = np.isin(ix, np.asarray(BOOTH)[:, :7])
    faces = t[(r == 0) & keep[t].all(1)]
    info = compare(control, b, faces)
    with Contacts(a, t) as tree:
        pairs = tree.pairs(a)
        hits = pairs[arch.keep(pairs)]
    return dict(
        name=master,
        sha=sha,
        ix=ix,
        tri=t,
        arch=arch,
        jaw=a,
        lip=b,
        control=control,
        fold=info.summary(),
        hits=hits,
    )


def witness(src):
    hits = src["hits"]
    slots = src["arch"].slot
    incisor = hits[(slots[hits] != 0).all(1)]
    if not len(incisor):
        raise ValueError("Expected obstructed crowns")
    pairs = np.sort(slots[incisor], axis=1)
    ids, n = np.unique(pairs, axis=0, return_counts=True)
    u, d = ids[n.argmax()]
    if u > 10 or d < 10:
        raise ValueError("Expected upper and lower teeth")
    f = src["tri"]
    a = src["jaw"]
    ia, ib = f[slots == u], f[slots == d]
    top, bottom = [a[np.unique(t), 0] for t in (ia, ib)]
    xs = np.linspace(max(top.min(), bottom.min()), min(top.max(), bottom.max()), 151)[
        1:-1
    ]
    ok = []
    for x in xs:
        ab = [sections(a, t, x) for t in (ia, ib)]
        if any(c is None for c in ab):
            continue
        dist, i, j = closest(*ab)
        if dist < 0.00001:
            ok.append((x, point(ab[0], i)))
    if not ok:
        raise ValueError("No crossing found in section")
    x, v = ok[len(ok) // 2]
    return int(u), int(d), float(x), v


def panel(center, curves, colors, width=488, height=195, scale=49):
    img = Image.new("RGB", (width * 2, height * 2), NAVY)
    d = ImageDraw.Draw(img)

    def project(p):
        return tuple(
            np.rint(
                [width, height]
                + (np.asarray(p) - center)[::-1] * [scale * 2, -scale * 2]
            ).astype(int)
        )

    for segments, c in zip(curves, colors, strict=True):
        for a, b in segments:
            start, end = project(a), project(b)
            d.line([start, end], fill=c, width=6)
            for x, y in (start, end):
                d.ellipse((x - 3, y - 3, x + 3, y + 3), fill=c)
    d.line(
        [(28, 2 * height - 27), (28 + 2 * scale, 2 * height - 27)], fill=MUTED, width=5
    )
    label(d, (41 + 2 * scale, 2 * height - 45), "1 mm", 27, MUTED)
    return img.resize((width, height), Image.Resampling.LANCZOS)


def run(tag, before, after, amount=0.48):
    tick = monotonic()
    out = BASE / valid(tag)
    out.mkdir()
    stages = [readout(k, amount) for k in (before, after)]
    first, second = stages
    if not np.array_equal(first["ix"], second["ix"]) or not np.array_equal(
        first["tri"], second["tri"]
    ):
        raise ValueError("Different topology")
    if np.max(abs(first["control"] - second["control"])) > 0.002:
        raise ValueError("Different prior")
    u, d, x, center = witness(first)
    membership = first["arch"].slot
    if not np.array_equal(membership, second["arch"].slot):
        raise ValueError("Changed tooth IDs")
    groups = [first["tri"][membership == k] for k in (u, d)]
    n = 2
    w = 488
    img = Image.new("RGB", (2 * w + 42, 670), BG)
    b = ImageDraw.Draw(img)
    label(
        b,
        (14, 9),
        f"Forward slide at {amount*100:g}%     /    {name(u)} and {name(d)}    /    section at x = {x:+.2f} mm",
        21,
        INK,
        True,
    )
    label(b, (14, 44), "Upper incisor", 17, MINT)
    label(b, (157, 44), "Lower incisor", 17, AMBER)
    label(b, (2 * w - 85, 44), "Anterior →", 16, MUTED)
    label(
        b,
        (14, 346),
        "Upper lip   /   full funnel    /    same material points from lining to skin",
        20,
        INK,
        True,
    )
    label(b, (14, 378), "Before the contour change", 16, MUTED)
    label(b, (270, 378), "Evaluated lip", 16, MINT)
    label(b, (2 * w - 207, 378), "Side projection of one strip", 15, MUTED)
    # Choose the material column nearest to the worst reversed triangle.
    mobile = np.isin(first["ix"], np.asarray(BOOTH)[:, :7])
    tri = first["tri"]
    weak = first["ix"][tri[mobile[tri].all(1)][first["fold"]["weakest_triangle"]]]
    bset = np.asarray(BOOTH)
    j, r, c = np.argwhere(np.isin(bset, weak))[0]
    row = bset[j, :7, c]
    idx = np.searchsorted(first["ix"], row)
    if not np.array_equal(first["ix"][idx], row):
        raise ValueError("Check material strip")
    ref = first["control"][idx, 1:]
    origin = first["lip"][idx[2], 1:] + [0.9, -1.0]

    def links(z):
        return np.stack([z[:-1], z[1:]], axis=1)

    results = {}
    for i, rec in enumerate(stages):
        sx = 14 + i * (w + 14)
        k = rec["name"]
        cap = ["Before", "Corrected"][i]
        cuts = [sections(rec["jaw"], f, x) for f in groups]
        distance, ia, ib = closest(*cuts)
        img.paste(
            panel(center, [a.segments() for a in cuts], [MINT, AMBER], scale=97),
            (sx, 75),
        )
        count = len(rec["hits"])
        label(
            b,
            (sx, 280),
            f"{cap}     {count} crossing triangle pairs",
            18,
            RED if count else INK,
            True,
        )
        label(b, (sx, 307), f"Separation at this cut    {distance:.3f} mm", 16, MUTED)
        lip = rec["lip"][idx, 1:]
        pic = panel(
            origin, [links(ref), links(lip)], [MUTED, MINT], height=195, scale=44
        )
        img.paste(pic, (sx, 407))
        a = rec["fold"]
        label(
            b,
            (sx, 614),
            f"{cap}     {a['negative']} reversed triangles",
            18,
            RED if a["negative"] else INK,
            True,
        )
        label(b, (sx, 639), f"Smallest area ratio     {a['least_area']:.2f}", 16, MUTED)
        results[k] = dict(sha=rec["sha"], contacts=count, gap=float(distance), fold=a)
    img.save(out / "crossings.png")
    write(
        out / "audit.json",
        dict(
            states=results,
            columns=[int(j), int(c)],
            slots=[u, d],
            x=x,
            amount=amount,
            seconds=round(monotonic() - tick, 2),
        ),
    )
    print(tag, results, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("before")
    cli.add_argument("after")
    cli.add_argument("--amount", type=float, default=0.48)
    run(**vars(cli.parse_args()))
