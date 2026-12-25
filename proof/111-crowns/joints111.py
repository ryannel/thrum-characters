"""Cross the rigid assembly's facing surfaces with the original five smile views."""

import argparse
from time import monotonic
import numpy as np
from PIL import Image, ImageDraw
from cache100 import ROOT, valid, write, digest
from local108 import Model, STEP
from screens108 import ARCH
from select108 import identities, rendered
from evidence107 import evidence, patch
from proof109 import picture
from plates import label, INK, MINT, MUTED, BG, AMBER, color
from smile104 import panel
from harness.crown_chain import split
from inspection.proximal import Facing, projected

OUT = ROOT / ".cache/review111"
IDS = tuple(range(-7, 0)) + tuple(range(1, 8))
PAIRS = list(zip(IDS, IDS[1:]))
TARGETS = PAIRS[2:-2]


def frame(p, ts, pair):
    a, b = pair
    A = p[np.unique(ts[a])]
    B = p[np.unique(ts[b])]
    n, d = split(A, B)
    f = Facing.locate(A, B, n)
    if abs(d - f.clearance) > 1.0e-6:
        raise ValueError("Check separating plane")
    return f


def measure(p, ts, step, phases=((0.0, 0.0), (0.3, -0.4))):
    scans = {}
    records = {}
    for pair in PAIRS:
        a, b = pair
        f = frame(p, ts, pair)
        reps = [f.scan(p, ts[a], ts[b], step=step, phase=phase) for phase in phases]
        scans[pair] = reps[0]
        records[str(pair)] = dict(
            clearance=f.clearance,
            axes=f.axes.tolist(),
            base=f.origin.tolist(),
            phases=[s.summary() for s in reps],
        )
    return scans, records


def chart(out, scans, step):
    board = Image.new("RGB", (1226, 693), BG)
    g = ImageDraw.Draw(board)
    label(
        g, (22, 15), "Upper crowns   /   Space between facing surfaces", 26, INK, True
    )
    label(
        g,
        (22, 57),
        "Bright pixels are within 0.20 mm.  Each cell looks along the arch.  The biting edges are below.",
        19,
        MUTED,
    )
    for i, pair in enumerate(TARGETS):
        sc = scans[pair]
        x = 15 + i * 133
        v = sc.gaps
        ok = np.isfinite(v)
        tile = color(
            v,
            ok,
            [0, 0.1, 0.20, 0.21, 0.6, 1.3, 3.0, 5.0],
            [
                (253, 231, 141),
                (255, 207, 95),
                AMBER,
                MINT,
                (51, 149, 149),
                (38, 89, 112),
                (40, 53, 70),
                (26, 35, 46),
            ],
        )
        width, height = np.rint(np.array(tile.size) * 23.0 * step).astype(int)
        # Keep the same magnification and align the incisal plane for all pairs.
        left = round(124 + sc.origin[0] * 23.0)
        bottom = round(445 - sc.origin[1] * 23.0)
        tmp = Image.new("RGB", (131, 360), BG)
        tmp.paste(
            tile.resize((width, height), Image.Resampling.NEAREST).transpose(
                Image.Transpose.FLIP_TOP_BOTTOM
            ),
            (left, bottom - height - 94),
        )
        board.paste(tmp, (x, 94))
        stats = sc.summary()
        bands = stats["bands"]
        for y, s, tint in [
            (467, "%+d    %+d" % pair, INK),
            (506, "%.2f" % stats["nearest"], MUTED),
            (542, "%.2f" % bands["0.200"]["height"], AMBER),
            (578, "%.2f" % bands["0.400"]["height"], MINT),
        ]:
            label(g, (x + 27, y), s, 19, tint, True)
    label(
        g,
        (23, 631),
        "Rows   /   Crown IDs      ·      nearest separation      ·      longest height within 0.20 mm      ·      within 0.40 mm",
        18,
        MUTED,
    )
    label(
        g,
        (23, 659),
        "Dimensions in rig millimetres. A small gap is not a measured physical contact.",
        16,
        MUTED,
    )
    board.save(out / "bands.png")


def photo(m, p, slot, view):
    v = m.views["smile"][view]
    r = rendered(m, p, v, slot)
    obs = evidence(m.f.images[view])
    records = {}
    any_gap = np.zeros(obs.positive.shape, bool)
    for pair in PAIRS:
        gap, support, stats = projected(
            r["teeth"], r["part"], *pair, obs.positive, obs.excluded, STEP
        )
        records[str(pair)] = stats
        any_gap |= gap
    count = obs.compare(r["teeth"])
    ok = any_gap & obs.positive
    values = dict(
        inside=float(any_gap.sum() * STEP**2),
        missed=float(ok.sum() * STEP**2),
        excluded=float((any_gap & obs.excluded).sum() * STEP**2),
    )
    records.update(union=values, match=count)
    x, y = np.where(obs.positive)[::-1]
    center = np.array([(x.min() + x.max()) / 2, (y.min() + y.max()) / 2])
    direction = -1 if view == "left" else 1
    clay = picture(m, v, p, -54 * direction)[0]
    other = picture(m, v, p, 65 * direction)[0]
    rgb = Image.fromarray(v.z["rgb"])
    alternate = np.asarray(clay).astype(float) * 0.48
    alternate[any_gap] = MINT
    alternate[ok] = AMBER
    guide = Image.fromarray(alternate.astype("uint8"))
    thumb = [
        (patch(img, center, (173, 82)), cap)
        for img, cap in [
            (rgb, view),
            (clay, "%.2f mm² between crowns" % values["inside"]),
            (guide, "%.2f mm² with reference enamel" % values["missed"]),
            (other, "Light reversed"),
        ]
    ]
    return records, thumb


def run(tag, source="sampled6", step=0.04):
    tick = monotonic()
    out = OUT / valid(tag)
    out.mkdir()
    m = Model(source, "travel8")
    try:
        p = m.geometry("smile")[0]
        slot = identities(m)
        ts = {i: m.t[slot == i] for i in IDS}
        scans, data = measure(p, ts, step)
        for k, r in data.items():
            f = r["phases"][0]
            print(
                k,
                "closest",
                round(f["nearest"], 3),
                "height",
                *[round(v["height"], 2) for v in f["bands"].values()]
            )
        chart(out, scans, step)
        images = []
        readings = {}
        for view in ("front", "low", "right45", "right", "left"):
            r, q = photo(m, p, slot, view)
            images.append(q)
            readings[view] = r
            print(view, r["union"], flush=True)
        panel(
            ["Reference", "Sculpt", "Gold    /   Missing enamel", "Same geometry"],
            (414, 196),
            images,
        ).save(out / "views.jpg", quality=97, subsampling=0)
        seconds = round(monotonic() - tick, 2)
        write(
            out / "joint.json",
            dict(
                source=source,
                receipt=m.seal,
                step=step,
                pairs=data,
                views=readings,
                revision=digest(ARCH / source / "bind.json"),
                seconds=seconds,
            ),
        )
        print(tag, seconds)
    finally:
        m.close()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("--source", default="sampled6")
    cli.add_argument("--step", type=float, default=0.04)
    run(**vars(cli.parse_args()))
