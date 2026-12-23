"""Neutral likeness and functional apertures on the full body, including a blink probe."""

from target import HOME, write, digest
from controls import bank
from harness.articulate import (
    seal_line,
    eyelids,
    reserve,
    statistics,
    wet_line,
    commissure,
    refine_controls,
)
from harness.optics import shell
from harness.patch import subset
from harness.contact import crossings
from harness.surface import ratio
from base import triangles, ramp, catmull
from multires import limit
from studio import save, board
from inspect_master import render
import numpy as np
import argparse, shutil, time


def optics(eyes):
    geom = []
    for side, (c, r) in eyes.items():
        p, t, m = shell(r)
        geom.append((p + c, t, m + 1))
    return geom


def shot(
    v,
    q,
    eyes,
    yaw=0,
    pitch=0,
    light=-38,
    size=(602, 664),
    span=284,
    focus=(0, 1583, 55),
):
    pos = [v]
    tri = [triangles(q)]
    regions = [np.zeros(len(tri[0]), dtype=int)]
    offsets = len(v)
    for p, t, mat in optics(eyes):
        pos.append(p)
        tri.append(t + offsets)
        offsets += len(p)
        regions.append(mat)
    return render(
        np.vstack(pos) * 1000,
        np.vstack(tri),
        np.concatenate(regions),
        focus=focus,
        size=size,
        span=span,
        yaw=yaw,
        pitch=pitch,
        light=light,
        up=28,
    )


def local(v, q, name):
    ix, f = subset(q, v[:, 1] > v[747, 1] - 0.082)
    tri = triangles(f)
    n = len(crossings(v[ix], tri))
    count = len(crossings(limit(v[ix], f), tri))
    if n:
        print(name, "local", n, "limit", count, flush=True)
    return n, count


def run(
    label,
    source,
    legacy=False,
    margin=0.65,
    seal=0.97,
    relief=1.0,
    charts_only=False,
    socket=False,
    depth=1.0,
    clear=0.38,
    guard=False,
):
    t = time.monotonic()
    out = HOME / label
    out.mkdir(exist_ok=True, parents=True)
    base = HOME / source
    inp = np.load(base / "level0.npz")
    v = inp["v"].copy()
    q = inp["q"]
    start = v.copy()
    shapes = bank()
    v = seal_line(v, q, strength=seal)
    print("sealed", local(v, q, "mouth"))
    eyes, charts = eyelids(v, q, shapes, not legacy)
    if margin:
        reserve(v, q, shapes, eyes, charts, margin * 0.001)
    if socket:
        from likeness import reload
        from harness.socket import adapt

        spec = adapt(
            v,
            q,
            shapes,
            eyes,
            charts,
            reload(v, HOME / "lenses")["front"],
            clear,
            depth=depth,
        )
        print("socket", spec)
    if not legacy:
        commissure(v, q, shapes)
        changes = refine_controls(v, q, shapes)
        print(
            "corrections",
            {
                k: (len(a["pairs"]), a["pairs"][-1], a["peak_mm"])
                for k, a in changes.items()
            },
        )
    rec = statistics(v, q, shapes, eyes, charts)
    if not legacy:
        rec["corrections"] = changes
    if socket:
        rec["socket"] = spec
    rec["input"] = digest(base / "level0.npz")
    rec["eyes"] = {k: a.round(7).tolist() for k, a in eyes.items()}
    rec["neutral"] = local(v, q, "aperture")
    print("area", ratio(start, v, triangles(q)).min(), flush=True)
    if charts_only:
        return
    top, bottom = wet_line(len(v), q)
    print(
        "seam centre",
        float((v[top[len(top) // 2], 1] - v[bottom[len(bottom) // 2], 1]) * 1000),
        flush=True,
    )
    np.savez_compressed(out / "face.npz", **shapes)
    np.savez(out / "blink.npz", **eyes, **{k + "rings": a for k, a in charts.items()})
    shutil.copyfile(base / "joints.npz", out / "joints.npz")
    raw = v - inp["v"] + inp["delta"]
    blink = shapes["eyeBlinkLeft"] + shapes["eyeBlinkRight"]
    smile = 0.35 * shapes["mouthSmileLeft"] + 0.3 * shapes["mouthSmileRight"]
    jaw = 0.22 * shapes["jawOpen"]
    if guard:
        from scipy.spatial import cKDTree
        from conform import islands
        from lip_rings import BOOTH

        a, b, tag = islands()
        support = np.unique(
            np.r_[
                np.asarray(BOOTH)[:, :3].ravel(),
                charts["Left"][:3].ravel(),
                charts["Right"][:3].ravel(),
                q[np.isin(tag, [1, 3, 6])].ravel(),
            ]
        )
        damping = ramp(0.0037, 0.014, cKDTree(v[support]).query(v)[0])
    for i in range(3):
        if i:
            op, q = catmull(len(v), q)
            layer = base / f"level{i}.npz"
            raw = np.load(layer if layer.exists() else HOME / "cap" / layer.name)[
                "delta"
            ].copy()
            basev = op @ v
            raw *= 1.0 + (relief - 1.0) * ramp(1.43, 1.495, basev[:, 1:2])
            if guard:
                damping = op @ damping
                fade = ramp(0.04, 0.94, damping)
                raw *= fade[:, None]
            v = basev + raw
            blink = op @ blink
            smile = op @ smile
            jaw = op @ jaw
        np.savez(out / f"level{i}.npz", v=v, q=q, delta=raw)
        ix, f = subset(q, v[:, 1] > v[747, 1] - 0.080)
        tri = triangles(f)
        row = []
        for delta in [0, 0.5 * blink, blink, smile, jaw]:
            pts = limit((v + delta)[ix], f)
            pairs = crossings(pts, tri)
            row.append(len(pairs))
        print("level", i, row, flush=True)
        rec[f"level{i}"] = row
    rendered = []
    for extra, y, p, l in [
        (0, 0, 0, -36),
        (0, -31, 5, 45),
        (0, -83, 0, -28),
        (0, 128, -8, -49),
    ]:
        rendered.append(shot(limit((v + extra)[ix], f), f, eyes, y, p, l))
    save(board([rendered]), out / "neutral.jpg", 1850)
    expressions = []
    for off, y in [(0, 0), (blink * 0.5, 0), (blink, 0), (smile, -12)]:
        expressions.append(
            shot(
                limit((v + off)[ix], f),
                f,
                eyes,
                y,
                0,
                -31,
                size=(620, 620),
                span=170,
                focus=[0, 1565, 121],
            )
        )
    save(board([expressions]), out / "blink.jpg", 1830)
    rec["seconds"] = round(time.monotonic() - t, 2)
    write(out / "apertures.json", rec)
    print(rec["seconds"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--label", required=True)
    cli.add_argument("--source", default="facial0")
    cli.add_argument("--legacy", action="store_true")
    cli.add_argument("--margin", type=float, default=0.65)
    cli.add_argument("--seal", type=float, default=0.97)
    cli.add_argument("--relief", type=float, default=1.0)
    cli.add_argument("--socket", action="store_true")
    cli.add_argument("--depth", type=float, default=1.0)
    cli.add_argument("--clear", type=float, default=0.38)
    cli.add_argument("--guard", action="store_true")
    cli.add_argument("--charts-only", action="store_true")
    run(**vars(cli.parse_args()))
