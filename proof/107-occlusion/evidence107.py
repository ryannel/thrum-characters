"""What displacement does each view prefer with identical rigid geometry?"""

from time import monotonic
import argparse
import numpy as np
from PIL import Image
from data107 import OUT, valid, write, digest, source
from inspection.enamel_evidence import Rays, pixels, field, shift, minimum
from smile104 import panel

MODELS = (
    "individual",
    "recorded",
    "cam_inspect1c7",
    "cam_inspect1c1",
    "topcam_inspect1c7",
)


def evidence(z, kind="photo", guard=2):
    if kind == "known":
        return Rays(z["known"], z["known_ids"], z["known_void"])
    if kind == "raw":
        return Rays(z["mask"], np.where(z["mask"], z["ids"], 0), z["void"])
    if kind == "photo":
        return pixels(z["mask"], z["ids"], z["void"], z["possible"].any(0), guard=guard)
    raise ValueError("Check measurement type")


def patch(image, center, extent=(205, 82)):
    center = np.clip(center, extent, np.array(image.size) - extent).astype(int)
    return image.crop(tuple(np.r_[center - extent, center + extent]))


def mark(rgb, obs, render):
    a = rgb.astype(float) * 0.53
    known = obs.labels != 0
    blue = known & (render == obs.labels)
    red = obs.excluded & (render != 0)
    amber = known & (render != obs.labels) & (render != 0)
    green = obs.positive & ~known & (render != 0)
    absent = obs.positive & (render == 0)
    for mask, tint in [
        (blue, [56, 186, 244]),
        (red, [239, 41, 84]),
        (amber, [251, 174, 58]),
        (green, [108, 232, 185]),
        (absent, [253, 255, 255]),
    ]:
        a[mask] = 0.24 * a[mask] + 0.76 * np.array(tint)
    return Image.fromarray(np.uint8(a))


def check(obs, q, step, radius, ids=1.0):
    grid = field(obs, q, radius, importance=ids)
    x, y = minimum(grid)
    changed = shift(q, x, y)
    base = obs.compare(q)
    after = obs.compare(changed)
    if abs(grid.min() - obs.loss(changed, ids)) > 1.0e-7:
        raise ValueError("Check predicted shift")
    return (
        dict(
            raw=base,
            best=after,
            dxy=[x, y],
            offset_mm=[x * step, y * step],
            edge=max(abs(x), abs(y)) == radius,
            start=float(grid[radius, radius]),
            loss=float(grid.min()),
        ),
        grid,
    )


def audit(f, out):
    step = f.meta["step"]
    poses = []
    rows = {}
    for k in f.order:
        data = f.images[k]
        seen = evidence(data)
        raw = evidence(data, "raw")
        y, x = np.nonzero(seen.positive)
        center = np.array([np.median(x), np.median(y)])
        photo = Image.fromarray(data["rgb"])
        overlay = np.array(photo, dtype=float) * 0.68
        possible = data["possible"].any(0)
        core = data["ids"] != 0
        impact = possible & raw.excluded
        conflict = core & raw.excluded
        for mask, c in [
            (raw.excluded, [240, 75, 60]),
            (raw.positive, [69, 187, 247]),
            (impact, [247, 191, 0]),
            (conflict, [245, 24, 213]),
        ]:
            overlay[mask] = overlay[mask] * 0.29 + np.array(c) * 0.71
        truth = evidence(data, "known")
        p, t, ids = f.arch("contour3")
        q = f.project("individual", k).labels(p, t, ids)
        rec = truth.compare(q)
        stats = dict(
            conflict=int(conflict.sum()),
            possible=int(impact.sum()),
            excluded=int(raw.excluded.sum()),
            remaining=int(seen.excluded.sum()),
            control=rec,
        )
        rows[k] = stats
        checked = np.array(photo, dtype=float) * 0.68
        checked[seen.positive] = [69, 187, 247]
        checked[seen.excluded] = [240, 75, 60]
        poses.append(
            [
                (patch(photo, center), k),
                (
                    patch(Image.fromarray(np.uint8(overlay)), center),
                    f'Excluded inside proposals   {stats["possible"]} px',
                ),
                (
                    patch(Image.fromarray(np.uint8(checked)), center),
                    f'Remaining excluded   {stats["remaining"]} px',
                ),
            ]
        )
    panel(
        ["Photograph", "Original two readings", "After agreement check"],
        (410, 164),
        poses,
    ).save(out / "audit.jpg", quality=96, subsampling=0)
    return rows


def run(tag, source_name="fields1", radius=75):
    tick = monotonic()
    out = OUT / valid(tag)
    out.mkdir()
    f = source(source_name)
    audit_data = audit(f, out)
    grid = {}
    trials = {}
    for mode in ("known", "photo", "raw"):
        for mesh in ("contour3", "rimclean1"):
            p, t, ids = f.arch(mesh)
            for lens in MODELS:
                entry = mode + "_" + mesh + "_" + lens
                rows = {}
                pieces = []
                for k in f.order:
                    z = f.images[k]
                    rgb = (
                        z["rgb"]
                        if mode != "known"
                        else np.uint8(
                            np.clip(np.nan_to_num(z["known_normal"]) * 70 + 135, 0, 255)
                        )
                    )
                    obs = evidence(z, mode)
                    y, x = np.where(obs.positive)
                    center = np.array([np.median(x), np.median(y)])
                    frame = f.project(lens, k)
                    q = frame.labels(p, t, ids)
                    rec = {}
                    pair = []
                    for key, u in (("enamel", 0.0), ("labels", 1.0)):
                        r, g = check(obs, q, f.meta["step"], radius, u)
                        rec[key] = r
                        grid[entry + "_" + k + "_" + key] = g.astype("f")
                        pair.append(
                            (
                                patch(mark(rgb, obs, shift(q, *r["dxy"])), center),
                                "Offset   %.2f   %.2f mm" % tuple(r["offset_mm"]),
                            )
                        )
                    rows[k] = rec
                    pieces.append([(patch(mark(rgb, obs, q), center), k), *pair])
                trials[entry] = rows
                vals = np.array([s["labels"]["offset_mm"] for s in rows.values()])
                avg = np.mean([s["labels"]["loss"] for s in rows.values()])
                print(entry, round(avg, 3), vals.round(2).tolist(), flush=True)
                if (
                    mode == "known"
                    and lens == "individual"
                    or mode == "photo"
                    and mesh == "contour3"
                    and lens in ("recorded", "cam_inspect1c7")
                ):
                    panel(
                        ["Projection", "2D material minimum", "2D labelled minimum"],
                        (350, 140),
                        pieces,
                    ).save(out / (entry + ".jpg"), quality=96, subsampling=0)
    np.savez_compressed(out / "grid.npz", **grid)
    seconds = round(monotonic() - tick, 2)
    write(
        out / "audit.json",
        dict(
            source=source_name,
            inputs=f.meta["seal"],
            audit=audit_data,
            results=trials,
            radius=radius,
            file=digest(out / "grid.npz"),
            seconds=seconds,
        ),
    )
    print(tag, seconds)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("--source-name", default="fields1")
    cli.add_argument("--radius", type=int, default=75)
    run(**vars(cli.parse_args()))
