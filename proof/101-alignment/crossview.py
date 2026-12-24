"""Audit angle consistency before interpreting a fine motion regression."""

import argparse
from time import monotonic
import numpy as np
from PIL import Image, ImageDraw
from target import read, write
from archive101 import CACHE
from fixtures import prepared, restore, DEV
from registered import pairs
from cache100 import valid
from face_angles import recorded
from conform import mirror, LID
from base import triangles
from inspection.coherence import Surface, scan
from inspection.regions import head_regions
from harness.material_relief import chart, pixel, SIZE, STEP
from plates import label, BG, MUTED, AMBER, INK


def skin(raw):
    v = raw["limit"]
    origin = v[[474, 493]].mean(0)
    eyes = np.array([v[ring].mean(0) for ring in [mirror()[LID], LID]])
    uv, w = chart(v, origin)
    tri = triangles(raw["q"])
    tri = tri[w[tri].min(1) > 0.55]
    points = np.c_[pixel(uv), v[:, 2]]
    surface = Surface.from_chart(v, tri, points, np.ones(SIZE[::-1], bool), STEP)
    regions = head_regions(surface.xyz, surface.valid, origin, eyes)
    return surface, regions, tri


def show(box, sheets, regions, region, results):
    zone = dict(regions.areas())[region]
    y, x = np.nonzero(zone)
    if not len(x):
        raise ValueError("Missing surface region")
    cx = int(0.5 * (x.min() + x.max()))
    cy = int(0.5 * (y.min() + y.max()))
    w = max(100, int(1.47 * np.ptp(x)), int(1.8 * np.ptp(y)))
    rect = (cx - w // 2, cy - w // 3, cx + w // 2, cy + w // 3)
    canvas = Image.new("RGB", (1378, 686), BG)
    d = ImageDraw.Draw(canvas)
    label(d, (12, 10), box + "   /   " + region, 22, INK, True)
    label(d, (750, 12), "Common rest chart     ·     no local alignment", 18, MUTED)
    for i, tag in enumerate(
        ["Rest", "Expression", "Normal at rest", "Normal in expression"]
    ):
        label(d, (12 + i * 340, 46), tag, 17, MUTED)
    for i, (tag, s) in enumerate(sheets.items()):
        z = s.signals(0.84)
        words = [
            *s.rgb,
            *[
                np.uint8(np.clip(131.0 + 615.0 * z[k][:, :, 1], 0, 255))
                for k in ("normal_rest", "normal_pose")
            ],
        ]
        for j, v in enumerate(words):
            p = np.asarray(Image.fromarray(v).convert("RGB")).copy()
            p[~s.valid] = (31, 43, 52)
            img = (
                Image.fromarray(p)
                .crop(rect)
                .resize((336, 224), Image.Resampling.LANCZOS)
            )
            top = 77 + i * 251
            canvas.paste(img, (12 + j * 340, top))
        label(d, (14, top + 225), tag, 16, MUTED)
    for i, k in enumerate(["photo_rest", "photo_pose", "normal_rest", "normal_pose"]):
        r = results[region]["signals"][k]
        x = 13 + 340 * i
        c = AMBER if r["status"] == "offset" else MUTED
        label(d, (x, 589), r["status"].capitalize(), 17, c, True)
        if "dx_mm" in r:
            label(
                d,
                (x, 616),
                "Offset test   %.1f, %.1f mm" % (r["dx_mm"], r["dy_mm"]),
                17,
                INK,
            )
            label(
                d,
                (x, 643),
                "Validation   %.2f   →   %.2f" % (r["test_before"], r["test_shifted"]),
                16,
                MUTED,
            )
    return canvas


def run(label, action, fixture=None, views=None, regions=("forehead.R", "outer_eye.R")):
    tick = monotonic()
    out = CACHE / valid(label)
    out.mkdir(exist_ok=False)
    if fixture:
        folder = CACHE / valid(fixture)
        info = read(folder / "input.json")
        actor = info["actor"]
        if actor not in DEV and not (folder / "frozen.json").is_file():
            raise ValueError("Check evaluation lock")
        raw = prepared(folder, info)
        names = views or ["front", "turn"]
        obs = [
            restore(raw, info["records"][k], info["records"][k]["series"][action])
            for k in names
        ]
    else:
        _, raw, _ = recorded("angles")
        names = views or ["front", "right45"]
        group = {p.bearing: p for p in pairs(action, angles=names, width=720)}
        obs = [group[k] for k in names]
        from target import SUBJECT

        actor = SUBJECT.home.name
    if len(set(names)) != 2 or len(names) != 2:
        raise ValueError("Supply a pair of views")
    surface, atlas, t = skin(raw)
    sheets = {p.bearing: surface.lift(p, raw["limit"], t) for p in obs}
    data = scan(*sheets.values(), atlas)
    for name in regions:
        fig = show(actor + "   /   " + action, sheets, atlas, name, data)
        fig.save(out / (name + ".jpg"), quality=96, subsampling=0)
        print(name, data[name]["state"], data[name]["signals"]["turn"], flush=True)
    stats = dict(
        seconds=round(monotonic() - tick, 2),
        actor=actor,
        action=action,
        views=names,
        sigma_mm=0.84,
        source=[(p.row["sha"], p.row["parent"]) for p in obs],
        regions=data,
    )
    write(out / "cross.json", stats)
    print(label, stats["seconds"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("label")
    cli.add_argument("action")
    cli.add_argument("--fixture")
    cli.add_argument("--views", nargs=2)
    cli.add_argument("--regions", nargs="+", default=["forehead.R", "outer_eye.R"])
    run(**vars(cli.parse_args()))
