"""Visual line-of-sight test on closed expressions after reloading each master.

The same reference camera is used for every revision. Other pitches and yaws
are independent tests with no photo. Keep the closure and BVH checks separate.
"""

import argparse
from time import monotonic
from scipy.spatial.transform import Rotation
from PIL import Image, ImageDraw
import numpy as np
from cache100 import verify, proof
from target import HOME, read, SUBJECT
from correspond import BASE, valid, write, signature, ORDER
from harness.stage import Lens
from inspection.seal_visibility import PARTS, measure
from inspection.projection import draw
from inspection.plane import Plane
from registered import performance, recorded
from outline_run import calibration
from mouth import material_rows, label_mesh
from ray_tracks import reference
from ray_plot import label, BG, MINT, AMBER, INK, MUTED, VIEWS

PROBES = {
    "under-left": (-35, -31),
    "above-left": (-26, 22),
    "high": (0, 37),
    "above-right": (37, 13),
    "under-right": (50, -28),
}
CLOSED = ("rest", "blink", "sad", "seal")
TINT = np.uint8([MINT, MINT, (232, 134, 153), (158, 184, 245)])


def cameras(site, review, step, mode):
    size = tuple(map(int, np.rint([84.0 / step, 32.0 / step])))
    planes = {}
    for name in ORDER:
        c = review[name]
        xy = c.project(site)[:2]
        planes[name] = c, Plane(xy, 1.0 / c.focal, size, step)
    if mode:
        for name, (yaw, pitch) in PROBES.items():
            R = Rotation.from_euler("YX", [yaw, -pitch], degrees=True).as_matrix().T
            c = Lens(
                np.array(size), R, site, 1.0 / step, (np.array(size) - 1.0) * 0.5, 0.0
            )
            planes[name] = c, Plane(c.center, step, size, step)
    return planes


def paint(im, lining):
    shade = im.normal @ np.array([0.13, 0.31, 0.78])
    pixels = np.repeat(
        np.clip(96.0 + 108.0 * shade, 1.0, 254.0).astype("B")[..., None], 3, 2
    )
    pixels[im.hit < 0] = BG
    pixels[lining] = AMBER
    active = im.part >= 5
    pixels[active] = TINT[im.part[active] - 5]
    return Image.fromarray(pixels)


def tile(rows, layout, photos):
    width = 280
    height = 111
    h = height + 32
    left = 156
    img = Image.new(
        "RGB",
        (
            left + (width + 4) * len(layout),
            75 + h * len(rows) + int(photos) * (height + 6),
        ),
        BG,
    )
    b = ImageDraw.Draw(img)
    label(b, (12, 6), "Lip seal    /    projected area in mm²", 22, INK, True)
    label(b, (512, 9), "Teeth", 18, MINT)
    label(b, (610, 9), "Gum", 18, tuple(TINT[3].tolist()))
    label(b, (686, 9), "Tongue", 18, tuple(TINT[2].tolist()))
    label(b, (793, 9), "Lining estimate", 18, AMBER)
    label(b, (1064, 9), "Areas below omit the lining estimate", 17, MUTED)
    for i, (name, (_, plane)) in enumerate(layout.items()):
        x = left + (width + 4) * i
        label(
            b,
            (x + 4, 42),
            VIEWS.get(name, name.replace("-", " ").title()),
            18,
            INK,
            True,
        )
        y = 70
        if photos:
            if i == 0:
                label(b, (10, y + height // 2 - 10), "Rest photo", 18, MUTED)
            crop = plane.photo(np.asarray(proof(reference(name))), np.eye(2, 3))
            img.paste(
                Image.fromarray(crop).resize((width, height), Image.Resampling.LANCZOS),
                (x, y),
            )
            y += height + 6
        for key, act, views in rows:
            if i == 0:
                label(b, (8, y + 30), key, 18, INK, True)
                label(b, (8, y + 53), act, 16, MUTED)
            pic, r = views[name]
            img.paste(pic.resize((width, height), Image.Resampling.LANCZOS), (x, y))
            v = r["areas"]
            vals = [v[k]["area"] for k in ["enamel", "gum", "tongue"]]
            label(
                b,
                (x + 7, y + height + 3),
                "   /   ".join("%.2f" % v for v in vals),
                16,
                INK if sum(vals) > 0 else MUTED,
            )
            y += h
    return img


def run(tag, masters, level=2, step=0.1, all_states=False, stress=False, gate=False):
    t = monotonic()
    out = BASE / valid(tag)
    out.mkdir()
    _, d, _ = recorded("angles")
    site = d["limit"][[474, 493]].mean(0)
    info, cal = calibration("origin2")
    planes = cameras(site, cal["individual"], step, stress)
    entries = []
    report = {}
    for key in masters:
        actions = read(HOME / valid(key) / "recipes.json")["actions"]
        if all_states and {k for k, v in actions.items() if v["sealed"]} != set(
            CLOSED[1:]
        ):
            raise ValueError("Check closed expression set")
        poses = performance(key, CLOSED[1:] if all_states else ["smile"], level)
        for j, (act, pose) in enumerate(poses):
            if not j:
                band = material_rows(pose)
                report[key] = dict(asset=pose.sha, states={})
            for name, v in ([("rest", pose.neutral)] if not j else []) + (
                [(act, pose.action)] if all_states else []
            ):
                views = {}
                for k, (cam, plane) in planes.items():
                    im = draw(cam, plane, v, pose.tri, pose.part)
                    lining = label_mesh(im, pose.tri, band) == 4
                    r = measure(im.part, step, lining)
                    views[k] = (paint(im, lining), r)
                report[key]["states"][name] = {k: s for k, (_, s) in views.items()}
                entries.append((key, name, views))
                print(
                    key,
                    name,
                    [s["areas"]["oral"]["area"] for _, s in views.values()],
                    flush=True,
                )
    for photos in ([True, False] if stress else [True]):
        layout = {k: r for k, r in planes.items() if (k in ORDER) == photos}
        tile(entries, layout, photos).save(
            out / ("comparison.png" if photos else "independent.png")
        )
    fail = [
        (key, a, k)
        for key, z in report.items()
        for a, test in z["states"].items()
        for k, r in test.items()
        if r["state"] != "occluded"
    ]
    write(
        out / "seal.json",
        dict(
            level=level,
            step=step,
            seconds=round(monotonic() - t, 3),
            calibration=signature(info["calibration"]),
            origin=site.tolist(),
            extra=PROBES if stress else {},
            photos={k: verify(reference(k))["sha"] for k in ORDER},
            results=report,
            failures=fail,
        ),
    )
    print(tag, "visible", len(fail), "seconds", round(monotonic() - t, 2))
    if gate and fail:
        raise SystemExit(2)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("masters", nargs="+")
    cli.add_argument("--level", type=int, choices=[0, 1, 2], default=2)
    cli.add_argument("--step", type=float, default=0.1)
    for arg in ("all-states", "stress", "gate"):
        cli.add_argument("--" + arg, action="store_true")
    run(**vars(cli.parse_args()))
