"""Audit measured actions against the reopened mesh. No inferred audio."""

import argparse
import time
import numpy as np
from PIL import Image
import cv2
from cache100 import proof, valid
from targets100 import load
from target import HOME, SUBJECT, write, digest, read
from harness.performance import basis, solve
from studio import save, board, raster, image, surface_normals, unit, interp

POSES = ("smile", "sad", "aa", "oo", "seal", "blink")
PALETTE = np.array(
    [
        [0.805, 0.802, 0.785],
        [0.86, 0.85, 0.82],
        [0.28, 0.30, 0.31],
        [0.045, 0.047, 0.05],
        [0.91, 0.89, 0.83],
        [0.48, 0.43, 0.42],
        [0.53, 0.49, 0.45],
    ],
    "f",
)


def crop(xy, center, pitch, span, size):
    return (xy - center) * (pitch * size[1] / span) + (np.array(size) - 1) * 0.5


def fitted_photo(im, mat, center, pitch, span, size):
    affine = mat.copy() * pitch * size[1] / span
    affine[:, 2] = crop(mat[:, 2], center, pitch, span, size)
    return Image.fromarray(
        cv2.warpAffine(np.array(im), affine, tuple(size), flags=cv2.INTER_CUBIC)
    )


def project(v, t, r, cam, center, pitch, span, size, light=43):
    ix = np.unique(t)
    tri = np.searchsorted(ix, t)
    p = cam.project(v[ix])
    p[:, :2] = crop(p[:, :2], center, pitch, span, size)
    hit, bar, z = raster(p, tri, *size)
    n = surface_normals((v[ix] @ cam.R.T).astype("f"), tri)
    normal = unit(interp(n, tri, hit, bar)).astype("f")
    normal[hit < 0] = 0
    return image(
        (hit, bar, z, normal, size[1] / span), light=light, base=PALETTE[r[hit]]
    )


def fit(
    label, src, regular=2.0, pairs=3.0, huber=2.0, restrain=True, bite=None, limit=1.0
):
    cfg = locals().copy()
    tick = time.monotonic()
    out = HOME / valid(label)
    args, data, cam = load(src)
    system = basis(data, cam)
    recipes = {}
    controls = read(HOME / valid(bite) / "master.json")["bite"] if bite else None
    if controls and controls["parent"] != args["file"]:
        raise ValueError("Dental mismatch")
    for name in POSES:
        obs = args["actions"][name]
        change = np.array(obs["change"])
        prior = np.array(obs["prior"])
        guide = None
        if controls:
            guide = dict(controls["controls"].get(name, {}))
            guide["blink"] = name == "blink"
            guide["maxima"] = {
                k: limit
                for k in (
                    "mouthSmile",
                    "mouthDimple",
                    "mouthStretch",
                    "mouthUpperUp",
                    "mouthLowerDown",
                )
            }
        recipes[name] = solve(
            data, cam, system, change, prior, regular, pairs, huber, restrain, guide
        )
    write(
        out / "recipes.json",
        dict(
            options=cfg,
            basis=args["basis"],
            master=bite or args["master"],
            actions=recipes,
            seconds=round(time.monotonic() - tick, 3),
        ),
    )
    for k, row in recipes.items():
        print(k, row["error"], flush=True)


def load_recipe(label):
    src = HOME / valid(label)
    recipes = read(src / "recipes.json")
    args, data, cam = load(recipes["options"]["src"])
    if args["basis"] != recipes["basis"]:
        raise ValueError("Inputs changed")
    return recipes, args, data, cam


def evidence(label, level, steps=1, master=None, thumb=450):
    from perform import setup, change, openings
    from inspect_master import render
    from interior import components

    start = time.monotonic()
    out = HOME / valid(label)
    recipes, args, raw, cam = load_recipe(label)
    src = HOME / valid(master or recipes["master"])
    keys, rig, v, t, r = setup(src, level)
    if thumb:
        from inspect_master import evaluated

        p, face, region = evaluated(1)
        high = p[face, 1].min(1) > 1290
        face, region = face[high], region[high]
    center = cam.project(raw["limit"][[133, 747]])[:, :2].mean(0) - [0, 101]
    pitch = raw["pitch"]
    size = (thumb, int(thumb * 1.14))
    span = 205.0
    rows = []
    report = {}
    if steps < 1 or thumb < 0:
        raise ValueError("Check motion sample count and preview size")
    for name in ("rest", *POSES):
        obs = args["actions"].get(name)
        weights = recipes["actions"][name]["controls"] if obs else {}
        metrics = []
        for factor in np.linspace(1 / steps, 1, steps) if weights else [1]:
            x = change(keys, {k: factor * a for k, a in weights.items()})
            contacts, pairs = components(x, t, r)
            frame = dict(factor=float(factor), contacts=contacts)
            if contacts:
                from interior import codes

                tags = codes(r)
                active = [
                    (i, j)
                    for i, j in pairs
                    if tags[i] != tags[j]
                    or tags[i] == "skin"
                    or (r[i] == r[j] and r[i] >= 4)
                ]
                zone = x[t[np.array(active)]].mean((1, 2))
                frame["extent"] = (
                    np.percentile(zone, [0, 100], axis=0).round(2).tolist()
                )
            metrics.append(frame)
        report[name] = dict(
            states=metrics,
            openings=openings(x, t, r, v),
            angle=round(float(rig.pose.bones["Jaw"].rotation_euler.x), 4),
        )
        print(
            name, [q["contacts"] for q in metrics], report[name]["openings"], flush=True
        )
        if not thumb:
            continue
        ref = proof(obs["key"] if obs else args["rest"])
        M = np.array(obs["warp"]) if obs else np.eye(2, 3)
        photo = fitted_photo(ref, M, center, pitch, span, size)
        live = project(
            x + [0, float(raw["ground"]), 0],
            face,
            region,
            cam,
            center,
            pitch,
            span,
            size,
        )
        other = render(
            x,
            face,
            region,
            focus=(0, 1570, 122),
            yaw=40,
            pitch=-4,
            span=span,
            size=size,
            light=-51,
        )
        rows.append([photo, live, other])
        save(
            board(
                rows[-1:],
                ["Target", "Solved", "Turned"],
                f"{SUBJECT.title}   /   {name}",
            ),
            out / f"{name}{level}.jpg",
            2280,
        )
    if thumb:
        save(
            board(
                rows,
                ["Target", "Solved", "Turned"],
                f"{SUBJECT.title}   /   Acting · {level}",
            ),
            out / f"compare{level}.jpg",
            1820,
        )
    write(
        out / f"evidence{level}.json",
        dict(
            actions=report,
            master=digest(src / SUBJECT.blend),
            basis=recipes["basis"],
            recipe=digest(out / "recipes.json"),
            seconds=round(time.monotonic() - start, 3),
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cmd = cli.add_subparsers(dest="action", required=True)
    job = cmd.add_parser("fit")
    job.add_argument("--label", required=True)
    job.add_argument("--src", default="response")
    job.add_argument("--bite")
    job.add_argument("--limit", type=float, default=1.0)
    job.add_argument("--regular", type=float, default=2.0)
    job.add_argument("--pairs", type=float, default=3.0)
    job.add_argument("--huber", type=float, default=2.0)
    job.add_argument("--free", dest="restrain", action="store_false")
    job = cmd.add_parser("review")
    job.add_argument("--label", required=True)
    job.add_argument("--level", type=int, default=2)
    job.add_argument("--steps", type=int, default=1)
    job.add_argument("--master")
    job.add_argument("--thumb", type=int, default=450)
    options = vars(cli.parse_args())
    (fit if options.pop("action") == "fit" else evidence)(**options)
