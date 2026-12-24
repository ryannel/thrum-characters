"""Evaluate already-frozen actions in the two extra bearings of the same actor."""

import argparse
import time
import cv2
import numpy as np
from PIL import Image, ImageDraw

from cache100 import photo, proof, valid
from target import HOME, SUBJECT, digest, write
from details import window
from likeness import reload
from targets100 import camera, source
from harness.stage import rigid, apply
from harness.silhouette_motion import bone_frame, studio_edge, contour, excursion
from harness.performance import basis
from response100 import load_recipe, fitted_photo, project
from studio import save, board, raster

ANGLES = {"left45": ("smile", "sad"), "right": ("aa", "oo")}


def profile_band(p, pitch):
    # Nose tip + 10 mm to + 55 mm. Do not follow moving lips or use expressions
    # to select a band. The two captures share the original rest camera.
    tip = p[294, :2]
    box = np.r_[tip + [-80 / pitch, 10 / pitch], tip + [16 / pitch, 55 / pitch]]
    return box.round().astype(int).tolist()


def geometry(v, t, lens, box):
    x0, y0, x1, y1 = box
    xy = lens.project(v)
    xy[:, :2] -= [x0, y0]
    hit, _, _ = raster(xy, t, x1 - x0, y1 - y0)
    return contour((hit >= 0).astype(float), 0.5) + x0


def curve_picture(image, box, lines):
    x0, y0, x1, y1 = box
    a = max(x0, int(np.nanmin(lines) - 170))
    preview = Image.fromarray(image).crop((a, y0 - 20, x1, y1 + 20))
    draw = ImageDraw.Draw(preview)
    for xs, color in zip(lines, ("#fff4c9", "#00f9ff", "#ff687f")):
        draw.line(
            [(x - a, i + 20) for i, x in enumerate(xs) if np.isfinite(x)],
            fill=color,
            width=3,
        )
    return preview


def audit(label, master="fold9", level=2, thumb=510):
    from perform import setup, change
    from inspect_master import evaluated

    start = time.monotonic()
    out, folder = HOME / valid(label), HOME / valid(master)
    if out == folder:
        raise ValueError("Keep the evaluations separate")
    out.mkdir(parents=True, exist_ok=True)
    recipes, args, raw, front = load_recipe(master)
    bank = basis(raw, front)[0]
    frames = reload(raw["v"] * 0.001, HOME / args["lens"])
    keys, _, _, _, _ = setup(folder, level)
    neutral, t, region = evaluated(1)
    high = neutral[t, 1].min(1) > 1290
    t, region = t[high], region[high]
    offset = np.array([0, float(raw["ground"]), 0])
    report = {}
    deltas = {
        key: np.asarray(keys["Detail " + key.title()].value)
        for actions in ANGLES.values()
        for key in actions
    }
    if any(deltas.values()):
        raise ValueError("Unexpected action at rest")
    # The original cage vertices are the first block in this Blender
    # subdivision. Sample those evaluated vertices after drivers and detail,
    # even when the bind and stock controls have changed since acquisition.
    n = len(raw["limit"])
    rest_surface = neutral[:n] + offset
    err = np.linalg.norm(rest_surface - raw["limit"], axis=1)
    if np.median(err) > 3.0 or np.percentile(err, 99.0) > 26.0:
        raise ValueError("Check evaluated point order against the material bank")
    for angle, actions in ANGLES.items():
        w = window(angle)
        cam = camera(frames[angle], w["box"], w["size"], raw["v"] * 0.001)
        p = cam.project(raw["limit"])
        head = p[raw["limit"][:, 1] >= raw["limit"][747, 1]]
        center = 0.5 * (head[:, :2].max(0) + head[:, :2].min(0))
        pitch = float((1 - p[294, 2] * cam.inverse) / cam.focal)
        span = 273.0
        size = (thumb, round(thumb * 1.08))
        ref = "c" + angle
        profile = angle == "right"
        if profile:
            rest = np.array(proof(ref))
            box = profile_band(p, pitch)
            edge = studio_edge(rest, box)
            original = geometry(neutral + offset, t, cam, box)
        else:
            rest, landmarks, _ = source(ref)
            anchors = cam.project(bank.sample(rest_surface))[:, :2]
        rows = []
        if tuple(rest.shape[1::-1]) != tuple(w["size"]):
            raise ValueError("Frame size changed")
        for action in ("rest", *actions):
            observed = ref if action == "rest" else "test" + action
            obs = proof(observed)
            M = np.eye(2, 3)
            row = dict(
                reference=ref,
                source=observed,
                angle=angle,
                pitch=pitch,
                ref_sha=digest(photo(ref)),
                sha=digest(photo(observed)),
            )
            if action == "rest":
                classic = result = neutral + offset
            else:
                weights = recipes["actions"][action]["controls"]
                control = {
                    k: v for k, v in weights.items() if not k.startswith("Detail ")
                }
                classic = change(keys, control) + offset
                result = change(keys, weights) + offset
                if profile:
                    M, row["registration"] = bone_frame(
                        rest, np.array(obs), p[133], p[294], pitch
                    )
                    warped = cv2.warpAffine(np.array(obs), M, tuple(cam.size))
                    altered = studio_edge(warped, box)
                    simple = geometry(classic, t, cam, box)
                    fitted = geometry(result, t, cam, box)
                    for k, trial in (("controls", simple), ("corrected", fitted)):
                        row[k] = excursion(edge, altered, original, trial, pitch)
                    # Compare displacement, so both reconstructions start at
                    # the observed rest silhouette. This is not absolute fit.
                    preview = curve_picture(
                        warped,
                        box,
                        (altered, edge + fitted - original, edge + simple - original),
                    )
                    save(preview, out / f"{action}_outline.png")
                    np.savez_compressed(
                        out / f"{action}.npz",
                        box=box,
                        rest=edge,
                        observed=altered,
                        neutral=original,
                        controls=simple,
                        corrected=fitted,
                    )
                else:
                    moving, marks, _ = source(observed)
                    M, row["registration"] = rigid(rest, moving, landmarks, marks)
                    target = bank.target((apply(M, marks) - landmarks) * pitch)
                    row["still"] = bank.error(-target)
                    for k, trial in (("controls", classic), ("corrected", result)):
                        actual = cam.project(bank.sample(trial[:n]))[:, :2]
                        row[k] = bank.error((actual - anchors) * pitch - target)
                print(action, row["controls"], row["corrected"], flush=True)
                report[action] = row
            reference = fitted_photo(obs, M, center, pitch, span, size)
            panels = [
                project(x, t, region, cam, center, pitch, span, size, light=-34)
                for x in (classic, result)
            ]
            rows.append([reference, *panels])
        title = f"{SUBJECT.title}   /   " + ("Profile" if profile else "Three-quarter")
        save(
            board(rows, ["Reference", "Controls", "With corrections"], title),
            out / f"{angle}.jpg",
            2240,
        )
        save(
            board(
                [[r[0], r[2]] for r in rows[1:]],
                ["Additional angle", "Reopened rig"],
                title,
            ),
            out / f"{angle}_pairs.jpg",
            1800,
        )
    write(
        out / "validation.json",
        dict(
            actions=report,
            master=digest(folder / SUBJECT.blend),
            level=level,
            observation="evaluated material vertices",
            recipe=digest(folder / "recipes.json"),
            seconds=round(time.monotonic() - start, 3),
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--label", required=True)
    cli.add_argument("--master", default="fold9")
    cli.add_argument("--level", type=int, default=2)
    cli.add_argument("--thumb", type=int, default=510)
    audit(**vars(cli.parse_args()))
