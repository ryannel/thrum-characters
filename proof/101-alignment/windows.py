"""Evaluate the same fixed crop and physical scale at every stage."""

import argparse
import numpy as np
from PIL import Image, ImageDraw
from plates import label, BG, MUTED, clay
from cache100 import valid, proof
from archive101 import CACHE
from inspection.plane import Plane
from inspection.projection import draw
from registered import performance
from face_angles import observed, recorded

AREAS = {
    "forehead": (9, 0.0, -15.5, 112.0, 48.0),
    "right_eye": (33, -3.0, 2.0, 49.0, 32.0),
    "left_eye": (263, 3.0, 2.0, 49.0, 32.0),
    "right_fold": (61, -7.0, -6.0, 52.0, 52.0),
    "left_fold": (291, 7.0, -6.0, 52.0, 52.0),
    "mouth": (13, 0.0, 0.0, 86.0, 52.0),
}


def crop(row, region, pixels):
    mark, x, y, w, h = AREAS[region]
    center = np.asarray(row["neutral"])[mark] + np.array([x, y]) / row["pitch"]
    return Plane(center, row["pitch"], (pixels, round(pixels * h / w)), w / pixels)


def frame(plane, camera, p, t, part, light):
    proj = plane.clip(camera.project(p))
    a = proj[t, :2]
    selected = ((a.max(1) > -15.0) & (a.min(1) < np.array(plane.size) + 15.0)).all(1)
    ids, tri = np.unique(t[selected], return_inverse=True)
    view = draw(camera, plane, p[ids], tri.reshape(-1, 3), part[selected])
    return clay(view, plane.step, light)


def source(row, plane):
    return Image.fromarray(
        plane.photo(np.asarray(proof(row["key"])), np.array(row["warp"]))
    )


def sheet(name, head, rows, pixels):
    step = 4
    h = round(pixels * rows[0][1][0].height / rows[0][1][0].width)
    canvas = Image.new(
        "RGB", ((pixels + step) * len(head) + 16, (h + 33) * len(rows) + 52), BG
    )
    d = ImageDraw.Draw(canvas)
    for i, desc in enumerate(head):
        label(d, (10 + (pixels + step) * i, 9), desc, 20, bold=True)
    for j, (text, cells) in enumerate(rows):
        y = 41 + (h + 33) * j
        label(d, (11, y + 2), text, 15, MUTED)
        for i, col in enumerate(cells):
            canvas.paste(
                col.resize((pixels, h), Image.Resampling.LANCZOS),
                (9 + (pixels + step) * i, y + 24),
            )
    with (CACHE / (valid(name) + ".jpg")).open("xb") as f:
        canvas.save(f, "JPEG", quality=97, subsampling=0)


def run(
    label,
    stages,
    action="smile",
    region="right_eye",
    views=("front", "right45"),
    actors=None,
    level=3,
    pixels=394,
    light=-52.0,
    names=None,
):
    if names and len(names) != len(stages):
        raise ValueError("Check captions")
    rows = []
    if actors:
        from fixtures import reopen, command, pose, read, camera, DEV

        for actor in actors:
            folder = CACHE / valid(actor)
            manifests = [
                read(folder / (("input" if k == "stock" else k) + ".json"))
                for k in stages
            ]
            cfg = manifests[-1]
            if cfg["actor"] not in DEV and not (folder / "frozen.json").is_file():
                raise ValueError("Check transfer lock")
            for view in views:
                c = cfg["records"][view]
                row = c["series"][action]
                if row["rejected"]:
                    raise ValueError(row["rejected"])
                cam = camera(c)
                plane = crop(row, region, pixels * 2)
                cells = [source(row, plane)]
                for k, entry in zip(stages, manifests):
                    if entry["basis"] != cfg["basis"]:
                        raise ValueError("Different fitted subjects")
                    body, keys, rest, t, r = reopen(folder, k, entry, level)
                    p = pose(keys, command(entry, action, k))
                    part = np.array([1, 2, 3, 4, 5, 7, 8], dtype="u1")[r]
                    cells.append(frame(plane, cam, p, t, part, light))
                rows.append(
                    (
                        action.upper()
                        + "    /    "
                        + cfg["actor"]
                        + "    /    "
                        + view,
                        cells,
                    )
                )
    else:
        _, _, cams = recorded("angles")
        records = observed("angles", action, views)
        for k in stages:
            _, p = next(performance(k, [action], level))
            for i, view in enumerate(views):
                c = records[view]
                plane = crop(c, region, pixels * 2)
                if i >= len(rows):
                    rows.append(
                        (action.upper() + "    /    " + view, [source(c, plane)])
                    )
                rows[i][1].append(
                    frame(plane, cams[view], p.action, p.tri, p.part, light)
                )
    sheet(label, ["Reference", *(names or stages)], rows, pixels)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("label")
    cli.add_argument("stages", nargs="+", type=valid)
    cli.add_argument("--names", nargs="+")
    cli.add_argument("--actors", nargs="+")
    cli.add_argument("--views", nargs="+", default=["front", "right45"])
    cli.add_argument("--action", default="smile")
    cli.add_argument("--region", choices=AREAS, default="right_eye")
    cli.add_argument("--level", type=int, default=3)
    cli.add_argument("--pixels", type=int, default=394)
    cli.add_argument("--light", type=float, default=-52.0)
    run(**vars(cli.parse_args()))
