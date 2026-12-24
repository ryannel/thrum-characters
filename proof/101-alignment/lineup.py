"""Show the whole face in one locked camera per row, from reopened Blender masters."""

from pathlib import Path
import argparse
from time import monotonic
import numpy as np
from PIL import Image, ImageDraw
from registered import performance
from face_angles import observed, recorded
from inspection.plane import Plane
from inspection.records import checksum, signature
from inspection.projection import draw
from windows import source, frame
from plates import label, INK, BG, MUTED, MINT
from cache100 import valid, verify
from archive101 import CACHE
from target import write
from conform import LID, mirror


def run(
    tag,
    masters,
    states,
    titles=None,
    level=2,
    pixels=394,
    records="angles",
    light=-42,
    width=197.0,
):
    start = monotonic()
    out = CACHE / valid(tag)
    out.mkdir()
    specs, data, cams = recorded(records)
    limit = data["limit"]
    eye = np.array([limit[LID].mean(0), limit[mirror()[LID]].mean(0)]).mean(0)
    seam = limit[[474, 493]].mean(0)
    anchor = eye + [0.0, -13.0, -23.0]
    planes = {}
    cases = {}
    if not titles:
        titles = masters
    if len(masters) != len(titles):
        raise ValueError("Check titles")
    W = pixels
    H = round(1.165 * pixels)
    rows = []
    for q in states:
        k, b = q.split("/")
        row = observed(records, k, [b], check=False)[b]
        if verify(row["key"])["sha"] != row["sha"]:
            raise ValueError("Reference changed")
        cam = cams[b]
        pl = Plane(
            cam.project(anchor)[:2], row["pitch"], (W * 2, H * 2), width / (W * 2)
        )
        planes[q] = pl
        rows.append([source(row, pl)])
        cases[q] = dict(
            photo=row["sha"],
            warp=signature(row["warp"]),
            step=pl.step,
            center=pl.center.tolist(),
            pitch=float(row["pitch"]),
            rig={},
        )
    for m in masters:
        actions = list(dict.fromkeys([q.split("/")[0] for q in states]))
        for k, pose in performance(m, actions, level):
            for i, q in enumerate(states):
                a, b = q.split("/")
                if a != k:
                    continue
                rows[i].append(
                    frame(planes[q], cams[b], pose.action, pose.tri, pose.part, light)
                )
                cases[q]["rig"][m] = dict(
                    file=pose.sha, controls=signature(pose.recipe)
                )
    board = Image.new(
        "RGB", ((len(masters) + 1) * (W + 4) + 26, (H + 44) * len(states) + 93), BG
    )
    brush = ImageDraw.Draw(board)
    for i, name in enumerate(["Reference", *titles]):
        label(brush, (15 + i * (W + 4), 15), name, 22, INK, True)
    for j, (q, images) in enumerate(zip(states, rows, strict=True)):
        y = 60 + j * (H + 44)
        for i, im in enumerate(images):
            board.paste(
                im.resize((W, H), Image.Resampling.LANCZOS), (15 + (W + 4) * i, y)
            )
        label(brush, (15, y + H + 6), q.replace("/", "     /     "), 18, MINT, True)
    label(
        brush,
        (15, board.height - 32),
        "Nessa     ·     Registered cameras     /     Same light     /     Evaluated subdivision "
        + str(level),
        17,
        MUTED,
    )
    sheet = out / "lineup.jpg"
    board.save(sheet, quality=96, subsampling=0)
    write(
        out / "inputs.json",
        dict(
            masters=masters,
            cases=cases,
            level=level,
            light=light,
            checksum=checksum(sheet),
            seconds=round(monotonic() - start, 2),
        ),
    )
    print(tag, round(monotonic() - start, 2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("masters", nargs="+")
    cli.add_argument("--states", nargs="+", default=["smile/right45", "aa/front"])
    cli.add_argument("--titles", nargs="+")
    cli.add_argument("--level", type=int, default=2)
    cli.add_argument("--pixels", type=int, default=394)
    cli.add_argument("--width", type=float, default=197.0)
    cli.add_argument("--light", type=float, default=-42)
    run(**vars(cli.parse_args()))
