"""Populate both sides of a high street. Keep cell addresses and relative transforms explicit."""

from pathlib import Path
import argparse
import os
from . import reuse
import json
from time import perf_counter
import numpy as np
from ...receipts import atomic_write_json, sha256_file
from .recipe import recipe
from .compile import compile_row
from .cell import batch, Buffer
from .package import merge
from .proxy import proxy, Atlas

RUN = 42.0
CROSS = 13.0
STEP = RUN + CROSS
WIDTH = 22.0


def connect(directory, runs):
    """Fill the spaces between the independently replaceable pavement kits."""
    b = Buffer()
    b.doc["materials"] = []
    pieces = {}

    def kit(name, color):
        pieces[name] = Atlas(np.zeros((1, 64, 3), np.uint8), None)
        b.doc["materials"].append(
            dict(
                name=name,
                pbrMetallicRoughness=dict(
                    baseColorFactor=[(c / 255) ** 2.2 for c in color] + [1.0],
                    roughnessFactor=0.84,
                    metallicFactor=0,
                ),
            )
        )

        def block(x1, x2, y1, y2, z1, z2):
            pieces[name].walls(x1, x2, y1, y2, z1, z2, (1, 1, 1))

        return block

    lane = kit("Asphalt", (94, 92, 91))
    sidewalk = kit("Kerb", (175, 164, 151))
    paint = kit("White lines", (210, 204, 182))
    iron = kit("Bollard", (54, 58, 56))
    start = 0.0
    intersections = [start]
    for run in runs:
        count = round(run / 4.2)
        for k in range(count):
            x = start + (k + 1.86 / 4.2) * run / count
            paint(x - 0.926, x + 0.926, -11.065, -10.935, -0.129, -0.115)
        start = round(start + run + CROSS, 3)
        intersections.append(start)
    for bx in intersections:
        a = bx - CROSS
        lane(a, bx, -42, 20, -0.26, -0.125)
        for left, right in ((a, a + 2.55), (bx - 2.55, bx)):
            for bottom, top in ((-3.3, 18.0), (-40.0, -18.7)):
                sidewalk(left, right, bottom, top, -0.125, 0.001)
            for x in (left + 0.4, right - 0.4):
                for y in (-2.85, -19.15):
                    iron(x - 0.067, x + 0.067, y - 0.067, y + 0.067, 0, 0.801)
                    paint(x - 0.071, x + 0.071, y - 0.071, y + 0.071, 0.678, 0.755)
        for k in range(8):
            x = a + 3.1 + k * 0.97
            for y in (-2.023, -19.977):
                paint(x - 0.248, x + 0.248, y - 1.11, y + 1.11, -0.132, -0.118)
        for k in range(5):
            for y in (0.924 + 4.2 * k, -22.924 - 4.2 * k):
                paint(
                    a + CROSS / 2 - 0.052,
                    a + CROSS / 2 + 0.052,
                    y - 0.859,
                    y + 0.859,
                    -0.131,
                    -0.118,
                )
    for m, (name, obj) in enumerate(pieces.items()):
        b.mesh(
            "Road." + name,
            m,
            dict(POSITION=np.array(obj.v), NORMAL=np.array(obj.n)),
            np.asarray(obj.f),
        )
    b.save(directory / "junctions.glb")


def layout(directory, blocks=5, seed=0, market=False):
    """Only write missing recipes. Replay respects later agent or artist edits."""
    if not 1 <= blocks <= 12:
        raise ValueError("This sample covers between one and twelve paired blocks")
    existing = directory / "layout.json"
    if existing.exists():
        layout = json.loads(existing.read_text())
        if (
            layout["seed"] != seed
            or layout["blocks"] != blocks
            or layout.get("market", False) != market
        ):
            raise ValueError(
                "Choose a new layout directory for a different seed or grid"
            )
        return layout
    cells = []
    for j in range(blocks):
        for side in range(2):
            cell = f"{'S' if side else 'N'}{1 + j:02}"
            folder = directory / cell
            if (folder / "layout.json").exists() or (folder / "style.json").exists():
                raise FileExistsError(
                    f"Partial layout at {folder}. Keep existing edits."
                )
            survey, art = recipe(seed=seed + j * 2 + side)
            if market:
                from .neighbourhood import curate

                curate(survey, art, j * 2 + side, seed)
            atomic_write_json(folder / "layout.json", survey)
            atomic_write_json(folder / "style.json", art)
            cells.append(
                dict(
                    id=cell,
                    pair=j,
                    opposite=bool(side),
                    x=j * STEP + RUN * side,
                    y=-side * WIDTH,
                )
            )
    plan = dict(
        blocks=blocks, seed=seed, cells=cells, run=RUN, width=WIDTH, spacing=STEP
    )
    if market:
        plan["market"] = True
    atomic_write_json(existing, plan)
    return plan


def lengths(plan):
    return plan.get("runs", [RUN] * plan["blocks"])


def check_grid(plan):
    """Reject altered transforms and missing or duplicate addresses before resolving paths."""
    if not 1 <= plan["blocks"] <= 12 or len(plan["cells"]) != 2 * plan["blocks"]:
        raise ValueError("Check number of paired blocks")
    runs = lengths(plan)
    if (
        plan["width"] != WIDTH
        or len(runs) != plan["blocks"]
        or any(type(r) not in (int, float) or not 14 <= r <= 72 for r in runs)
    ):
        raise ValueError("Unsupported block dimensions")
    if "runs" not in plan and (plan["run"], plan["spacing"]) != (RUN, STEP):
        raise ValueError("Unsupported grid dimensions")
    for n, cell in enumerate(plan["cells"]):
        j, side = divmod(n, 2)
        if cell != dict(
            id=f"{'S' if side else 'N'}{1 + j:02}",
            pair=j,
            opposite=bool(side),
            x=round(sum(runs[:j]) + j * CROSS + runs[j] * side, 3),
            y=-side * WIDTH,
        ):
            raise ValueError("Edited or missing cell address or transform")


def assemble(directory, layout, focus, locations=None):
    paths = []
    records = []
    for cell in layout["cells"]:
        folder = locations[cell["id"]] if locations else directory / cell["id"]
        file = "block" if cell["pair"] == focus else "far"
        path = folder / (file + ".glb")
        info = json.loads(path.with_suffix(".json").read_text())
        if sha256_file(path) != info["glb_sha256"]:
            raise ValueError(f"{path} differs from its manifest")
        paths.append((path, cell))
        records.append(dict(path=os.path.relpath(path, directory), detail=file, **cell))
    paths.append((directory / "junctions.glb", 0))
    key = "district" if focus is not None else "skyline"
    result = merge(paths, directory / (key + ".glb"))
    result.update(
        length=round(sum(lengths(layout)) + (layout["blocks"] - 1) * CROSS, 3),
        focus=focus,
        cells=records,
    )
    atomic_write_json(directory / (key + ".json"), result)
    return result


def populate(
    directory, blocks=5, seed=0, focus=None, market=False, *, previous=None, cache=None
):
    start = perf_counter()
    plan = layout(directory, blocks, seed, market)
    check_grid(plan)
    version = reuse.compiler()
    locations = {}
    focus = blocks // 2 if focus is None else focus
    if not 0 <= focus < blocks:
        raise ValueError("Focus is a zero-based block pair index")
    rows = []
    for cell in plan["cells"]:
        folder = directory / cell["id"]
        t = perf_counter()
        key = reuse.inputs(folder, version)
        origin = folder
        data = reuse.verify(folder, key)
        if not data and previous and cell["id"] in previous:
            other = previous[cell["id"]]
            data = reuse.verify(other, key)
            if data:
                origin = other
        if data:
            row, near, far = data
        else:
            row = compile_row(
                folder / "layout.json",
                folder / "style.json",
                folder,
                cache=cache or directory / "lots",
            )
            if abs(row["length"] - lengths(plan)[cell["pair"]]) > 0.0021:
                raise ValueError(f"{folder} no longer fills a street slot")
            near = batch(folder)
            far = proxy(folder)
            reuse.commit(folder, version)
        locations[cell["id"]] = origin
        record = dict(
            id=cell["id"],
            compiler_s=0 if data else row["seconds"],
            reused=bool(data),
            shells=sum(lot["mode"] == "shell" for lot in row["lots"]),
            compiled=0
            if data
            else sum(
                not lot["cache_hit"] and lot["mode"] == "shell" for lot in row["lots"]
            ),
            payload_bytes=near["bytes"],
            proxy_bytes=far["bytes"],
            batches=near["primitives"],
            triangles=near["triangles"],
            proxy_triangles=far["triangles"],
            total_s=round(perf_counter() - t, 4),
        )
        rows.append(record)
        print("CELL", record, flush=True)
        atomic_write_json(
            directory / "times.json",
            dict(cells=rows, elapsed_s=round(perf_counter() - start, 4)),
        )
    cell_time = perf_counter() - start
    connect(directory, lengths(plan))
    near = assemble(directory, plan, focus, locations)
    far = assemble(directory, plan, None, locations)
    report = dict(
        cells=rows,
        elapsed_s=round(perf_counter() - start, 4),
        cells_s=round(cell_time, 4),
        mixed_bytes=near["bytes"],
        distant_bytes=far["bytes"],
        compiled=sum(r["compiled"] for r in rows),
        reused=sum(r["reused"] for r in rows),
        total=sum(r["shells"] for r in rows),
    )
    atomic_write_json(directory / "times.json", report)
    print("DISTRICT", {k: v for k, v in report.items() if k != "cells"})
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--blocks", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--focus", type=int)
    p.add_argument(
        "--market",
        action="store_true",
        help="Include varied shops, furniture and trees",
    )
    populate(**vars(p.parse_args()))
