"""Publish furnished lots over the original material batches without repacking a row."""

from pathlib import Path
import json
import re
from time import perf_counter

from ...receipts import atomic_write_json
from .compile import compile_row
from .locks import compare
from .ranges import scan
from .apertures import audit as inspect_windows


def read(path):
    return json.loads(path.read_text())


def address_map(addresses, grid):
    visits = {}
    cells = {c["id"] for c in grid["cells"]}
    for address in addresses:
        cell, _, lot = address.partition("/")
        if (
            cell not in cells
            or not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_-]{0,18}", lot)
            or lot in visits.get(cell, ())
            or lot == "Road"
        ):
            raise ValueError(f"Use distinct existing shop addresses, got {address}")
        visits.setdefault(cell, []).append(lot)
    return visits


def prepare_row(base, lots, out):
    """Compile the selected interiors once and validate the removable index spans."""
    from .audit import audit

    start = perf_counter()
    base = base.resolve()
    out = out.resolve()
    row = read(base / "street.json")
    targets = {r["id"]: r for r in row["lots"] if r["mode"] == "shell"}
    if not lots or len(set(lots)) != len(lots) or set(lots) - targets.keys():
        raise ValueError(f"Visit needs existing shell addresses, got {lots}")
    cache = (base / targets[lots[0]]["path"]).resolve().parents[1]
    full = out / "full"
    mixed = compile_row(base / "layout.json", base / "style.json", full, lots, cache)
    entries = {}
    for a, b in zip(row["lots"], mixed["lots"], strict=True):
        if (
            a["id"] != b["id"]
            or a["offset"] != b["offset"]
            or (a["id"] not in lots and a["glb_sha256"] != b["glb_sha256"])
        ):
            raise ValueError(
                "Rebuild the base street first. Neighbouring lots changed."
            )
        if b["mode"] == "full":
            entries[b["id"]] = b
    stage = perf_counter()
    # Keep the original HTTP asset, including all the distant and near hashes.
    # A gesture changes at most two draw groups per affected material.
    slots = scan(base)
    atomic_write_json(out / "ranges.json", slots)
    ready = perf_counter()
    checked = out / "checks"
    static = compare(base / "street.glb", base / "block.glb", checked / "batch")
    openings = inspect_windows(base / "block.glb", checked / "windows.json")
    if not static["bit_exact"] or not openings["passed"]:
        raise ValueError(f"Exterior checks failed in {checked}")
    results = []
    reports = {}
    for lot in lots:
        target = targets[lot]
        old = (base / target["path"]).resolve()
        entry = entries[lot]
        unit = (full / entry["path"]).resolve()
        house = read(unit / "building.json")
        where = checked / lot
        cut = audit(unit, where)
        lock = compare(old / "building.glb", unit / "building.glb", where / "promotion")
        if not (cut["passed"] and lock["bit_exact"]):
            raise ValueError(f"Failed walk or geometry checks in {where}")
        info = dict(
            lot=lot,
            label=house["design"]["label"],
            via_shop_m=house.get("via_shop_m"),
            side_lobby_m=house.get("side_lobby_m"),
            w=house["design"]["width"],
            d=house["design"].get("depth", 11.8),
            wing=house["design"].get("wing", 3.9),
            offset=entry["offset"],
            levels=house["levels"],
            rooms=house["rooms"],
            stairs=house["stairs"],
            lights=house["lights"],
            hinges=len(house["doors"]),
            shell_triangles=target["triangles"],
            ranges=slots["slots"][lot],
        )
        reports[lot] = dict(
            data=info,
            source=target["glb_sha256"],
            house=entry["glb_sha256"],
            compiled=not entry["cache_hit"],
            seconds=entry["seconds"],
        )
        results.append((info, unit / "building.glb"))
    timing = dict(
        full_s=round(stage - start, 4),
        ranges_s=round(ready - stage, 4),
        verify_s=round(perf_counter() - ready, 4),
        seconds=round(perf_counter() - start, 4),
    )
    report = dict(lots=reports, block=slots["block"], **timing)
    atomic_write_json(out / "visits.json", report)
    print("VISIT", base.name, lots, timing, flush=True)
    return results


def prepare(base, lot, out):
    info, unit = prepare_row(base, [lot], out)[0]
    return info, base / "block.glb", unit


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("lot")
    parser.add_argument("out", type=Path)
    prepare(**vars(parser.parse_args()))
