"""Resolve a stable district address to local editable masters and world-space anchors."""

from collections import Counter
import json
import os
from pathlib import Path
import argparse
from .credits import fields
from .edit import inventory
from ...receipts import atomic_write_json, sha256_file


def read(path):
    return json.loads(path.read_text())


def support(layout, lot_id):
    """Retain the distinction between survey, fit and invention, without source paths."""
    result = dict(kind="recipe")
    if layout.get("calibration_sha256"):
        result = dict(
            kind="registered views",
            calibration=layout["calibration_sha256"],
            views=layout["views"],
        )
    elif layout.get("source_sha256"):
        result = dict(kind="elevation", image=layout["source_sha256"])
    if layout.get("annotations_sha256"):
        result["corrections"] = layout["annotations_sha256"]
    if "openings" in layout:
        result["upper_windows"] = dict(
            Counter(r["state"] for r in layout["openings"] if r["lot"] == lot_id)
        )
    if layout.get("adaptation"):
        result["adaptation"] = layout["adaptation"]
        result["original"] = layout["parent_layout_sha256"]
    if note := layout.get("decisions", {}).get(lot_id):
        result["review_note"] = note
    return {**result, **fields(layout)}


def relative(base, path):
    return os.path.relpath(path.resolve(), base.resolve())


def locate(base, folder, lot, verify):
    source = (folder / lot["path"]).resolve()
    data = read(source / "building.json")
    if (
        data["glb_sha256"] != lot["glb_sha256"]
        or data["mode"] != lot["mode"]
        or data["id"] != lot["id"]
    ):
        raise ValueError(f"Stale address in {folder}")
    files = {}
    for role, filename, digest in [
        ("master", "master.blend", data["blend_sha256"]),
        ("baseline", "building.glb", data["glb_sha256"]),
        ("manifest", "building.json", sha256_file(source / "building.json")),
    ]:
        path = source / filename
        if not path.is_file() or (verify and sha256_file(path) != digest):
            raise ValueError(f"Missing or edited {path}. Preserve the edited source.")
        files[role] = dict(path=relative(base, path), sha256=digest)
    return data, files


def index(directory, roads=None, visits=(), verify=False):
    """Local only. The runtime package never exposes master paths or private captures."""
    listing = inventory(directory)
    source = read(directory / "district.json")
    grid = read(directory / "layout.json")
    if roads and (
        roads["inputs"]["district"] != source["glb_sha256"] or not roads["passed"]
    ):
        raise ValueError("Check pedestrian evidence before attaching it")
    points = roads["nodes"] if roads else {}
    requested = set(visits)
    result = {}
    for cell, record in zip(grid["cells"], source["cells"], strict=True):
        if any(cell[k] != record[k] for k in cell):
            raise ValueError("Address transform changed")
        name = cell["id"]
        folder = (directory / record["path"]).resolve().parent
        row = read(folder / "street.json")
        here = directory / name
        if row["survey"] != sha256_file(here / "layout.json") or row[
            "art_direction"
        ] != sha256_file(here / "style.json"):
            raise ValueError(f"Rebuild {name} after changing its recipe")
        layout = read(here / "layout.json")
        if roads and roads["inputs"]["rows"][name] != row["glb_sha256"]:
            raise ValueError("Check current street geometry")
        direction = -1 if cell["opposite"] else 1
        for lot in row["lots"]:
            if lot["mode"] == "public":
                continue
            id_ = lot["id"]
            address = name + "/" + id_
            data, assets = locate(directory, folder, lot, verify)
            x = cell["x"] + direction * lot["offset"]

            def point(u, v):
                return [
                    round(x + direction * u, 4),
                    round(-cell["y"] - direction * v, 4),
                ]

            doors = {
                kind: points[address + "." + kind]["xz_m"]
                for kind in ("shop", "home")
                if address + "." + kind in points
            }
            result[address] = dict(
                **listing["lots"][address],
                family=row["family"],
                support=support(layout, id_),
                placement=dict(
                    origin_xz_m=point(0, 0), yaw_degrees=180 if direction < 0 else 0
                ),
                footprint_xz_m=[point(*p) for p in data["footprint"]],
                approach_xz_m=doors,
                levels_m=data["levels"],
                shell=assets,
                enterable=False,
            )
            if points.get(address + ".shop", {}).get("limit"):
                result[address]["approach_limit"] = points[address + ".shop"]["limit"]
            if address in requested:
                full = directory / "visits" / name / "full"
                mixed = read(full / "street.json")
                entry = next(
                    item
                    for item in mixed["lots"]
                    if item["id"] == id_ and item["mode"] == "full"
                )
                house, files = locate(directory, full, entry, verify)
                where = full.parent / "checks"
                if (full.parent / "visits.json").exists():
                    where = where / id_
                check = read(where / "audit.json")
                if (
                    not check["passed"]
                    or check["glb_sha256"] != entry["glb_sha256"]
                    or house["design"] != data["design"]
                    or entry["offset"] != lot["offset"]
                ):
                    raise ValueError("Stale interior or missing motion checks")
                rooms = []
                for room in house["rooms"]:
                    u, v, h = room["target"]
                    xx, zz = point(u, v)
                    rooms.append(
                        dict(
                            name=room["name"],
                            level=room["level"],
                            target_xyz_m=[xx, round(h, 4), zz],
                        )
                    )
                result[address].update(
                    enterable=True,
                    interior=files,
                    rooms=rooms,
                    hinges=len(house["doors"]),
                )
    if set(result) != set(listing["lots"]) or requested - set(result):
        raise ValueError("Check missing addresses")
    data = dict(
        base=listing["base"],
        axes="glTF metres. Y up. Rotate local coordinates before translating.",
        lots=result,
    )
    atomic_write_json(directory / "addresses.json", data)
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--enter", nargs="+", default=[])
    args = p.parse_args()
    road = args.directory / "pavement.json"
    print(
        len(
            index(
                args.directory,
                read(road) if road.exists() else None,
                args.enter,
                verify=True,
            )["lots"]
        ),
        "verified addresses",
    )
