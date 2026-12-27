"""Reinterpret measured upper windows as a row of shops with optional homes.

Never combine this operation with the evidence fit. New shop names, plans and
roofs are design choices. Preserve both the original and the adapted boxes.
"""

from pathlib import Path
from copy import deepcopy
import argparse
import math

from .addresses import read
from .credits import fields
from .fit import consistent
from .plan import plans
from .recipe import recipe
from ...receipts import atomic_write_json, sha256_file


def derive(source, seed):
    if (
        source.get("family") != "harbour"
        or source.get("issues") != []
        or not source.get("lots")
        or source.get("count") != len(source["lots"])
    ):
        raise ValueError("Resolve the frontage first")
    if type(seed) is not int:
        raise ValueError("Use an integer design seed")
    if not all(
        source.get(k)
        for k in ("openings", "source_sha256", "scan", "scale_basis", "length")
    ):
        raise ValueError("Keep the original image, scan, scale and window evidence")
    cuts = source.get("cuts", [])
    if (
        len(cuts) != source["count"] + 1
        or cuts[0] != 0
        or not math.isclose(cuts[-1], source["length"], abs_tol=0.001)
        or any(
            not math.isclose(b - a, lot["width"], abs_tol=0.001)
            for a, b, lot in zip(cuts, cuts[1:], source["lots"])
        )
    ):
        raise ValueError("The shop divisions must match the measured frontage")
    if any(
        item.get("state") not in {"observed", "inferred", "review"}
        or not isinstance(item.get("flags"), list)
        or not all(k in item for k in ("lot", "level", "bay", "box"))
        for item in source["openings"]
    ):
        raise ValueError("Every upper opening needs its address, box, state and flags")
    if any(v.get("attic") or v.get("dormers") for v in source["lots"]):
        raise ValueError("This conversion requires a row without attic openings")
    lots = [{k: v[k] for k in ("id", "width", "floors")} for v in source["lots"]]
    if abs(sum(p["width"] for p in lots) - source["length"]) > 0.0021:
        raise ValueError("The shop run must equal the measured frontage")
    count = len(lots)
    _, art = recipe(seed, count, count * 7.3, False)
    layout, offsets = consistent(
        dict(
            family="terrace",
            seed=seed,
            length=source["length"],
            count=count,
            lots=lots,
            **fields(source),
        )
    )
    layout.update(
        {
            k: source[k]
            for k in (
                "source_sha256",
                "scan",
                "scale_basis",
                "annotations_sha256",
                "cuts",
                "decisions",
            )
            if k in source
        }
    )
    layout["adaptation"] = (
        "Shopfronts, roofs, rear returns and room layouts are designed. Upper openings are adjusted to fit storeys."
    )
    # A rejected opening must never vanish in a conversion, nor an inferred
    # one silently gain confidence. Join by address, level and ordinal.
    known = {(p["lot"], p["level"], p["bay"]): deepcopy(p) for p in source["openings"]}
    if len(known) != len(source["openings"]):
        raise ValueError("Duplicate window slot")
    result = []
    for entry in offsets:
        key = entry["lot"], entry["floor"], entry["column"]
        item = known.pop(key, None)
        if item is None or item["box"] != entry["source"]:
            raise ValueError(f"Check measurements for {key}")
        item.update(
            before_shop_fit=entry["source"],
            box=entry["fitted"],
            change_m=entry["max_delta_m"],
        )
        if entry["review"]:
            if item["state"] == "observed":
                item["state"] = "review"
            item["flags"].append("shop fit over 30 cm")
        result.append(item)
    if known:
        raise ValueError("Unaccounted upper openings")
    layout["openings"] = result
    candidates = []
    for p in plans(layout, art):
        if p.w >= 6.7:
            candidates.append(p.id)
    plans(layout, art, candidates)
    return (
        layout,
        art,
        dict(
            changes=offsets,
            largest_m=max(p["max_delta_m"] for p in offsets),
            review=sum(p["review"] for p in offsets),
            can_furnish=candidates,
        ),
    )


def prepare(layout, seed, directory):
    measured, style, review = derive(read(layout), seed)
    review["original"] = measured["parent_layout_sha256"] = sha256_file(layout)
    items = {"layout": measured, "style": style, "changes": review}
    for key, item in items.items():
        path = directory / (key + ".json")
        if path.exists() and read(path) != item:
            raise FileExistsError(f"Preserve edited {path}. Choose a new edition.")
    for key, item in items.items():
        atomic_write_json(directory / (key + ".json"), item)
    print(
        f"Shop study {directory}", {k: v for k, v in review.items() if k != "changes"}
    )
    return review


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("layout", type=Path)
    cli.add_argument("directory", type=Path)
    cli.add_argument("--seed", type=int, default=17)
    prepare(**vars(cli.parse_args()))
