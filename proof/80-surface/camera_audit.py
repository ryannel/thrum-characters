"""Audit one ten-view capture per person before comparing two candidate meshes.

Read-only. Coordinates, masks and observations come from saved camera preparation.
Interior offsets are measured in the original frames. They never shift a reference.
"""

from argparse import ArgumentParser
import csv
from math import atan2, degrees, hypot
from pathlib import Path
import numpy as np

from assessment import read, require, sha, verify_mesh
from make_heads import CACHE_ROOT, ROOT, HERE, name


def facing(eye, front):
    """Report camera bearing relative to front. Yaw is unstable at the poles."""
    axis = np.asarray(front["R"]) @ np.asarray(eye["R"])[2]
    x, y, z = axis
    return degrees(atan2(x, z)), degrees(atan2(y, hypot(x, z)))


def measurement(data):
    require(data["total"] == data["background"] + data["foreground"], "Uncounted pixels")
    interior = data["interiorPixels"]
    require(data["foreground"] == data["boundary"] + interior, "Uncounted boundary")
    row = {k: data[k] for k in ("total", "background", "boundary", "interiorPixels", "common")}
    for role in ("depth", "normal"):
        valid = data[role + "Valid"]
        missing = data[role + "Unavailable"]
        require(valid + missing == interior and 0 <= data["common"] <= valid, "Invalid mask")
        row[role + "Missing"] = missing
        rim = data["rim"][role]
        row[role + "RimIoU"] = rim["iou"]
        row[role + "RimP95Px"] = rim["pixels"]["p95"]
    require(interior - row["depthMissing"] - row["normalMissing"] <= row["common"],
            "Common mask too small")
    for pair in ("colourDepth", "colourNormal", "depthNormal"):
        stats = data["interior"][pair]
        matches = stats["resolved"]
        require(matches["n"] + stats["unresolved"] == len(stats["tiles"]),
                "Interior registration tile missing")
        row[pair + "BoundaryTiles"] = stats["skippedAtEdge"]
        row[pair + "Unresolved"] = stats["unresolved"]
        row[pair + "Resolved"] = matches["n"]
        row[pair + "MedianPx"] = matches.get("median")
        row[pair + "P95Px"] = matches.get("p95")
    for scale in data["slope"]:
        prefix = "slope" + str(scale["radiusMm"]) + "mm"
        row[prefix + "MedianDeg"] = scale["degrees"]["median"]
        row[prefix + "P95Deg"] = scale["degrees"]["p95"]
    return row


def capture(person, seed, tag=None):
    root = CACHE_ROOT / "sheets" / person / f"{seed}-clean"
    source = read(root / "source.json")
    file = root / "native/registration.json"
    native = read(file)
    trace = read(root / "verified/capture-chain.json")
    require(source["registration"] == sha(file), "Changed registration")
    require(source["name"] == trace["name"] == person and int(source["seed"]) == seed,
            "Different subject or seed")
    require(source["review"] == trace["review"] == sha(root / "colour/review.json"),
            "Different approval")
    require(native["inputs"]["front"] == sha(ROOT / "sources" / person / "front.png"),
            "Different original portrait")
    require(source["sheet"] == trace["originals"]["sheet"] == native["inputs"]["sheet"]
            == sha(root / "colour/sheet.jpg"), "Different sheet")
    for channel in ("depth", "normal"):
        target = root / "fields" / channel
        request = read(target.with_name(channel + "-submission.json"))
        require(request["inputs"] == {"sheet.jpg": source["sheet"]}
                and request["approvedReview"] == source["review"], "Different map source")
        require(sha(target.with_suffix(".png")) == trace["originals"][channel]
                == native["inputs"][channel], "Different field")
    build = read(HERE / "recipe.json")
    order = build["ordering"]
    require(set(order) == set(native["views"]) == set(trace["cells"]) and len(order) == 10,
            "Incomplete sheet")
    packs = [native["views"][k]["pack"] for k in order]
    options = []
    if tag:
        stamp, _ = verify_mesh(root, root / f"{tag}-10/sculpt", person, seed, 10)
        paths = [root / (stamp["calibration"] + "-calibration.json")]
    else:
        paths = root.glob("optics-????????????????-calibration.json")
    for path in paths:
        obs = read(path)
        key = obs["source"]
        if (key["sheet"] == source["sheet"] and key["camera"] == native["calibration"]
                and key["fit"] == build["fit"] and key["packs"] == packs):
            options.append((sha(path), obs))
    require(len(options) == 1, "Missing or ambiguous source calibration")
    digest, optics = options[0]
    for view, data in native["views"].items():
        cell = trace["cells"][view]
        require(cell["displayMismatch"] == 0 and cell["source"] == data["pack"],
                "Different displayed pixels")
        camera = optics["cameras"][view]
        yaw, pitch = facing(camera, optics["cameras"]["front"])
        yield dict(person=person, view=view, sheet=source["sheet"], calibration=digest,
                   yawDeg=yaw, pitchDeg=pitch, pxPerMm=camera["scale"],
                   center=optics["range"][view]["center"], gain=optics["range"][view]["gain"],
                   offset=optics["range"][view].get("offset",0.),
                   **measurement(data))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("people", type=name, nargs="+")
    cli.add_argument("--seed", type=int, default=137)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--tag", type=name, help="Use the exact registration pinned to the named ten-view export")
    args = cli.parse_args()
    require(len(set(args.people)) == len(args.people), "Repeated subject")
    rows = [r for p in args.people for r in capture(p, args.seed, args.tag)]
    require(len({r["sheet"] for r in rows}) == len(args.people), "Repeated input")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print("Verified", len(rows), "registered views from", len(args.people), "sheets")

