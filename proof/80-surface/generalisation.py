"""Audit one common four-view method on multiple reviewed subjects, offline.

Re-read each viewer export. Separate pixels supplied by the fourth view from
those already explained, still missing, or replaced. Fitting never reads this file.
"""

import argparse
import os
from pathlib import Path
import sys
import json
import numpy as np
from record_pair import HERE, ROOT, digest, read
from study import key

ORDER = ("front", "left45", "above", "right45")


def groups(domain, first, last, start):
    """Disjoint cohorts, including all losses and previously visible replacements."""
    if not domain.shape == first.shape == last.shape or start <= 0:
        raise ValueError("Expected registered hit images and the prior face count")
    prior = first >= 0
    now = last >= 0
    old = now & (last < start)
    if np.any(old & (first != last)):
        raise ValueError("Prior face IDs changed during append")
    return dict(
        inherited=domain & old,
        replaced=domain & prior & (last >= start),
        gained=domain & ~prior & now,
        missing=domain & ~prior & ~now,
        lost=domain & prior & ~now,
    )


def orientation(first, camera):
    xyz = np.asarray(camera["R"])[2] @ np.asarray(first["R"]).T
    return dict(
        yaw=float(np.degrees(np.arctan2(xyz[0], xyz[2]))),
        pitch=float(np.degrees(np.arcsin(np.clip(xyz[1], -1.0, 1.0)))),
    )


def standard(row):
    return dict(
        domain=row["domain"],
        covered=row["covered"],
        missed=row["missed"]["pixels"],
        outside=row["spill"]["pixels"],
        coverage=row["coverage"],
        openArea=row["seams"].get("openArea"),
        seams=row["seams"]["regions"]["pixels"],
        abrupt=row.get("joins", {}).get("abrupt", {}).get("pixels"),
        creases=row["creases"]["regions"]["pixels"],
        depthMm=row["depth"],
        mapDeg=row["normal"],
        triangleDeg=row["surface"],
    )


def verify_chain(runs, digests, chain):
    """Each subject uses the same method for a given step, never a different plate."""
    pair, top, last = runs
    source = pair["source"]
    if not (
        chain["review"] == source["review"]
        and chain["originals"]["sheet"] == source["sheet"]
        and chain["name"] == source["name"]
        and chain["seed"] == source["seed"]
    ):
        raise ValueError("Capture and review differ")
    if len(chain["cells"]) != 10 or any(c["displayMismatch"] for c in chain["cells"].values()):
        raise ValueError("Source trace incomplete")
    for number, (run, method) in enumerate(zip(runs, digests, strict=True), 2):
        if run["source"] != source or run["method"] != method:
            raise ValueError("Capture or method changed")
        if tuple(run["review"]) != ORDER[:number]:
            raise ValueError("Views out of order")
        for view, item in run["review"].items():
            if item.get("source", item.get("trusted")) != chain["cells"][view]["source"]:
                raise ValueError("Reference changed")
            if item["camera"] != last["review"][view]["camera"]:
                raise ValueError("Projector changed")
        if number == 2:
            lock = run["frontLock"]
            if lock["continuous"]["intersections"] or any(
                lock[k]["coverageChanges"] or lock[k]["normalMismatch"] or lock[k]["hits"] <= 0
                for k in ("native", "includingMidpoints")
            ):
                raise ValueError("Pair damaged front")
            continue
        check = run["sequence"]
        ids = [pair["stamp"], *[p["sha256"][:16] for p in runs[: number - 2]]]
        if (
            check["prior"] != ids[-1]
            or check["stamp"] != ids[0]
            or check["key"] != run["sha256"][:16]
            or [r["export"] for r in run["before"]] != ids
            or check["lock"]["continuous"]["intersections"]
        ):
            raise ValueError("Broken history")
        for view in ORDER[: number - 1]:
            for k in ("native", "includingMidpoints"):
                lock = check["lock"][view][k]
                if not lock["hits"] or lock["differentFaces"] or lock["differentDepth"]:
                    raise ValueError("Changed prior projection")
    return source


def detail(mask, seen, dz, n, g, valid_z, valid_n):
    from depth.inspection import stats, components

    counted = mask & seen
    zd, nd = counted & valid_z, counted & valid_n
    return dict(
        pixels=int(mask.sum()),
        hit=int(counted.sum()),
        missingDepth=int((mask & ~valid_z).sum()),
        missingNormal=int((mask & ~valid_n).sum()),
        depthMm=stats(dz[zd]),
        mapDeg=stats(n[nd]),
        triangleDeg=stats(g[nd]),
        over6mm=components(zd & (np.abs(dz) > 6)),
        mapOver40=components(nd & (n > 40)),
        triangleOver40=components(nd & (g > 40)),
    )


def fourth(cache, runs):
    from depth.inspection import angle, components
    from inspect_pair import render, CODES
    from third import lens
    from locked import unpack

    parent, last = runs[-2:]
    key = ORDER[-1]
    obs = last["review"][key]
    name = parent["source"]["name"]
    base = last["sequence"]["base"]
    previous = read(cache / (base + "-card.json"))
    current = read(cache / (last["tag"] + "-card.json"))
    camera = lens(obs["camera"])
    first = lens(last["review"]["front"]["camera"])
    with np.load(cache / "native" / (key + ".npz")) as data:
        domain = data["domain"]
        nz = data["normalValid"]
        dz = data["valid"]
        target = (data["normal"].astype("f") - 127.5) / CODES
    with np.load(cache / name / (key + "-decoded.npz")) as data:
        if data["pack"] != obs["source"]:
            raise ValueError("Different depth input")
        z = data["raw"]

    def evaluate(card):
        h, d, pred, triangle = render(camera, first, domain.shape[::-1], *unpack(card), geom=True)
        return h, d - z, angle(pred, target), angle(triangle, target)

    before = evaluate(previous)
    after = evaluate(current)
    fields = groups(domain, before[0], after[0], previous["triangles"])
    numbers = {k: int(v.sum()) for k, v in fields.items()}
    delta = last["sequence"]["contribution"]
    if (
        numbers["gained"] != delta["newlyCovered"]
        or numbers["replaced"] + numbers["gained"] != delta["added"]
        or numbers["lost"] != delta["lost"]
        or numbers["lost"]
        or sum(numbers.values()) != obs["domain"]
        or numbers["missing"] != obs["missed"]["pixels"]
        or int((~domain & (after[0] >= 0)).sum()) != obs["spill"]["pixels"]
    ):
        raise ValueError("Re-render differs from viewer audit")
    data = {}
    for group, mask in fields.items():
        data[group] = dict(
            area=components(mask),
            before=detail(mask, before[0] >= 0, *before[1:], dz, nz),
            after=detail(mask, after[0] >= 0, *after[1:], dz, nz),
        )
    return data


def audit(name, seed, tags, live):
    os.environ["THRUM_OFFLINE"] = "1"
    sys.path.append(str(ROOT / ".cache/surface80/deps"))
    from atlas import location
    from stages import sequence

    cache = location(name, seed, "clean")
    os.environ["THRUM_MERGE_CACHE"] = str(cache)
    from publish_step import WEB

    if WEB.resolve() != (cache / "live").resolve():
        raise ValueError("Run each audit in a separate process")
    folder = HERE / "transfer" / name
    methods = [HERE / "transfer" / (tag + "-method.json") for tag in tags]
    digests = [digest(p) for p in methods]
    runs = [read(folder / ("clean-" + tag + "-run.json")) for tag in tags]
    chain = read(cache / "verified/capture-chain.json")
    source = verify_chain(runs, digests, chain)
    if source != read(cache / "source.json") or source["name"] != name or source["seed"] != seed:
        raise ValueError("Source changed")
    for run, tag in zip(runs, tags, strict=True):
        run["tag"] = tag
        card = read(cache / (tag + "-card.json"))
        if (
            digest(WEB / (card["key"] + ".bin")) != run["sha256"]
            or card["key"] != run["sha256"][:16]
        ):
            raise ValueError("Export signature differs")
    for parent, child in zip(tags[:-1], runs[1:], strict=True):
        if child["sequence"]["base"] != parent:
            raise ValueError("Unexpected parent name")
    pair, top, last = runs
    ids = [pair["stamp"], *[p["sha256"][:16] for p in runs]]
    if live:
        doc = read(WEB / "steps.json")
        active = sequence(doc["steps"], source["sheet"])
        if (
            doc["sheet"] != source["sheet"]
            or [card["key"] for card in active] != ids
            or [card["solver"] for card in active[1:]] != digests
        ):
            raise ValueError("Viewer and saved record disagree")
        for card in active:
            for view in ORDER:
                if (
                    card["cameras"][view] != last["review"][view]["camera"]
                    or view not in card["inspections"]
                ):
                    raise ValueError("Missing or stale viewer comparison")
    by_view = {}
    for view in ORDER:
        row = last["review"][view]
        by_view[view] = dict(
            orientation=orientation(last["review"]["front"]["camera"], row["camera"]),
            score=standard(row),
        )
    # The captured image is always used at its fixed native pixels. No local
    # registration is permitted between these comparisons.
    data = dict(
        subject=name,
        seed=seed,
        source=source["sheet"],
        steps=ids,
        methods=digests,
        final=by_view,
        beforeRight=[standard(s) for s in last["before"]],
        rightChange=fourth(cache, runs),
        conventions=dict(
            orientation="relative to front, degrees. Direction of the camera in the front frame",
            errors="absolute model-scale mm and angular degrees over valid hits",
            boxes="left, top, width, height, area in native pixels",
            seams="interior pixels with at least one uncovered subsample",
            openArea="square pixels of interior openings",
            thresholds="6 mm and 40 degrees are diagnostics. No pass inferred.",
        ),
    )
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", type=key)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument(
        "--tags", nargs=3, metavar=("PAIR", "CROWN", "RIGHT"), type=key, required=True
    )
    parser.add_argument(
        "--live", action="store_true", help="Require these exact four stages in the viewer"
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    data = audit(args.name, args.seed, args.tags, args.live)
    if args.out.exists() and read(args.out) != data:
        raise ValueError("Choose a fresh file for a different result")
    args.out.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    for name, row in data["final"].items():
        s = row["score"]
        print(
            data["subject"],
            name,
            round(row["orientation"]["yaw"], 2),
            round(row["orientation"]["pitch"], 2),
            "missing/outside",
            s["missed"],
            s["outside"],
            "p95 depth/map/mesh",
            *[round(s[k]["p95"], 2) for k in ("depthMm", "mapDeg", "triangleDeg")],
        )
    print("Right", {k: r["area"]["pixels"] for k, r in data["rightChange"].items()})


if __name__ == "__main__":
    main()
