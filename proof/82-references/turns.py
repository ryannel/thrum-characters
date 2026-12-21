"""Check within-sheet identity across opposite views. Originals stay in their own grids."""

import argparse
import json
import numpy as np
from bank import BANK, REVIEW, updating
from likeness import face_data, region, ANGLES
from texture import sheet, rgb, correlation
from sets import DEVELOPMENT, TEST, reviewed, load
from sculpt.store import Cache, encode

OPPOSITE = {"L 45": "R 45", "R 45": "L 45"}
LABEL = {
    "contour": "Selected body",
    "head": "Hairless head",
    "fine": "One guide",
    "multi": "Eight guides",
}


def reflection(face, width):
    x, y = face["eyes"]
    a, b = face["axis"]
    return dict(face, eyes=[width - 1 - x, y], axis=[a, -b])


def observation(name, role):
    row, key = sheet(name, role)
    if row["name"] != name or row["role"] != role:
        raise ValueError("Wrong source")
    if role in ("head", "contour"):
        data = load(reviewed()[name]["report"])
        if key != data["keys"][role]:
            raise ValueError("Unexpected approved observation")
    patterns, frames, flips = {}, {}, {}
    for a in ANGLES:
        f, p = face_data(row, a)
        if p is None:
            raise ValueError(f"{name} {role} {a}: no reliable comparison")
        origin = row["frames"][a]
        frames[a] = dict(
            box=origin["box"],
            images={"colour": origin["images"]["colour"]},
            thumb=origin["thumb"],
            crop=origin["crop"],
            face={k: f[k] for k in ("eyes", "pupil", "axis", "mouth")},
            original=a,
            actor=name,
            source=key,
        )
        patterns[a] = p
        if a in OPPOSITE:
            im = rgb(origin)
            r = region(np.ascontiguousarray(im[:, ::-1]), reflection(f, im.shape[1]))
            if r is None:
                raise ValueError("Missing opposite sample")
            flips[a] = r
    return dict(
        source=key,
        frames=frames,
        patterns=patterns,
        flips=flips,
        kind=row["kind"],
        size=row["size"],
    )


def rank(name, query, bank):
    scores = {n: round(correlation(query, v), 4) for n, v in bank.items()}
    opponent = max((n for n in scores if n != name), key=scores.get)
    return dict(
        own=scores[name],
        closestAlternative=opponent,
        scores=scores,
        gap=round(scores[name] - scores[opponent], 4),
        available=len(bank) - 1,
    )


def compare(name, source, bank, mirror):
    matches = {}
    for angle in OPPOSITE if mirror else ANGLES:
        group = {
            n: b["flips"][OPPOSITE[angle]] if mirror else b["patterns"][angle]
            for n, b in bank.items()
        }
        matches[angle] = rank(name, source["patterns"][angle], group)
    return matches


def publish(name, role, source, bank, mirror):
    label = LABEL[role] if mirror else "Body to guide"
    check = role if mirror else "guide"
    table = compare(name, source, bank, mirror)
    frames = {"sample": {}, "match": {}, "peer": {}}
    for angle, score in table.items():
        opposite = OPPOSITE[angle] if mirror else angle
        frames["sample"][angle] = source["frames"][angle]
        for kind, n in [("match", name), ("peer", score["closestAlternative"])]:
            frames[kind][angle] = dict(bank[n]["frames"][opposite], reflected=mirror)
    cache = Cache(BANK, False)
    entries = {}
    # The comparison belongs to the query. Every frame identifies the actual
    # person, view and source record. No alternate is ever a production input.
    sources = {n: b["source"] for n, b in bank.items()}
    for group, items in frames.items():
        tag = f"turn-{check}-{group}"
        b = source if group == "sample" else bank[name]
        title = {"sample": "A", "match": "Same person", "peer": "Other person"}[group]
        row = dict(
            role=tag,
            name=name,
            kind=b["kind"],
            frames=items,
            views=list(items),
            size=b["size"],
            inputs=dict(query=source["source"], guides=sources),
            ranking=dict(check=check, side=group, scores=table),
        )
        key = cache.blob(encode(row), "json").split(".")[0]
        entries[tag] = dict(
            source=source["source"],
            title=f"{label} · {title}",
            key=key,
            views=list(items),
            kind=b["kind"],
        )
    with updating(REVIEW / "catalog.json") as index:
        if index[name][role]["key"] != source["source"] or any(
            index[n][role if mirror else "head"]["key"] != key
            for n, key in sources.items()
        ):
            raise ValueError("Changed comparison bank")
        index[name].update(entries)
    return dict(
        source=source["source"],
        keys={k: v["key"] for k, v in entries.items()},
        scores=table,
    )


def measure(controls=False):
    names = DEVELOPMENT + TEST
    banks = {
        role: {n: observation(n, role) for n in names} for role in ("head", "contour")
    }
    if controls:
        for role in ("fine", "multi"):
            banks[role] = {n: observation(n, role) for n in DEVELOPMENT}
    rows = {
        role: {n: publish(n, role, record, bank, True) for n, record in bank.items()}
        for role, bank in banks.items()
    }
    rows["guide"] = {
        n: publish(n, "contour", banks["contour"][n], banks["head"], False)
        for n in names
    }
    return rows


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--controls",
        action="store_true",
        help="Include the original one- and eight-tile experiments on the five.",
    )
    print(json.dumps(measure(cli.parse_args().controls), indent=2, allow_nan=False))
