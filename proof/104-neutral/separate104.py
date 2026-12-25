"""Audit one crossed camera/shape test as an immutable viewer comparison."""

from time import monotonic
import argparse
from PIL import Image
from neutral104 import read, OUT, IMAGES, valid, checksum
from inspection.records import Record, signature
from smile104 import panel


def open_result(source, angle):
    folder = OUT / valid(angle)
    path = OUT / valid(source) / "prediction.json"
    rec = read(folder / "receipt.json")
    book = read(path)
    if (
        checksum(path) != rec["source"]
        or len(rec["names"]) != 4
        or any(
            checksum(folder / (stem + ".jpg")) != sha
            for stem, sha in rec["files"].items()
        )
    ):
        raise ValueError("Check replay")
    prev, cam, body, new = rec["names"]
    if (
        prev != "recorded"
        or cam not in ("cam_" + new, "topcam_" + new)
        or body != cam.replace("cam", "form", 1)
    ):
        raise ValueError("Unexpected crossing")
    views = book["results"]
    if (
        views[cam]["source"]["lens"] != views[body]["source"]["body"]
        or views[cam]["source"]["lens"]["placed"] != views[new]["source"]
        or views[cam]["source"]["body"] != views[body]["source"]["lens"]
        or views[cam]["source"]["body"] != views[prev]["source"]
    ):
        raise ValueError("Crossed trial mismatch")
    return book, rec, folder


def measure(rec, case, obs, name):
    for group, d in obs["mouth"][name].items():
        for key in ("enamel", "same"):
            if d[key] is None:
                rec.add(case, group, key, "insufficient", "%", coverage=0.0)
            else:
                rec.add(
                    case,
                    group,
                    key,
                    "measured",
                    "%",
                    error=100.0 * (1.0 - d[key]),
                    tolerance=1.0,
                    positive_px=d["coverage"] if key == "enamel" else d["marked"],
                )
        rec.add(
            case,
            group,
            "cavity",
            "measured",
            "px²",
            error=d["conflict"],
            tolerance=20.0,
        )


def render(plates, i, names, group, items, view, indices):
    def tile(asset, size, slot):
        x = 8 + slot * (size[0] + 6)
        y = 46 + i * (size[1] + 36)
        return plates[asset].crop((x, y, x + size[0], y + size[1]))

    def statistic(slot, key):
        if not slot:
            return (
                view
                + "   /   "
                + ("upper enamel" if key == "enamel" else "assigned tooth")
            )
        score = items[names[slot - 1]]["mouth"][view]["visible"][key]
        return "Unmeasured" if score is None else f"Overlap  {score*100:.1f}%"

    w, h = 356, 237
    rows = [
        [(tile(asset, sz, j), statistic(j, key)) for j in indices]
        for asset, sz, key in [
            ("lips", (396, 264), "enamel"),
            ("ids", (450, 300), "same"),
        ]
    ]
    headers = [["Reference", *group][j] for j in indices]
    return panel(headers, (w, h), rows)


def run(tag, source, angle):
    start = monotonic()
    book, rec, folder = open_result(source, angle)
    names = rec["names"]
    items = book["results"]
    plates = {
        k: Image.open(folder / (k + ".jpg")).convert("RGB")
        for k in ("lips", "ids", "heads")
    }
    group = ["Previous", "Camera only", "Shape only", "Joint fit"]
    if len(set(rec["views"])) != len(rec["views"]):
        raise ValueError("Duplicate view")
    for pos, name in enumerate(names):
        out = IMAGES / valid(tag + str(pos))
        out.mkdir()
        entry = Record(
            book["inputs"]["actor"],
            name,
            signature(items[name]["source"]),
            "fit",
            "source",
            "neutral-projection-v1",
        )
        for i, k in enumerate(rec["views"]):
            stems = [k + "_" + s + ".jpg" for s in ("mouth", "cross", "heads")]
            case = entry.case(
                "smile",
                k,
                dict(
                    master=book["inputs"],
                    target=book["targets"][k],
                    light=rec["light"],
                    region=items[names[1]]["source"]["lens"]["alignment"]["region"],
                ),
                plate=stems[0],
                detail=stems[1],
                overlay=stems[2],
                detail_title="Both factors",
            )
            measure(entry, case, items[name], k)
            for path, which in ((stems[0], [0, pos + 1]), (stems[1], [0, 2, 3, 4])):
                render(plates, i, names, group, items, k, which).save(
                    out / path, quality=96, subsampling=0
                )
            w, h = 370, 437
            y = 46 + i * (h + 36)

            def head(j):
                x = 8 + j * (w + 6)
                return plates["heads"].crop((x, y, x + w, y + h)), k

            panel(
                ["Reference", group[pos]], (w, h), [[head(j) for j in [0, pos + 1]]]
            ).save(out / stems[2], quality=96, subsampling=0)
        entry.save(
            out,
            group=group[pos],
            model=items[name]["source"],
            source=rec["source"],
            note="Upper enamel masks and crown IDs are provisional. Lower errors are better.",
        )
    print(tag, round(monotonic() - start, 2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("source")
    cli.add_argument("angle")
    run(**vars(cli.parse_args()))
