"""Local verification of fresh 768 px samples. Keep projections and photos separate."""

import sys
import numpy as np
from PIL import Image
from krea_review import report, distance, exposure, bank, digest, publish
from krea_trial import focus
from krea_camera import CAMERAS
from krea_cast_review import describe
from krea_consistency import silhouette, overlap
from krea_switch import ROOT, INPUT, FIRST
from krea_rawpod import roster, verify_plans


def get(n):
    return ROOT / (n + ".png")


def reception(n, record, *, directory=ROOT):
    p = directory / (n + ".png")
    history = bank.read(p.with_suffix(".history"))
    g = bank.read(p.with_suffix(".json"))
    if (
        history["prompt"][2] != g
        or not history["status"]["completed"]
        or p.with_suffix(".sent").read_text() != record["graph"]
        or digest(p) != p.with_suffix(".sha").read_text()
    ):
        raise ValueError("Check receipt " + n)
    events = history["status"]["messages"]
    secs = (events[-1][1]["timestamp"] - events[0][1]["timestamp"]) / 1000
    hits = [
        k
        for event, item in events
        if event == "execution_cached"
        for k in item["nodes"]
    ]
    if "sampler" in hits:
        raise ValueError("Final sample was cached " + n)
    return dict(
        **record,
        request=history["prompt"][1],
        photo=digest(p),
        seconds=secs,
        cachedEarly="early" in hits,
        samplerCached=False,
    )


def inspect(n, entry, cast):
    p = get(n)
    data = reception(n, entry)
    with Image.open(p) as src:
        pic = src.convert("RGB")
    if pic.size not in ((768, 960), (768, 1152)):
        raise ValueError(n)
    head = pic.height == 960
    camera = next(
        (v for v in sorted(CAMERAS, key=len, reverse=True) if n.endswith(v)), None
    )
    if entry["inputs"]:
        guide = next((i for i in entry["inputs"] if "guide.png" in i), None)
        if not guide:
            guide = next(i for i in entry["inputs"] if "start.png" in i).replace(
                "start.png", "guide.png"
            )
        with Image.open(INPUT / guide) as g:
            guide_mask = np.any(np.array(g) > 0, axis=2)
        data["iou"] = overlap(guide_mask, silhouette(pic))
        data["camera"] = camera
        if camera and not head:
            data["focus"] = focus(camera, pic.width)
    if camera not in (None, "front") and entry["inputs"]:
        data.update(size=list(pic.size))
        return data
    data.update(report(p, head))
    if not data["face"]:
        return data
    face = data["face"]
    x, y = face["eyes"]
    span = face["pupil"]
    if not any("slim" in i for i in entry["inputs"]):
        data["ciaraGap"] = distance(cast["concept"]["face"], face)
        data["castGap"] = distance(cast["frames"]["casto606"]["face"], face)
    if span >= 32 and min(x, y, pic.width - x, pic.height - y) > span:
        data["exposure"] = exposure(pic, list(map(round, [x, y, span])))
        data["side"] = data["exposure"]["side"]
    if head:
        describe(pic, data)
    return data


def rows(names):
    manifest = verify_plans(names)
    metrics = bank.read(FIRST / "series/casting.json")
    records = {}
    for n in names:
        row = inspect(n, manifest[n], metrics)
        print(
            n,
            row.get("ciaraGap"),
            row.get("castGap"),
            row.get("side"),
            row.get("iou"),
            (row.get("proportions") or {}).get("opening"),
            row["seconds"],
            "prefix hit" if row["cachedEarly"] else "",
            flush=True,
        )
        records[n] = row
    if len({s["request"] for s in records.values()}) != len(records):
        raise ValueError("Duplicated receipt")
    return records


def gallery(label, titles, records):
    items = {title: "raw-turn/" + name for title, name in titles.items()}
    return publish(label, items, {"raw-turn/" + n: records[n] for n in titles.values()})


if __name__ == "__main__":
    names = sys.argv[1:] or [n for n in roster() if (ROOT / (n + ".history")).exists()]
    records = rows(names)
    (ROOT / "recent.json").write_bytes(bank.encode(records))
