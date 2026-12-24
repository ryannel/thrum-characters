"""Audit the acquisition manifest and review only the training images, offline."""

from collections import Counter
import numpy as np
from cache100 import RUNS, REVIEW, read, write, verify, folder
from take100 import observation, arrays
from field_review import cell, page
from rotation_set import name, HELD, STATES

REJECTED = (
    "facefv",
    "arcaa_high",
    "arcsmile_high",
    "arcblink_right45",
    "arcsquint_right45",
)


def review():
    out = REVIEW / "bearings"
    held = {name(k, HELD.get(k, "left45")) for k in STATES}
    files = sorted(
        p.parent.name
        for p in RUNS.glob("*/receipt.json")
        if read(p)["lease"] == "third"
    )
    if len(files) != 58 or not set(REJECTED).issubset(files):
        raise ValueError("Check third acquisition")
    seconds = Counter()
    records = {}
    rows = []
    for key in files:
        rec = verify(key)
        seconds["h3"] += rec["seconds"]
        records[key] = dict(
            photo=rec["sha"], excluded=key in REJECTED, reserved=key in held
        )
        if key in REJECTED:
            continue
        obs, regions = observation(key, "portrait")
        views = {}
        for task in ("normal", "pointmap"):
            meta = read(folder(key) / "portrait" / (task + ".json"))
            seconds[task] += meta["seconds"]
            records[key][task] = meta["data"]
            if key in held:
                continue
            with arrays(key, "portrait", task) as pack:
                if set(pack) != {task, task + "_flip"}:
                    raise ValueError("Missing second reading")
                for tag in (task, task + "_flip"):
                    v = pack[tag]
                    if v.shape != (1024, 768, 3) or not np.isfinite(v).all():
                        raise ValueError(tag)
                    views[tag] = cell(task, v)
        if views:
            rows.append((key, views))
    for j in range(0, len(rows), 9):
        page(rows[j : j + 9], "Performance fields", out / (f"sheet{j//9}.jpg"))
    timing = {k: round(v, 3) for k, v in seconds.items()}
    write(out / "acquisition.json", dict(files=records, seconds=timing))
    print(len(records), len(rows), timing)


if __name__ == "__main__":
    review()
