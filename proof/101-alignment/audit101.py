"""Audit only pinned digital fixtures. Keep reserved images out of review."""

from collections import Counter
import argparse
import numpy as np
from PIL import Image, ImageDraw
from cache100 import RUNS, ROOT, read, write, verify, folder, proof, valid
from take100 import observation, arrays
from field_review import cell
from studio import font
from capture101 import BLIND, SUBJECTS, ACTIONS, ANCHOR, ANGLES, BEARING, MOVEMENT


def held(k):
    return k.startswith(BLIND + "_") or k.endswith("_check")


def expected():
    bodies = {"motion_" + state + "_" + view for state in MOVEMENT for view in BEARING}
    bodies |= {
        "motion_strict_side",
        "motion_planted_front",
        "motion_planted_back",
        "motion_reverse_back",
    }
    return bodies | {
        key + "_" + action + "_" + view
        for key in SUBJECTS
        for action in (ANCHOR, *ACTIONS)
        for view in ANGLES
    }


def page(rows, path, kind):
    w = 112
    im = Image.new("RGB", (208 + w * 5, 50 + len(rows) * 160), (19, 26, 34))
    draw = ImageDraw.Draw(im)
    for i, k in enumerate(
        [kind.title(), "Photo", "Normal", "Mirror", "Range", "Mirror"]
    ):
        draw.text(
            (10 if not i else 208 + w * (i - 1), 12),
            k,
            font=font(17, True),
            fill=(234, 235, 232),
        )
    for j, (k, cells) in enumerate(rows):
        draw.text((10, 108 + j * 160), k, font=font(15), fill=(218, 223, 227))
        for i, pic in enumerate(cells):
            im.paste(pic, (208 + i * w, 50 + j * 160))
    with path.open("xb") as f:
        im.save(f, format="JPEG", quality=96, subsampling=0)


def review(label):
    files = {
        p.parent.name
        for p in RUNS.glob("*/receipt.json")
        if read(p)["lease"] == "fourth"
    }
    if files != expected():
        raise ValueError("Check capture list")
    out = ROOT / ".cache/review101" / valid(label)
    out.mkdir(exist_ok=False)
    seconds = Counter()
    records = {}
    rows = {"motion": [], "portrait": []}
    for key in sorted(files):
        rec = verify(key)
        model = read(folder(key) / "plan.json")["model"]
        seconds[model] += rec["seconds"]
        records[key] = dict(photo=rec["sha"], model=model, reserved=held(key))
        kind = "motion" if key.startswith("motion_") else "portrait"
        obs, regions = observation(key, kind)
        images = []
        if not held(key):
            images.append(proof(key).resize((108, 144), Image.Resampling.LANCZOS))
        for task in (["pose"] if kind == "motion" else []) + ["normal", "pointmap"]:
            meta = read(folder(key) / kind / (task + ".json"))
            seconds[task] += meta["seconds"]
            records[key][task] = meta["data"]
            with arrays(key, kind, task) as pack:
                names = [task] if task == "pose" else [task, task + "_flip"]
                if set(pack) != set(names):
                    raise ValueError("Check reading names")
                for tag in names:
                    v = pack[tag]
                    shape = (
                        (63, 3)
                        if task == "pose"
                        else ((1023, 682, 3) if kind == "motion" else (1024, 768, 3))
                    )
                    if v.shape != shape or not np.isfinite(v).all():
                        raise ValueError(tag)
                    if task != "pose" and not held(key):
                        images.append(cell(task, v))
        if images:
            rows[kind].append((key, images))
    times = {k: round(s, 3) for k, s in seconds.items()}
    for kind, posts in rows.items():
        for i in range(0, len(posts), 8):
            page(posts[i : i + 8], out / (kind + str(i // 8) + ".jpg"), kind)
    write(out / "acquisition.json", dict(files=records, seconds=times))
    print(len(records), sum(len(s) for s in rows.values()), times)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("label")
    review(**vars(cli.parse_args()))
