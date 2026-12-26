"""Offline publication of private comparisons. This never sends a request."""

from pathlib import Path
from zipfile import ZipFile, ZipInfo
import cv2
import numpy as np
from PIL import Image
from krea import HOME, INPUT, digest
from h3 import PORTRAIT
from h3_publish import bank
from measure import distance, detect
from h3_metrics import exposure
from h3_light import neck_shade
from krea_open import LABELS, VIEWS

URL = "http://127.0.0.1:5204/references/?person=orla&a="
H3 = HOME.parent / "body83/turn/portrait48/image.png"
TARGET = INPUT / "target.png"


def verify(name):
    path = HOME / (name + ".png")
    graph = HOME / (name + ".json")
    history = bank.read(HOME / (name + ".history"))
    if not (
        digest(path) == (HOME / (name + ".sha")).read_text()
        and digest(graph) == (HOME / (name + ".sent")).read_text()
        and history["prompt"][2] == bank.read(graph)
        and history["status"]["completed"]
    ):
        raise ValueError(name)
    events = history["status"]["messages"]
    cached = [
        k
        for event, item in events
        if event == "execution_cached"
        for k in item["nodes"]
    ]
    inputs = {}
    for node in history["prompt"][2].values():
        if node["class_type"] in ("LoadImage", "LoadImageMask"):
            f = node["inputs"]["image"]
            inputs[f] = digest(INPUT / f)
    return dict(
        photo=digest(path),
        graph=digest(graph),
        inputs=inputs,
        seconds=(events[-1][1]["timestamp"] - events[0][1]["timestamp"]) / 1000,
        samplerCached="sampler" in cached,
    )


def edge_score(im, guide):
    # A nearby colour edge may be a seam. This is a one-way test, not mask IoU.
    gray = cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 1), 28, 65)
    d = cv2.distanceTransform(255 - edges, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    mask = (np.asarray(guide.resize(im.size, Image.Resampling.NEAREST)) > 0).astype(
        "uint8"
    )
    rim = mask - cv2.erode(mask, np.ones((3, 3), np.uint8))
    gap = d[rim > 0] / im.height
    # Independent colour separation against the neutral studio background.
    # Retain largest component and fill tiny holes. Vary threshold to expose sensitivity.
    overlap = []
    rgb = np.asarray(im)
    for threshold in (9, 14, 20):
        fg = ((np.ptp(rgb, axis=2) > threshold) | (gray < 85)).astype("uint8")
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        _, labels, areas, _ = cv2.connectedComponentsWithStats(fg)
        fg = (labels == (1 + np.argmax(areas[1:, 4]))).astype("uint8")
        _, holes, areas, _ = cv2.connectedComponentsWithStats(1 - fg)
        fg = (fg > 0) | (areas[holes, 4] < 0.00015 * im.height**2)
        overlap.append(round(float((mask & fg).sum() / (mask | fg).sum()), 4))
    return dict(
        iou=overlap,
        near=round(float((gap <= 0.005).mean()), 4),
        p90=round(float(np.percentile(gap, 90)), 5),
    )


def report(path, head=False):
    im = Image.open(path).convert("RGB")
    w, h = im.size
    face = detect(
        np.asarray(im),
        None if head else [round(0.28 * w), 0, round(0.44 * w), round(0.26 * h)],
    )
    out = dict(size=[w, h], face=face)
    if face and not head and face["pupil"] >= 32:
        eyes = list(map(round, [*face["eyes"], face["pupil"]]))
        out.update(light=exposure(im, eyes), neck=neck_shade(im, eyes))
    return out


def publish(role, items, stats):
    cache = bank.Cache(bank.BANK, False)
    frames = {}
    for angle, name in items.items():
        path = (
            TARGET
            if name == "target"
            else H3
            if name == "h3"
            else INPUT / (name + ".png")
            if role == "guide"
            else HOME / (name + ".png")
        )
        statsrow = stats[name]
        original = cache.blob(path.read_bytes(), "png")
        thumb = Image.open(path).convert("RGB")
        thumb.thumbnail((140, 220))
        box = [0, 0, *statsrow["size"]]
        frames[angle] = dict(
            box=box,
            crop=box,
            face=statsrow.get("face"),
            images=dict(colour=original),
            thumb=bank.image(cache, np.asarray(thumb)),
            source=digest(path),
            trial=name,
            graph=statsrow.get("graph"),
        )
        if statsrow.get("focus"):
            frames[angle]["poseTargets"] = statsrow["focus"]
    data = dict(
        kind="body",
        role=role,
        frames=frames,
        views=list(frames),
        name="orla",
        stats={},
        size=box[2:],
        inputs=dict(files={k: f["source"] for k, f in frames.items()}),
    )
    return cache.blob(bank.encode(data), "json").split(".")[0]


def build():
    if (
        digest(TARGET) != PORTRAIT
        or digest(H3)
        != "7c8e6209e71c83e9fc13863c4ae317b9bf51e07fa253772def87a0794dd87f5d"
    ):
        raise ValueError("Restore the target and original portrait48")
    stats = {"target": report(TARGET, True), "h3": report(H3)}
    for name, path in (("target", TARGET), ("h3", H3)):
        stats[name]["photo"] = digest(path)
    groups = {
        key: {"Front": key}
        for key in (
            "target",
            "h3",
            "barehead",
            "portraitwide",
            "auburn",
            "auburnhi",
            "nativefront",
            "refined",
            "barelow",
            "testlow",
            "groundunder",
            "matte",
            "diffuse",
            "ring",
            "testfront",
            "probefront",
        )
    }
    for prefix, n in (
        ("orla", 12),
        ("repeat", 10),
        ("control", 10),
        ("controlrepeat", 10),
        ("scalp", 10),
    ):
        groups[prefix] = {
            label: prefix + view for label, view in zip(LABELS[:n], VIEWS)
        }
    groups["strong"] = {"Right": "tightright", "Left": "tightprofile"}
    groups["fill"] = {"Front": "fillfront"}
    groups["even"] = {"Front": "evenfront"}
    groups["prompt"] = {
        "Front": "ciara0",
        "L 45": "ciara45",
        "Left": "ciara90",
        "Rear": "ciara180",
    }
    groups["guide"] = {k: "depthopen" + v for k, v in zip(LABELS, VIEWS)}
    keys = {}
    for role, items in groups.items():
        if role == "guide":
            for name in items.values():
                path = INPUT / (name + ".png")
                stats[name] = dict(size=list(Image.open(path).size), photo=digest(path))
        else:
            for label, name in items.items():
                if name in stats:
                    continue
                path = HOME / (name + ".png")
                row = verify(name)
                im = Image.open(path).convert("RGB")
                row["size"] = list(im.size)
                if label == "Front" and name not in (
                    "groundunder",
                    "barelow",
                    "testlow",
                ):
                    row.update(report(path, name in ("auburn", "auburnhi", "barehead")))
                if role in (
                    "fill",
                    "even",
                    "matte",
                    "diffuse",
                    "ring",
                    "strong",
                    "orla",
                    "repeat",
                    "control",
                    "controlrepeat",
                    "scalp",
                    "nativefront",
                    "refined",
                    "barelow",
                    "testlow",
                ):
                    guide = (
                        "depthlow"
                        if role in ("barelow", "testlow")
                        else groups["guide"][label]
                    )
                    row.update(edge_score(im, Image.open(INPUT / (guide + ".png"))))
                stats[name] = row
        keys[role] = publish(role, items, stats)
    for name, row in stats.items():
        if row.get("face"):
            row["distance"] = distance(stats["target"]["face"], row["face"])
            print(
                name,
                row["face"]["pupil"],
                row["distance"],
                row.get("neck"),
                row.get("near"),
            )
    pairs = {}
    for a, b in [("orla", "repeat"), ("control", "controlrepeat")]:
        checks = []
        for view in list(VIEWS)[:10]:
            x, y = [stats[z + view] for z in (a, b)]
            g, h = [bank.read(HOME / (z + view + ".json")) for z in (a, b)]
            for data in (g, h):
                del data["save"]
            if (
                g != h
                or x["inputs"] != y["inputs"]
                or x["samplerCached"]
                or y["samplerCached"]
            ):
                raise ValueError("Check actual resampling for " + view)
            checks.append(x["photo"] == y["photo"])
        pairs[a] = checks
    # A scalp-only edit must leave every pixel outside its registered square alone.
    if "scalp" in keys:
        from krea_scalp import crop

        for view in list(VIEWS)[:10]:
            base, edit = [
                np.asarray(Image.open(HOME / (p + view + ".png")))
                for p in ("orla", "scalp")
            ]
            changed = np.any(base != edit, axis=2)
            x, y, width = crop(view)
            stats["scalp" + view]["crop"] = [x, y, width, width]
            changed[y : y + width, x : x + width] = False
            if changed.any():
                raise ValueError("Pixels changed outside " + view)
    body = dict(records=stats, keys=keys, identical=pairs)
    (HOME / "results.json").write_bytes(bank.encode(body))
    for row in stats.values():
        if row.get("face"):
            row["pupilPx"] = row["face"]["pupil"]
    evidence = dict(
        keys=keys,
        identical=pairs,
        records={
            name: {k: v for k, v in row.items() if k != "face"}
            for name, row in stats.items()
        },
    )
    saved = HOME / "krea-evidence.json"
    saved.write_bytes(bank.encode(evidence))
    if saved.read_bytes() != Path(__file__).with_name(saved.name).read_bytes():
        raise ValueError("Offline review differs from the recorded Krea experiment")
    with ZipFile(HOME / "Orla-Krea-study.zip", "w") as archive:
        for i, (label, name) in enumerate(groups["scalp"].items(), 1):
            archive.writestr(
                ZipInfo(f"Orla/{i:02}-{label.replace(' ', '-')}.png"),
                (HOME / (name + ".png")).read_bytes(),
            )
        for name in ("auburn", "auburnhi", "refined"):
            archive.writestr(
                ZipInfo(f"Comparisons/{name}.png"),
                (HOME / (name + ".png")).read_bytes(),
            )
        archive.writestr(
            ZipInfo("README.txt"),
            "Study only. Orla contains ten individual 768 x 1152 depth-guided views with scalp edits. Shadows and cross-view variation remain. Comparisons contains two Ciara prompt portraits and a refined front. No views are signed for geometry or colour.\n",
        )
    print(keys, pairs)
    return body


if __name__ == "__main__":
    build()
