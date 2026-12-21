"""Private offline reference bank. Publish only verified image derivatives to loopback."""

import json
import re
import os
import time

import cv2
import numpy as np
from PIL import Image

from measure import (
    BANK,
    CARDINAL,
    HERE,
    ORBIT,
    ROOT,
    agreement,
    analyse,
    cell,
    component,
    detect,
    iou,
)
from sculpt.store import Cache, atomic, digest, encode, key

os.environ["THRUM_OFFLINE"] = "1"
os.environ.setdefault("MPLCONFIGDIR", str(BANK / "mpl"))
os.environ.setdefault("XDG_CACHE_HOME", str(BANK / "xdg"))
cv2.setNumThreads(1)
REVIEW = BANK / "review"
LOCK = HERE / "sources.json"
OLD = ROOT / "proof/65-body-study"
TITLES = {
    "subscription": "Antigravity · text pilot",
    "wide": "Wide A-pose · 4K",
    "fine-check": "Additional cameras · 4K",
    "atlas": "Palm request · 4K",
    "fine-extremities": "Palm and sole · 4K",
    "fine": "Open hands · 8K",
    "portrait": "Original concept",
    "head": "Hairless head · 8K",
    "design": "Study 65 · one-piece",
    "original": "Study 65 · digital shell",
    "ten": "Phase 1 · ten views",
    "body": "Text only · sports",
    "guided": "Guided · sports",
    "eight": "Sports · eight views",
    "matched": "Matched build · sports",
    "panels": "Flat panels",
    "shell": "Continuous shell",
    "shaded": "Shaded panels",
    "orbit": "Shaded · eight views",
    "smooth": "Swimwear · smooth maps",
    "paint": "Digital swimwear",
    "swim": "Swimwear",
    "shaded-bust": "Shoulders · three views",
    "shaded-extremities": "Hand and foot · six views",
}
NAMES = {
    "bust": ["Front", "Left", "R 45"],
    "extremities": ["Palm", "Back of hand", "Thumb edge", "Instep", "Outside", "Sole"],
}
LAYOUT = {"bust": (3, 1), "extremities": (3, 2)}


def read(path):
    return json.loads(path.read_bytes())


def filehash(path):
    return digest(path.read_bytes())


def receipt(name, role):
    slot = BANK / "inputs" / name / role
    # Failed HTTP submissions contain no image. A retry can only fill an empty
    # slot. Verification still pins the approved bytes if the disk changes.
    return (
        slot / "retry"
        if (slot / "retry/image.png").exists()
        and not (slot / "first/image.png").exists()
        else slot / "first"
    )


def sources(name, role):
    if not re.fullmatch("[a-z]+", name) or not re.fullmatch("[a-z0-9-]+", role):
        raise ValueError("Invalid source name")
    if role == "subscription":
        return {"colour": BANK / "subscription/sheet.jpg"}
    head = ROOT / f".cache/surface80/sheets/{name}/137-clean"
    if role == "portrait":
        return {"colour": ROOT / f"sources/{name}/concept.png"}
    if role == "head":
        return {
            "colour": head / "colour/sheet.jpg",
            "depth": head / "fields/depth.png",
            "normal": head / "fields/normal.png",
        }
    if role == "ten":
        return {
            k: ROOT / f".cache/sculpt81/inputs/orla/{s}.png"
            for k, s in zip(["colour", "depth", "normal"], ["sheet", "depth", "normal"])
        }
    if role in ("design", "original"):
        return {
            "colour": OLD / ("sheet.png" if role == "design" else "text-only/sheet.png")
        }
    return {
        k: receipt(name, ("swim" if role == "smooth" and not s else role) + s)
        / "image.png"
        for k, s in (("colour", ""), ("depth", "-depth"), ("normal", "-normal"))
    }


def layout(role):
    sub = role.split("-")[-1]
    if sub in LAYOUT:
        return LAYOUT[sub], NAMES[sub]
    if role == "fine-check":
        return (4, 1), ["L 25", "L 155", "High", "Low"]
    if role == "portrait":
        return (1, 1), ["Front"]
    if role in ("ten", "head"):
        return (5, 2), ORBIT
    if role in ("orbit", "eight", "atlas", "fine", "wide"):
        return (4, 2), ORBIT[:8]
    return (4, 1), CARDINAL


def register(name, role, fields=False):
    """Explicit local intake. Never invoked as part of replay."""
    data = read(LOCK) if LOCK.exists() else {}
    paths = sources(name, role)
    keys = list(paths) if fields else ["colour"]
    spec = dict(files={}, height=read(ROOT / f"sources/{name}/recipe.json")["height"])
    for k in keys:
        p = paths[k]
        code = filehash(p)
        if role == "subscription":
            pilot = read(receipt(name, "body") / "submission.json")
            spec.update(
                model="Antigravity generate_image",
                prompt=digest(pilot["prompt"].encode()),
            )
        elif p.is_relative_to(BANK):
            outcome = read(p.parent / "outcome.json")
            details = read(p.parent / "submission.json")
            want = (
                ("swim" if role == "smooth" else role)
                if k == "colour"
                else role + "-" + k
            )
            if (
                outcome["status"] != "received"
                or code != outcome["sha256"]
                or details["subject"] != name
                or details["role"] != want
                or (k != "colour" and details["parent"] != spec["files"]["colour"])
            ):
                raise ValueError(f"Unmatched capture {name} {want}")
            if k == "colour":
                spec.update(
                    parent=details["parent"],
                    model=outcome["model"],
                    prompt=digest(details["prompt"].encode()),
                )
        elif role == "head":
            meta = read(p.with_suffix(".json"))
            if code != meta["sha256"] or (
                k != "colour" and meta["inputs"]["sheet.jpg"] != spec["files"]["colour"]
            ):
                raise ValueError("Unmatched head atlas")
        spec["files"][k] = code
    if fields and role not in ("head", "ten"):
        from fields import sheet, orientation

        spec["axes"] = orientation(sheet(name, role, spec))
    prior = data.setdefault(name, {}).get(role, {})
    if any(v != spec["files"].get(k) for k, v in prior.get("files", {}).items()):
        raise ValueError("Refusing to overwrite pinned source")
    data[name][role] = spec
    atomic(LOCK, (json.dumps(data, indent=2, sort_keys=True) + "\n").encode())


def verify(name, role, spec):
    paths = sources(name, role)
    issues = []
    for k, code in spec["files"].items():
        p = paths[k]
        if not p.is_file():
            issues.append("Missing " + str(p))
        elif filehash(p) != code:
            issues.append("Changed " + str(p))
    if issues:
        raise ValueError(" • ".join(issues))


def image(cache, rgb):
    if rgb.ndim == 3:
        rgb = rgb[:, :, ::-1]
    ok, data = cv2.imencode(".png", rgb, [cv2.IMWRITE_PNG_COMPRESSION, 2])
    if not ok:
        raise ValueError("Encoding failed")
    return cache.blob(data.tobytes(), "png")


def native(cache, name, role, spec):
    grid, names = layout(role)
    kind = (
        "face"
        if role in ("portrait", "head") or role.endswith("-bust")
        else "detail"
        if role.endswith("-extremities")
        else "body"
    )
    frames = {}
    masks = {}
    for layer in ("colour", "depth", "normal"):
        if layer not in spec["files"]:
            continue
        with Image.open(sources(name, role)[layer]) as im:
            if layer == "colour":
                size = im.size
            if im.size != size:
                raise ValueError("Different colour and map grids")
            for i, angle in enumerate(names):
                crop = cell(im, i, grid)
                rgb = np.asarray(im.crop(crop).convert("RGB"))
                frame = frames.setdefault(angle, dict(images={}, crop=crop))
                frame["images"][layer] = image(cache, rgb)
                if layer != "colour":
                    if (
                        layer == "normal"
                        and "invert" in spec.get("axes", {}).values()
                        and "unknown" not in spec["axes"].values()
                    ):
                        from fields import correct

                        frame["images"]["canonical"] = image(
                            cache, correct(rgb, spec["axes"])
                        )
                    if kind in ("body", "detail"):
                        valid = (
                            rgb.mean(2) > 8 if layer == "depth" else rgb[:, :, 2] > 96
                        )
                        frame[layer + "IoU"] = round(iou(valid, masks[angle]), 5)
                    continue
                thumb = cv2.resize(
                    rgb,
                    (max(1, round(150 * rgb.shape[1] / rgb.shape[0])), 150),
                    interpolation=cv2.INTER_AREA,
                )
                frame["thumb"] = image(cache, thumb)
                if kind == "body":
                    row, m, e = analyse(rgb, angle)
                    frame.update(row)
                    masks[angle] = m
                    frame["images"]["skin"] = image(
                        cache,
                        np.where(
                            e[:, :, None],
                            rgb,
                            np.where(m[:, :, None], [36, 65, 84], [255, 255, 255]),
                        ).astype("uint8"),
                    )
                else:
                    m, frame["box"], _ = component(rgb)
                    masks[angle] = m
                    if kind == "face" and angle == "Front":
                        frame["face"] = detect(rgb)
                frame["images"]["mask"] = image(cache, m.astype("uint8") * 255)
    stats = (
        agreement(masks, frames)
        if kind == "body" and set(CARDINAL) <= set(frames)
        else {}
    )
    return dict(
        name=name,
        role=role,
        kind=kind,
        inputs=spec,
        size=size,
        views=names,
        frames=frames,
        stats=stats,
    )


def registered(name, role, spec):
    verify(name, role, spec)
    cache = Cache(BANK, False)
    fingerprint = key(
        [
            spec,
            role,
            name,
            filehash(HERE / "measure.py"),
            filehash(HERE / "bank.py"),
            filehash(HERE / "fields.py"),
        ]
    )
    hit = BANK / "registry" / (fingerprint + ".json")
    if hit.exists():
        sha = hit.read_text()
        record = REVIEW / (sha + ".json")
        if record.exists() and filehash(record) == sha:
            row = read(record)
            if all(
                (REVIEW / v).exists() and filehash(REVIEW / v) == v.split(".")[0]
                for f in row["frames"].values()
                for v in [*f["images"].values(), f["thumb"]]
            ):
                return row, sha, True
    row = native(cache, name, role, spec)
    sha = cache.blob(encode(row), "json").split(".")[0]
    atomic(hit, sha.encode())
    return row, sha, False


def publish(people=None, plan=False):
    lock = read(LOCK)
    catalog = REVIEW / "catalog.json"
    index = read(catalog) if catalog.exists() else {}
    issues = []
    for name in people or lock:
        entries = index.setdefault(name, {})
        for role, spec in lock[name].items():
            start = time.perf_counter()
            try:
                if plan:
                    verify(name, role, spec)
                    print(name, role, "verified • 0 requests")
                    continue
                row, sha, hit = registered(name, role, spec)
                title = TITLES.get(role, role.replace("-", " ").title())
                entries[role] = dict(
                    title=title, key=sha, views=row["views"], kind=row["kind"]
                )
                print(
                    name,
                    role,
                    sha[:10],
                    "cached" if hit else "built",
                    round(time.perf_counter() - start, 2),
                    flush=True,
                )
            except (OSError, ValueError) as e:
                issues.append(f"{name}/{role} {e}")
                entries.pop(role, None)
        if not plan:
            atomic(catalog, encode(index))
    if issues:
        raise SystemExit("\n".join(issues))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("people", nargs="*")
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--intake", nargs="+")
    parser.add_argument("--fields", action="store_true")
    args = parser.parse_args()
    if args.intake:
        if len(args.people) != 1 or args.plan:
            parser.error("Intake needs one subject")
        for role in args.intake:
            register(args.people[0], role, args.fields)
    else:
        publish(args.people, args.plan)
