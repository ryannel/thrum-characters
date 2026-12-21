"""Private offline reference bank. Publish only verified image derivatives to loopback."""

import json
from contextlib import contextmanager
import re
import os
import time

import cv2
import numpy as np
from layouts import PARENTS, SLOPES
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
    "contourplane": "V mask · filtered depth slopes",
    "halfplane": "Baseline · filtered depth slopes",
    "recutplane": "Redraw · filtered depth slopes",
    "zoneplane": "Broad mask · filtered depth slopes",
    "contourslope": "V mask · slopes from depth",
    "zoneslope": "Broad mask · slopes from depth",
    "recutslope": "Redraw · slopes from depth",
    "halfslope": "Baseline · slopes from depth",
    "contour": "V-neck colour masks · 8K",
    "contourmaps": "V-neck mask fields · 4K",
    "beach": "V-neck swimwear · 8K",
    "recut": "Revised colour mask · 8K",
    "beachmaps": "V-neck fields · 4K",
    "recutmaps": "Revised mask fields · 4K",
    "local": "Shaped colour masks · 8K",
    "localmaps": "Shaped mask fields · 4K",
    "scan": "Seamless scanwear · 8K",
    "zones": "Opaque colour masks · 8K",
    "scanmaps": "Scanwear fields · 4K",
    "zonemaps": "Colour mask fields · 4K",
    "core": "Body fields · 4K",
    "multi-detail": "Hand and foot fields · 4K",
    "subscription": "Antigravity · text pilot",
    "wide": "Wide A-pose · 4K",
    "fine-check": "Additional cameras · 4K",
    "atlas": "Palm request · 4K",
    "fine-detail": "Hand and foot · explicit side",
    "fine-extremities": "Palm and sole · 4K",
    "fine": "Open hands · 8K",
    "multi": "Body · eight anchors · 8K",
    "scaled-detail": "Hand-specific range",
    "half": "Single guide · 4K maps",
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


@contextmanager
def updating(path, pretty=False):
    """Lock a stable companion file while merging *only* this writer's changes.

    The JSON itself is atomically replaced, so locking its old inode would
    still allow a concurrent publisher to overwrite another completed entry.
    Keep the slow image processing outside this section.
    """
    folder = BANK / "writers"
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / (path.name + ".lock")).open("a+b") as handle:
        if os.name == "nt":
            import msvcrt

            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl

            fcntl.flock(handle, fcntl.LOCK_EX)
        data = read(path) if path.exists() else {}
        yield data
        out = (
            (json.dumps(data, indent=2, sort_keys=True) + "\n").encode()
            if pretty
            else encode(data)
        )
        atomic(path, out)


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
    if role in SLOPES:
        return {
            "colour": BANK / role / name / "sheet.png",
            "depth": sources(name, SLOPES[role])["depth"],
            "normal": BANK / role / name / "normal.png",
        }
    if role == "scaled-detail":
        paths = sources(name, "fine-detail")
        paths["depth"] = receipt(name, "scaled-detail-depth") / "image.png"
        return paths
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
        k: BANK / role / name / "sheet.png"
        if role in PARENTS and not s
        else receipt(name, ("swim" if role == "smooth" and not s else role) + s)
        / "image.png"
        for k, s in (("colour", ""), ("depth", "-depth"), ("normal", "-normal"))
    }


def layout(role):
    sub = role.split("-")[-1]
    if sub == "detail":
        sub = "extremities"
    if sub in LAYOUT:
        return LAYOUT[sub], NAMES[sub]
    if role == "fine-check":
        return (4, 1), ["L 25", "L 155", "High", "Low"]
    if role == "portrait":
        return (1, 1), ["Front"]
    if role in ("ten", "head"):
        return (5, 2), ORBIT
    if role in ("orbit", "eight", "atlas", "fine", "wide", *PARENTS, *PARENTS.values()):
        return (4, 2), ORBIT[:8]
    return (4, 1), CARDINAL


def reference_grid(name, parent, target, role):
    """Produce the 4K comparison grid from the pinned double-size original."""
    original = sources(name, PARENTS[role])["colour"]
    if filehash(original) != parent:
        raise ValueError(f"Changed {original}")
    with Image.open(original) as src:
        grid = src.convert("RGB").resize(
            (src.width // 2, src.height // 2), Image.Resampling.BOX
        )
    import io

    buf = io.BytesIO()
    grid.save(buf, format="PNG", compress_level=2)
    atomic(target, buf.getvalue())


def register(name, role, fields=False):
    """Explicit local intake. Never invoked as part of replay."""
    data = read(LOCK) if LOCK.exists() else {}
    paths = sources(name, role)
    keys = list(paths) if fields else ["colour"]
    spec = dict(files={}, height=read(ROOT / f"sources/{name}/recipe.json")["height"])
    if role in PARENTS:
        spec["parent"] = data[name][PARENTS[role]]["files"]["colour"]
        spec["model"] = "BOX 2:1"
        reference_grid(name, spec["parent"], paths["colour"], role)
    for k in keys:
        p = paths[k]
        if k == "normal" and role in SLOPES:
            from slopes import version, derive

            derive(paths["depth"], p, layout(role)[0], spec["height"], version(role))
            spec["normalSource"] = version(role)
            spec["files"][k] = filehash(p)
            continue
        code = filehash(p)
        if role in PARENTS and k == "colour":
            spec["files"][k] = code
            continue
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
                else SLOPES.get(role, role) + "-" + k
            )
            if role == "scaled-detail" and k != "depth":
                want = want.replace("scaled-", "fine-")
            if (
                outcome["status"] != "received"
                or code != outcome["sha256"]
                or details["subject"] != name
                or details["role"] != want
                or (
                    k != "colour"
                    and details["parent"]
                    != (spec["parent"] if role in PARENTS else spec["files"]["colour"])
                )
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

        spec["axes"] = (
            dict(x="keep", y="keep")
            if role in SLOPES
            else orientation(sheet(name, role, spec))
        )
    with updating(LOCK, pretty=True) as current:
        prior = current.setdefault(name, {}).get(role, {})
        if any(v != spec["files"].get(k) for k, v in prior.get("files", {}).items()):
            raise ValueError("Refusing to overwrite pinned source")
        current[name][role] = spec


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
        if role.endswith(("-extremities", "-detail"))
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
    if role in PARENTS:
        target = sources(name, role)["colour"]
        if not target.is_file() or filehash(target) != spec["files"]["colour"]:
            reference_grid(name, spec["parent"], target, role)
    if role in SLOPES:
        from slopes import version, derive

        paths = sources(name, role)
        if (
            spec.get("normalSource") != version(role)
            or filehash(paths["depth"]) != spec["files"]["depth"]
        ):
            raise ValueError(f"Changed depth or derivation for {paths['depth']}")
        if (
            not paths["normal"].is_file()
            or filehash(paths["normal"]) != spec["files"]["normal"]
        ):
            derive(
                paths["depth"],
                paths["normal"],
                layout(role)[0],
                spec["height"],
                version(role),
            )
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


def publish(people=None, plan=False, only=None):
    lock = read(LOCK)
    catalog = REVIEW / "catalog.json"
    issues = []
    for name in people or lock:
        changes = {}
        if only:
            issues.extend(
                f"{name}/{r} is not registered" for r in only if r not in lock[name]
            )
        for role, spec in lock[name].items():
            if only and role not in only:
                continue
            start = time.perf_counter()
            try:
                if plan:
                    verify(name, role, spec)
                    print(name, role, "verified • 0 requests")
                    continue
                row, sha, hit = registered(name, role, spec)
                title = TITLES.get(role, role.replace("-", " ").title())
                changes[role] = dict(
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
                changes[role] = None
        if not plan:
            with updating(catalog) as index:
                entries = index.setdefault(name, {})
                for role, entry in changes.items():
                    if entry is None:
                        entries.pop(role, None)
                        continue
                    current = entries.get(role, {})
                    if current.get("key") == entry["key"] and "review" in current:
                        entry["review"] = current["review"]
                    entries[role] = entry
    if issues:
        raise SystemExit("\n".join(issues))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("people", nargs="*")
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--intake", nargs="+")
    parser.add_argument("--fields", action="store_true")
    parser.add_argument(
        "--only", nargs="+", help="Limit verification or publication to these roles"
    )
    args = parser.parse_args()
    if args.intake:
        if len(args.people) != 1 or args.plan or args.only:
            parser.error("Intake needs one subject")
        for role in args.intake:
            register(args.people[0], role, args.fields)
    else:
        publish(args.people, args.plan, args.only)
