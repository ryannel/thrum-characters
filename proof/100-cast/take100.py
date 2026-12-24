"""Private, offline adapter from verified AI observations to an isolated sculpt set.

Retain the original receipt, measured scales and per-window hashes. Nothing in
this program can submit a render or replace an earlier character's target.
"""

from io import BytesIO
import hashlib
import json
import argparse
import time
import sys
import os
import numpy as np
import cv2
from PIL import Image
from cache100 import (
    ROOT,
    PARENT,
    RUNS,
    exact,
    write,
    read,
    digest,
    verify,
    folder,
    valid,
)

sys.path.insert(0, str(ROOT / "proof/98-sculpt"))
from target import ORBIT, CHECK, FIT, HOME, RAW, SUBJECT
from h3_local_relief import unit, improve
from h3_body import DIM, orbit, observed
from h3_outline import silhouette
from h3_block import VIEWS
from details import points

TAGS = ("_head", "_hand", "_other", "_footA", "_footB", "_crop")
PINS = PARENT / "h3-turn-models.json"


def private():
    if (
        RAW.resolve() != RUNS.resolve()
        or SUBJECT.home.name == "E"
        or not os.getenv("THRUM_SCULPT_SET")
    ):
        raise ValueError("Select an isolated capture set")
    return read(HOME / "subject.json")


def capture_record(key):
    """Either a verified controller result or a local, immutable ThrumPlate."""
    root = folder(key)
    if not (root / "capture.json").is_file():
        return verify(key), (
            "image.png",
            "receipt.json",
            "graph.json",
            "plan.json",
            "history.json",
        )
    record = read(root / "capture.json")
    image = digest(root / "image.png")
    graph = digest(root / "graph.json")
    view = record["view"]
    if (
        record["version"] != 1
        or record["source"] != image
        or record["graph"] != graph
        or key != view + "_" + image[:18] + "_" + graph[:10]
        or view not in ORBIT
    ):
        raise ValueError("Unmatched headless plate")
    with Image.open(root / "image.png") as im:
        if list(im.size) != record["size"] or im.mode != "RGB" or im.format != "PNG":
            raise ValueError("Check capture header")
        im.verify()
    return dict(sha=image, size=record["size"], view=view), (
        "image.png",
        "capture.json",
        "graph.json",
    )


def observation(key, kind="whole"):
    base = folder(key)
    rec, files_in = capture_record(key)
    tasks = (
        ("pose", "normal", "pointmap") if kind != "portrait" else ("normal", "pointmap")
    )
    if kind not in ("whole", "portrait", "quick"):
        raise ValueError(kind)
    files = {}
    for task in tasks:
        stem = base / kind / task
        j = stem.with_suffix(".json")
        d = stem.with_suffix(".npz")
        item = read(j)
        if (
            item["source"] != rec["sha"]
            or item["data"] != digest(d)
            or item["models"] != digest(PINS)
        ):
            raise ValueError("Mismatched sensor " + key)
        if task == "normal":
            regions = item["regions"]
        elif task == "pointmap" and item["regions"] != regions:
            raise ValueError("Different crop geometry " + key)
        for f in (j, d):
            files[str(f.relative_to(base))] = digest(f)
    if regions["full"]["box"] != [0, 0, *rec["size"]]:
        raise ValueError("Different photo size")
    return dict(
        job=key,
        source={n: digest(base / n) for n in files_in},
        regions=files,
    ), regions


def arrays(key, kind, task):
    return np.load(folder(key) / kind / (task + ".npz"), allow_pickle=False)


def store(file, **data):
    stream = BytesIO()
    np.savez_compressed(stream, **data)
    exact(file, stream.getvalue())
    return digest(file)


def calibrate(rgb, n, p, span):
    n = unit(n)
    if (
        n.shape != p.shape
        or n.shape != rgb.shape
        or not np.isfinite(n).all()
        or not np.isfinite(p).all()
    ):
        raise ValueError("Check whole camera maps")
    independent, _ = observed(rgb, n)
    fg = silhouette(rgb)
    y, x = np.nonzero(fg)
    if min(x.min(), y.min(), len(fg) - y.max() - 1, fg.shape[1] - x.max() - 1) < 2:
        raise ValueError("Clipping")
    check = float((independent & fg).sum() / (independent | fg).sum())
    if check < 0.91:
        raise ValueError(f"Check support masks {check:g}")
    inside = cv2.erode((fg & independent).astype("u1"), np.ones((5, 5), "u1")).astype(
        bool
    )
    ok = inside & (n[:, :, 2] > 0.16)
    z = p[:, :, 2]
    support = ok & (np.abs(z - np.median(z[ok])) < 0.85)
    if support.sum() < 0.5 * fg.sum():
        raise ValueError("Missing depth")
    real = np.ptp(np.percentile(p[:, :, 1][support], [2, 98]))
    height = np.ptp(y)
    world = np.ptp(np.percentile(np.nonzero(support)[0], [2, 98])) * span / height
    if real < 0.2 or not 0.4 < world / real < 2.5:
        raise ValueError("Unusable depth units")
    factor = float(world / real)
    depth = np.where(support, (np.median(z[support]) - z) * factor, 0.0).astype("f")
    core = cv2.erode(support.astype("u1"), np.ones((9, 9), "u1")).astype(bool)
    dy, dx = np.gradient(cv2.GaussianBlur(depth, (5, 5), 1))
    axes = [
        float(np.corrcoef(s[core], n[:, :, i][core])[0, 1])
        for i, s in enumerate((-dx, dy))
    ]
    if not np.isfinite(axes).all() or min(axes) < 0:
        raise ValueError("Check depth direction")
    # Use the entire measured surface, with no garment-dependent attenuation.
    # The character silhouette and confidence are only for camera registration.
    info = dict(
        height=int(height),
        agree=check,
        depth_scale=factor,
        axes=axes,
        pixels=int(fg.sum()),
        valid=int(support.sum()),
    )
    return dict(
        normal=n,
        depth=depth,
        mask=fg,
        valid=support,
        # Study 98 readers require these fields. Empty flags make the
        # whole skin eligible, including the thin film and its boundaries.
        coverage=np.zeros_like(fg, dtype=bool),
        exclude=np.zeros_like(fg, dtype=bool),
    ), info


def camera(key, name, regions, span, dest=None, kind="whole", windows=True):
    record, _ = capture_record(key)
    if record.get("view", name) != name:
        raise ValueError("Camera label mismatch")
    with Image.open(folder(key) / "image.png") as src:
        original = src.convert("RGB")
    rgb = np.asarray(original.resize(DIM, Image.Resampling.LANCZOS))
    with arrays(key, kind, "pose") as dat:
        pose = dat["pose"] * np.array([*DIM, 1.0])
        if pose.shape != (63, 3) or not np.isfinite(pose).all():
            raise ValueError("Check pose")
    hashes = {}
    with arrays(key, kind, "normal") as grad, arrays(key, kind, "pointmap") as field:
        fields, stats = calibrate(rgb, grad["normal"], field["pointmap"], span)
        base = fields["normal"]
        fused = base.copy()
        weights = np.zeros(base.shape[:2], "f")
        stats["regions"] = {}
        for tag in TAGS + tuple(
            k for k in ("_knees", "_kneeA", "_kneeB") if k in regions
        ):
            if kind == "quick" and tag not in regions:
                continue
            region = regions[tag]
            box = region["box"]
            n = grad["normal" + tag]
            z = field["pointmap" + tag][:, :, 2]
            if n.shape[:2] != z.shape or n.shape[:2][::-1] != tuple(region["size"]):
                raise ValueError("Check alignment")
            if tag != "_crop":
                stats["regions"][tag] = improve(
                    fused,
                    fields["valid"],
                    n,
                    z,
                    box,
                    original.size,
                    original=base,
                    weights=weights,
                )
            if dest and windows and name in FIT:
                im = original.crop(tuple(box)).resize(
                    tuple(region["size"]), Image.Resampling.LANCZOS
                )
                marks = (
                    points(im)
                    if tag == "_head" and name != "rear"
                    else np.empty((0, 3))
                )
                if tag == "_head":
                    stats["face_points"] = len(marks)
                hashes[tag] = store(
                    dest / "windows" / (name + tag + ".npz"),
                    box=box,
                    size=original.size,
                    normal=n.astype("f"),
                    z=z.astype("f"),
                    points=marks,
                    rgb=np.asarray(im),
                )
    fields.update(
        normal=fused.astype("f"),
        depth=fields["depth"].astype("f"),
        pose=pose,
        angle=VIEWS[name],
        R=orbit(*VIEWS[name]),
    )
    if dest:
        store(dest / "fields" / (name + ".npz"), **fields)
    return fields, stats, hashes


def build(specfile):
    identity = private()
    recipe = read(specfile)
    name = identity["id"]
    span = recipe["height_m"]
    if (
        recipe["id"] != name
        or set(recipe["frames"]) != set(ORBIT)
        or not 1 < span < 2.5
    ):
        raise ValueError("Check source selection")
    start = time.monotonic()
    fields, regions = {}, {}
    for view in ORBIT:
        job = valid(recipe["frames"][view])
        fields[view], regions[view] = observation(job)
    if len({k["source"]["image.png"] for k in fields.values()}) != len(ORBIT):
        raise ValueError("Repeated exposure")
    spec = dict(
        character=name,
        surface="complete-rgb-v1",
        height_m=span,
        spec=digest(HOME / "subject.json"),
        recipe=digest(specfile),
        frames=fields,
    )
    token = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
    lock = HOME / "lock.json"
    if lock.exists() and read(lock)["fingerprint"] != token:
        raise ValueError("Choose a new study root")
    exact(HOME / "selection.json", specfile.read_bytes())
    cached = {}
    report = {}
    local = {}
    for view, row in fields.items():
        key = row["job"]
        _, r, hashes = camera(key, view, regions[view], span, HOME)
        cached[view] = digest(HOME / "fields" / (view + ".npz"))
        if hashes:
            local[view] = hashes
        report[view] = r
        print(
            view,
            key,
            r.get("face_points"),
            round(r["agree"], 4),
            np.round(r["axes"], 3),
            round(time.monotonic() - start, 1),
            flush=True,
        )
    write(HOME / "windows/index.json", dict(source=token, fields=local))
    write(HOME / "measurement.json", report)
    write(lock, dict(**spec, cached=cached, fingerprint=token, fit=FIT, checks=CHECK))
    print("verified", token)


if __name__ == "__main__":
    from pathlib import Path

    cli = argparse.ArgumentParser()
    cli.add_argument("recipe", type=Path)
    build(cli.parse_args().recipe)
