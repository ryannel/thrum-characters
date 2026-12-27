"""Prepare photo controls offline. A mark file stores numbers, never paths or pixels."""

import base64
import json
import math
import os
from pathlib import Path

import cv2

from ..addresses import read
from ..compile import fingerprint
from ..credits import fields
from ....receipts import atomic_write_bytes, atomic_write_json, sha256_file

FORMAT = "thrum-frontage-1"


def inspect(source):
    """Treat an existing limits file or complete rules file as editable input."""
    config = {}
    rules = {}
    path = source.resolve()
    if source.suffix.lower() == ".json":
        config = read(path)
        if "limits" in config:
            rules = dict(config)
            path = path.parent / rules.pop("limits")
            config = read(path)
        path = (path.parent / config["image"]).resolve()
    digest = sha256_file(path)
    if config and config.get("image_sha256") != digest:
        raise ValueError("Check the original image hash")
    if (
        config.get("projection") not in (None, "flat", "perspective")
        or "curve" in config
    ):
        raise ValueError("This editor is for one flat or perspective wall")
    image = cv2.imread(str(path))
    if image is None or image.shape[1] < 128:
        raise ValueError("Open a legible local photograph at least 128 pixels wide")
    h, w = image.shape[:2]
    selected = {
        k: config[k]
        for k in ("baseline", "projection", "frontage", "scale_basis", "datum")
        if k in config
    }
    meta = dict(
        kind=FORMAT,
        image_sha256=digest,
        source_px=[w, h],
        markup_width=config.get("markup_width", w),
        limits=selected,
        rules=rules,
        **fields(config),
    )
    return path, image, meta


def validate(meta, saved):
    if (
        not isinstance(saved, dict)
        or set(saved) != set(meta)
        or any(
            saved[k] != meta[k]
            for k in meta
            if k not in ("limits", "rules", "markup_width")
        )
    ):
        raise ValueError("Use the original image and its matching source record")
    limits = saved["limits"]
    rules = saved["rules"]
    if (
        not isinstance(limits, dict)
        or set(limits) - {"datum"}
        != {"baseline", "projection", "frontage", "scale_basis"}
        or limits["projection"] not in ("flat", "perspective")
        or not isinstance(limits["scale_basis"], str)
        or not limits["scale_basis"].strip()
        or not isinstance(rules, dict)
        or set(rules) - {"continuous", "kit"} != {"divisions", "rows"}
        or rules.get("kit") not in (None, "georgian")
        or type(rules.get("continuous", False)) is not bool
    ):
        raise ValueError("Review the image controls and house rules")
    rows = rules["rows"]
    split = rules["divisions"]
    if (
        not isinstance(rows, list)
        or not rows
        or not isinstance(split, list)
        or len(rows) != len(split) + 1
        or any(
            not isinstance(row, list)
            or not row
            or any(type(n) is not int or not 1 <= n <= 12 for n in row)
            or row[0] < 2
            or len(row) - (row[-1] == 1) > 5
            for row in rows
        )
    ):
        raise ValueError("One list of upper bay counts per house is required")
    if rules.get("continuous") and (
        len(rows) < 2
        or len(rows[0]) < 2
        or any(len(row) != len(rows[0]) or len(set(row)) != 1 for row in rows)
    ):
        raise ValueError("Shared levels require repeated stacks on at least two houses")
    w, h = meta["source_px"]
    n = saved["markup_width"]

    def number(x):
        return type(x) in (float, int) and math.isfinite(x)

    if (
        not number(n)
        or not 1 <= n <= 100000
        or not number(limits["frontage"])
        or not 4 <= limits["frontage"] <= 160
    ):
        raise ValueError("Check the photograph width and scale")

    def endpoints(pair):
        if (
            not isinstance(pair, list)
            or len(pair) != 2
            or not all(
                isinstance(point, list)
                and len(point) == 2
                and all(number(t) for t in point)
                and 0 <= point[0] <= n
                and 0 <= point[1] <= n * h / w
                for point in pair
            )
            or pair[0][0] >= pair[1][0]
        ):
            raise ValueError("Choose left and right points on the photograph")

    endpoints(limits["baseline"])
    lo, hi = limits["baseline"]
    if (hi[0] - lo[0]) * w / n < 128 or abs(hi[1] - lo[1]) > 0.42 * (hi[0] - lo[0]):
        raise ValueError("Select a wider, near-horizontal run")
    if not all(number(x) and lo[0] < x < hi[0] for x in split) or any(
        a >= b for a, b in zip(split, split[1:])
    ):
        raise ValueError("Divisions must ascend between the ground endpoints")
    if "datum" in limits:
        datum = limits["datum"]
        if (
            limits["projection"] != "perspective"
            or not isinstance(datum, dict)
            or set(datum) != {"top", "height"}
            or not number(datum["height"])
            or not 0.5 <= datum["height"] <= 23
        ):
            raise ValueError("Check the height marks")
        endpoints(datum["top"])
        if any(
            (a[1] - b[1]) * w / n <= 8 for a, b in zip(limits["baseline"], datum["top"])
        ):
            raise ValueError("Place the two height marks above their ground points")


def bundle(source, out):
    path, image, meta = inspect(source)
    h, w = image.shape[:2]
    factor = min(1.0, 3000 / w, 2800 / h)
    if factor < 1:
        image = cv2.resize(
            image, (round(w * factor), round(h * factor)), interpolation=cv2.INTER_AREA
        )
    ok, compressed = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 94])
    if not ok:
        raise ValueError("Cannot encode preview")
    payload = json.dumps(
        dict(spec=meta, name=path.name), ensure_ascii=False, allow_nan=False
    ).replace("<", "\\u003c")
    root = Path(__file__).parent
    html = (root / "marking.html").read_text()
    script = (
        (root / "projection.mjs").read_text().replace("export function ", "function ")
        + "\n"
        + (root / "marking.mjs").read_text()
    )
    body = (
        html.replace("@@APP@@", script)
        .replace("@@IMAGE@@", base64.b64encode(compressed).decode())
        .replace("@@STATE@@", payload)
    )
    target = out / "mark" / "index.html"
    atomic_write_bytes(target, body.encode())
    print("Photo controls", target)
    return target


def prepare(source, marks, out):
    """Bind the saved numbers to this local image and isolate revisions."""
    photo, _, meta = inspect(source)
    saved = read(marks)
    validate(meta, saved)
    dest = out / ("marks-" + fingerprint(saved)[:16])
    limits = dict(
        **saved["limits"],
        markup_width=saved["markup_width"],
        image=os.path.relpath(photo, dest),
        image_sha256=meta["image_sha256"],
        **fields(meta),
    )
    rules = dict(**saved["rules"], limits="limits.json")
    files = {"limits.json": limits, "rules.json": rules, "marks.json": saved}
    for name, value in files.items():
        path = dest / name
        if path.exists() and read(path) != value:
            raise FileExistsError(f"Preserve edited {path}. Choose a new study.")
    for name, value in files.items():
        atomic_write_json(dest / name, value)
    return dest / "rules.json", dest / "fit"
