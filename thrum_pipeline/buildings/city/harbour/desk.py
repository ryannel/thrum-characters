"""Bundle an offline wall inspector and the smallest useful set of follow-up images."""

import argparse
import base64
from collections import Counter
import json
from pathlib import Path
import cv2

from .scan import evidence
from .trace import recipe
from .plan import MIN_CANAL_WIDTH
from ..addresses import read
from ..credits import fields
from ....receipts import atomic_write_bytes, atomic_write_json, sha256_file


def address(point):
    return f"{point['lot']}.{point['level']}.{point['bay']}"


def support(layout, observations):
    """Preserve prior state. Failed alignment is neither rejection nor confirmation."""
    prior = layout["openings"]
    ids = list(map(address, prior))
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate window slot")
    items = {
        key: dict(**point, id=key, aligned=[], matched=[])
        for key, point in zip(ids, prior, strict=True)
    }
    gain = []
    all_views = set()
    for i, view in enumerate(observations, 1):
        digest = view["inputs"]["photo"]
        if digest == layout["source_sha256"] or digest in all_views:
            raise ValueError("A repeat of the same photo cannot add evidence")
        all_views.add(digest)
        obs = view["observations"]
        if sorted(t["id"] for t in obs) != sorted(ids):
            raise ValueError("Window slots differ between observations")
        new = flags = matches = 0
        aligned = {p["id"] for p in view["walls"] if p["accepted"]}
        for val in obs:
            key = val["id"]
            point = items[key]
            if (
                val["prior"] != point["state"]
                or address(val) != key
                or val["usable"] != (val["lot"] in aligned)
                or val["hit"]
                and not val["usable"]
            ):
                raise ValueError("Incorrect comparison status")
            if val["usable"]:
                point["aligned"].append(i)
            if val["hit"]:
                if not point["matched"]:
                    new += 1
                    flags += int(point["state"] != "observed")
                point["matched"].append(i)
                matches += 1
        gain.append(
            dict(
                view=i,
                registered=len(aligned),
                matches=matches,
                additional=new,
                additional_flagged=flags,
            )
        )
    flagged = [item for item in items.values() if item["state"] != "observed"]
    unseen = [p for p in flagged if not p["matched"]]
    tasks = []
    for name in sorted(set(p["lot"] for p in unseen)):
        group = [p for p in unseen if p["lot"] == name]
        pos = next(i for i, v in enumerate(layout["lots"]) if v["id"] == name)
        a, b = layout["cuts"][pos : pos + 2]
        tasks.append(
            dict(
                lot=name,
                span_m=[a, b],
                slots=[p["id"] for p in group],
                levels=sorted({p["level"] for p in group}),
                reason="check unconfirmed openings"
                if any(p["aligned"] for p in group)
                else "no registered second view",
            )
        )
    totals = dict(
        openings=len(items),
        flagged=len(flagged),
        supported=sum(bool(t["matched"]) for t in items.values()),
        supported_flagged=len(flagged) - len(unseen),
        unsupported_flagged=len(unseen),
        hits_histogram=Counter(len(t["matched"]) for t in items.values()),
        views=gain,
    )
    return dict(points=list(items.values()), totals=totals, priorities=tasks)


def load_views(scan, layout, paths):
    records = []
    for folder in paths:
        report = read(folder / "report.json")
        key = report["inputs"]
        if (
            key["layout"] != sha256_file(layout)
            or key["scan"] != scan["key"]
            or key["detector"] != scan["weights"]
        ):
            raise ValueError("Comparison made against a different scan or layout")
        if "retake.png" not in report["files"] or any(
            Path(k).name != k or sha256_file(folder / k) != sha
            for k, sha in report["files"].items()
        ):
            raise ValueError("Retake image or measurements changed")
        records.append(report)
    return records


def check_guide(guide, layout):
    if guide["scan"] != layout["scan"] or guide["cuts"] != layout["cuts"]:
        raise ValueError("Guide is for a different wall")
    for item in layout["lots"]:
        i = int(item["id"][1:]) - 1
        data, _ = recipe(guide["houses"][item["id"]], item["width"], i)
        if data != item:
            raise ValueError("Guide and measured layout disagree")


def thumbnail(mat):
    ok, jpeg = cv2.imencode(".jpg", mat, [cv2.IMWRITE_JPEG_QUALITY, 94])
    if not ok:
        raise OSError("Cannot encode wall")
    return "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")


def safe_json(info):
    return json.dumps(info, separators=(",", ":"), allow_nan=False).replace(
        "<", r"\u003c"
    )


def bundle(scan, source, out, retake=()):
    record, plate, image, raw = evidence(scan)
    layout = source / "layout.json"
    wall = read(layout)
    if (
        wall.get("scan") != record["key"]
        or wall.get("source_sha256") != record["digest"]
    ):
        raise ValueError("Use the scan that produced this layout")
    extra = load_views(record, layout, retake)
    listing = support(wall, extra)
    report = dict(
        layout=sha256_file(layout),
        scan=wall["scan"],
        source=fields(wall),
        photos=[
            dict(digest=doc["inputs"]["photo"], **doc["inputs"]["credit"])
            for doc in extra
        ],
        **listing,
    )
    frames = [dict(photo=thumbnail(image), credits=fields(wall))]
    for doc, folder in zip(extra, retake, strict=True):
        view = cv2.imread(str(folder / "retake.png"))
        if view is None or view.shape != image.shape:
            raise ValueError("Retakes must cover the same image grid")
        frames.append(dict(photo=thumbnail(view), credits=doc["inputs"]["credit"]))
    guide_path = source / "guide.json"
    guide = read(guide_path) if guide_path.is_file() else None
    if guide is not None:
        check_guide(guide, wall)
    from .gables import profile

    data = dict(
        scale=wall.get("scale_basis"),
        contours={k: profile(k) for k in ("neck", "bell", "peak", "steps", "pediment")},
        minimum=MIN_CANAL_WIDTH,
        cuts=wall["cuts"],
        plate=plate.record(),
        frames=frames,
        guide=guide,
        review=report,
        issues=wall.get("issues", []),
        reviewed=wall.get("reviewed", []),
        grid=wall.get("method") == "edge grid",
        kit=record.get("kit"),
    )
    here = Path(__file__).parent
    template = (here / "desk.html").read_text()
    content = template.replace("@@SCRIPT@@", (here / "desk.mjs").read_text()).replace(
        "@@DATA@@", safe_json(data)
    )
    out.mkdir(exist_ok=True, parents=True)
    atomic_write_json(out / "evidence.json", report)
    atomic_write_bytes(out / "index.html", content.encode())
    print(report["totals"])
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("scan", type=Path)
    cli.add_argument("source", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--retake", type=Path, nargs="+", default=[])
    bundle(**vars(cli.parse_args()))
