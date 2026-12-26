"""Audit independent Krea cameras and export an offline review with no new sampling."""

from collections import OrderedDict
from urllib.parse import urlencode

import numpy as np
from PIL import Image
from krea_fit import ROOT, planned
from krea_fit_review import archive, record
from krea_fit_depth import RING, VIEWS
from krea_fit_repeat import matched
from krea_fit_contact import page
from krea_seed_export import difference
from krea_consistency import silhouette, overlap
from krea_review import edge_score, URL, publish
from krea_tint import read, digest, encode, exact

LABELS = {
    "rightquarter": "R 45",
    "right": "Right",
    "rear": "Rear",
    "profile": "Left",
    "quarter": "L 45",
    "front": "Front",
    "lowright": "Low R",
    "lowleft": "Low L",
    "topright": "Top R",
    "topleft": "Top L",
}
ORDER = (
    "rightquarter",
    "right",
    "rear",
    "profile",
    "quarter",
    "front",
    "lowright",
    "lowleft",
    "topright",
    "topleft",
)
OUTPUT = ROOT.parent / "Orla-two-ten-view-runs.zip"


def observations(name, data):
    r = record(name, data[name])
    row = read(ROOT / (name + ".metrics"))
    if any(row[k] != v for k, v in r.items()):
        raise ValueError("Check local provenance")
    if row["view"] not in LABELS or len(r["inputs"]) != 1:
        raise ValueError("Check guide")
    ((f, sha),) = r["inputs"].items()
    source = ROOT / "inputs" / f
    if digest(source) != sha:
        raise ValueError("Guide changed")
    with Image.open(ROOT / (name + ".png")) as photo, Image.open(source) as guide:
        if photo.size != guide.size or guide.mode != "L":
            raise ValueError("Guide mismatch")
        score = edge_score(photo.convert("RGB"), guide)
    yaw, tilt = VIEWS[row["view"]]
    return r, dict(
        angle=(yaw, -45 if f.startswith("studyfitdepthgentle") else tilt),
        outline=score,
        jointErrorPercentHeight=row.get("error"),
    )


def compare(first, second, rows, *, seed_change=False):
    matched(
        *[read(ROOT / (n + ".json")) for n in (first, second)], seed_change=seed_change
    )
    if (
        rows[first]["inputs"] != rows[second]["inputs"]
        or rows[first]["request"] == rows[second]["request"]
    ):
        raise ValueError("Check served inputs and distinct requests")
    p, q = [ROOT / (n + ".png") for n in (first, second)]
    raw = difference(p, q)
    with Image.open(p) as a, Image.open(q) as b:
        x, y = np.asarray(a.convert("RGB")), np.asarray(b.convert("RGB"))
    return dict(
        first=first,
        second=second,
        **raw,
        repeatMaskIoU=[
            overlap(silhouette(x, t), silhouette(y, t)) for t in (9, 14, 20)
        ],
    )


def set_link(prefix, title):
    names = OrderedDict((LABELS[v], ROOT.name + "/" + prefix + v) for v in ORDER)
    review = {
        path: read(ROOT / (path.split("/")[-1] + ".metrics")) for path in names.values()
    }
    return publish(title, names, review)


def links():
    keys = {
        p: set_link(p, title)
        for p, title in (
            ("dta0", "Orla proposal • first pass"),
            ("dta1", "Orla proposal • second pass"),
            ("dtb0", "Transfer adult • first pass"),
            ("dtb1", "Transfer adult • second pass"),
        )
    }

    def pair(a, b, v):
        return (
            URL
            + keys[a]
            + "&"
            + urlencode(dict(b=keys[b], u=LABELS[v], v=LABELS[v], region="Fit"))
        )

    return {
        k: {v: pair(a, b, v) for v in ORDER}
        for k, a, b in (
            ("orla", "dta0", "dta1"),
            ("other", "dtb0", "dtb1"),
            ("across", "dta0", "dtb0"),
        )
    }


def audit():
    data = planned()
    names = [n for n, info in data.items() if info["group"] == "tencheck"]
    if len(names) != 40:
        raise ValueError("Expected 40 jobs")
    rows = {}
    scores = {}
    for n in names:
        rows[n], scores[n] = observations(n, data)
    if len({r["request"] for r in rows.values()}) != len(rows):
        raise ValueError("Duplicate receipt")
    records = {}
    for who in ("a", "b"):
        pairs = {
            v: compare("dt" + who + "0" + v, "dt" + who + "1" + v, rows) for v in RING
        }
        records[who] = pairs
        print(
            who,
            "PNG matches",
            sum(p["identical"] for p in pairs.values()),
            "RGB exact",
            sum(p["maximum"] == 0 for p in pairs.values()),
            "worst mean error",
            max(p["meanAbsoluteRGB"] for p in pairs.values()),
        )
        print(
            "median/min guide IoU",
            np.round(
                np.percentile(
                    [scores[p["first"]]["outline"]["iou"][1] for p in pairs.values()],
                    [50, 0],
                ),
                4,
            ),
        )
    report = dict(pairs=records, measurements=scores, viewer=links())
    exact(ROOT / "ten-result.json", encode(report), True)
    labels = {v: LABELS[v] for v in ORDER}
    exact(ROOT / "ten-review.html", page(labels, report, rows, packed=False), True)
    docs = {
        "index.html": page(labels, report, rows, packed=True),
        "analysis.json": encode(report),
        "Readme.txt": (
            "Orla • Low-resolution camera study\n\nExtract all files and open index.html in your browser.\n\n"
            "DTA0, DTA1 are separate ten-camera runs for the provisional Orla design. DTB0, DTB1 are a second fictional adult. "
            "Each camera started from noise. Both people use seed 707. Folder names are lower case. "
            "Each contains a PNG, the readable prompt and its ComfyUI API graph. The matching synthetic depth inputs are in inputs. "
            "The graph uses only the depth adapter. The model manifests include the worker's other installed components.\n\n"
            "Read analysis.json for the intended angles, paired RGB errors and guide checks. The 3-element mask overlaps use colour thresholds 9, 14 and 20. "
            "A rough threshold can include shadows or miss a garment. The joint errors are computed only where the detector reports sufficient confidence. "
            "Small errors cannot prove a matching surface, lighting, hands or face. Each character uses a fixed proxy, so the generated outlines are correlated by construction. "
            "Reviews use two runs on the same warm A40. No geometry, texture, displacement or normals have been approved.\n"
        ).encode(),
    }
    archive(OUTPUT, names, rows, True, docs)
    return report


if __name__ == "__main__":
    audit()
