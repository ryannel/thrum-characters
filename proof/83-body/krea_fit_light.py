"""Report illumination and fine mark checks offline, without rewriting photographs."""

import numpy as np
from PIL import Image
from krea_fit import ROOT, FACE, planned
from krea_fit_review import record, archive
from krea_review import neck_shade, exposure, distance
from krea_fill_audit import small_marks
from krea_cast_review import level, skin
from krea_tint import read, encode, exact, digest


def front(name):
    p = (FACE if name == "plain" else ROOT) / (name + ".png")
    row = read(p.with_suffix(".metrics"))
    if digest(p) != row["photo"]:
        raise ValueError("Check stored pixels")
    face = row["face"]
    if not face or face["pupil"] < 126:
        return None
    eyes = list(map(round, [*face["eyes"], face["pupil"]]))
    target = read(FACE / "plain.metrics")["face"]
    with Image.open(p) as photo:
        img = photo.convert("RGB")
        norm = level(img, face)
        return dict(
            landmarkGap=distance(target, face),
            pupil=face["pupil"],
            mouthRatio=round(face["mouth"] / face["pupil"], 4),
            cheekLight=exposure(img, eyes),
            chin=neck_shade(img, eyes),
            marks=small_marks(img, face),
            patchDetail=skin(norm),
            textureMean=round(float(np.mean([r["detailRMS"] for r in skin(norm)])), 4),
        )


def show(names):
    for n in names:
        if n != "plain" and not (ROOT / (n + ".metrics")).is_file():
            continue
        r = front(n)
        if r:
            print(
                n,
                r["pupil"],
                r["landmarkGap"],
                r["mouthRatio"],
                r["cheekLight"]["side"],
                r["chin"]["stop"],
                r["marks"]["counts"],
                r["textureMean"],
            )


def measurements(groups, names=None):
    data = planned()
    rows = {}
    scores = {}
    for n, info in data.items():
        if info["group"] not in groups or (names is not None and n not in names):
            continue
        rows[n] = record(n, info)
        row = read(ROOT / (n + ".metrics"))
        if any(row[k] != v for k, v in rows[n].items()):
            raise ValueError("Check measurements")
        if row["view"] == "front" and any("headfront" in f for f in row["inputs"]):
            scores[n] = front(n)
    if not rows or len(set(r["request"] for r in rows.values())) != len(rows):
        raise ValueError("Check receipts")
    if names is not None and set(names) != set(rows):
        raise ValueError("Incomplete diagnostic views")
    scores["plain"] = front("plain")
    return rows, scores


def finish(groups, name, notes, *, names=None, extras=None):
    rows, scores = measurements(groups, names)
    evidence = encode(scores)
    exact(ROOT / (name + ".light"), evidence, True)
    docs = {
        "Front-checks.json": evidence,
        "Readme.txt": (
            notes
            + "\n\nRead the original PNGs at full size. The graphs are ComfyUI API format. "
            "Inputs include synthetic range, pigment and mask images as specified per graph. "
            "Only the exposure records with head-on close views are compared in Front-checks.json. "
            "The reference key plain is the approved A1 facial design. The gap averages distances "
            "at 25 points in units of pupil spacing, after levelling. Relative intensity is in stops. "
            "Chin uses the darkest of twelve centre neck samples below the chin relative to the cheeks. "
            "This is a screening measurement, sensitive to pigment and anatomy. "
            "Marks count green-channel local minima above three contrast thresholds over the forehead and cheeks. "
            "They include noise and pores. All measures are sensitive to expression and head angle. "
            "No photo is a de-lit colour map or a normal map.\n"
        ).encode(),
    }
    docs.update(extras or {})
    archive(ROOT.parent / ("Orla-" + name + ".zip"), list(rows), rows, True, docs)
    return scores


def diagnostic():
    from collections import OrderedDict
    from urllib.parse import urlencode
    from krea_fit_model import diagnostic_names, grain, whole
    from krea_fit_ten import ORDER, LABELS, URL
    from krea_review import publish
    from krea_fit_points import run

    files = {}
    keys, names = {}, []
    for head, kind in ((True, "Head"), (False, "Figure")):
        files[kind] = diagnostic_names(head)
        paths = OrderedDict()
        stats = {}
        for view in ORDER:
            n = files[kind][view]
            row = read(ROOT / (n + ".metrics"))
            g = read(ROOT / (n + ".json"))
            expected = grain(view, 0.52, detail=False) if head else whole(view)
            expected["save"]["inputs"]["filename_prefix"] = n
            if (
                g != expected
                or row["view"] != view
                or row["photo"] != digest(ROOT / (n + ".png"))
                or len(row["inputs"]) != (2 if head else 3)
            ):
                raise ValueError("Check diagnostic camera " + n)
            filename = ROOT.name + "/" + n
            paths[LABELS[view]] = filename
            stats[filename] = row
            names.append(n)
        keys[kind] = publish("Orla • lighting diagnostic • " + kind, paths, stats)
    if len(set(names)) != 20:
        raise ValueError("Expected twenty observations")
    links = {
        v: URL
        + keys["Head"]
        + "&"
        + urlencode(dict(b=keys["Figure"], u=LABELS[v], v=LABELS[v], region="Fit"))
        for v in ORDER
    }
    key = encode(dict(views=files, viewer=links))
    exact(ROOT / "lighting-views.json", key, True)
    table = "\n".join(
        f"{v:16} {files['Head'][v]:24} {files['Figure'][v]}" for v in ORDER
    )
    info = (
        "Orla • diagnostic only • failed hair and lighting checks\n\n"
        "Camera           Head                     Figure\n" + table + "\n\n"
        "Each column holds one recipe across the ten cameras. The head and figure "
        "are independent samples using the same rig. The close frames use an analytic "
        "colour guide plus rendered depth. The full figures use the same camera directions "
        "with a different denoise schedule for the head. These are attempts to expose "
        "limits in light, hair and face control. Do not mix them into production references. "
        "Check the brow, outer eyelid, ear, underside of the jaw and seam over the temple. "
        "The scalp and freckles do not stay consistent and the model can invent hair."
    )
    run()
    marks = (ROOT / "projected-marks.json").read_bytes()
    info += (
        "\n\nProjected marks uses matching triangle coordinates over 13 camera pairs. "
        "The fine score is the green-channel correlation between camera views after "
        "a difference of Gaussian blurs with sigma 0.95 and 2.85 px. The coarse check "
        "uses 2 and 6 px. Best allows one translation up to four pixels per axis. "
        "Each region with 600 or more visible samples contributes once to the median. "
        "Poor agreement may include pose error and changed shadows as well as altered skin marks."
    )
    result = finish(
        ("grainpilot", "wholehead", "headseries", "bodyseries"),
        "hairless-review",
        info,
        names=names,
        extras={"views.json": key, "projected-marks.json": marks},
    )
    print(len(names), "diagnostic frames", list(result), links["rightquarter"])


if __name__ == "__main__":
    diagnostic()
