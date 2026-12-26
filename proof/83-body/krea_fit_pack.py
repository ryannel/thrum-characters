"""Publish the A1 wardrobe study to the local viewer and verify retained copies."""

import argparse
from collections import OrderedDict
from urllib.parse import urlencode, parse_qs, urlsplit
from krea_fit import ROOT, FACE, HERE, account, PRIOR
from krea_fit_review import PIN, ALL, PICKS, archive, backup
from krea_tint import encode, digest, exact, read
from krea_spend import ledger
from krea_review import publish, URL


def audited(names):
    out = {}
    for n in names:
        stats = read(ROOT / (n + ".metrics"))
        if (
            digest(ROOT / (n + ".png")) != stats["photo"]
            or digest(ROOT / (n + ".json")) != stats["graph"]
        ):
            raise ValueError(n)
        out[n] = stats
    return out


def four_view_focus(size):
    """Keep the original sheet intact. Fit the full width and align the profile on zoom."""
    w, h = size
    if w <= h:
        raise ValueError("Check four-view dimensions")
    return {
        "Fit": [w / 2, h / 2, w * 1.03],
        "Face": [w / 8, 0.13 * h, 0.26 * h],
        "Torso": [3 * w / 8, 0.40 * h, 0.57 * h],
        "Neckline": [3 * w / 8, 0.305 * h, 0.25 * h],
        "Waist": [3 * w / 8, 0.415 * h, 0.28 * h],
        "Hips": [5 * w / 8, 0.53 * h, 0.36 * h],
        "Feet": [3 * w / 8, 0.915 * h, 0.20 * h],
    }


def view(names):
    rows = audited(names)
    for row in rows.values():
        if row["view"] == "sheet":
            row["focus"] = four_view_focus(row["size"])
    files = OrderedDict((n, ROOT.name + "/" + n) for n in names)
    key = publish(
        "A1 clothing study", files, {path: rows[n] for n, path in files.items()}
    )
    previous = read(HERE / "krea-variation.json")
    src = parse_qs(urlsplit(previous["links"]["plain"]).query)["b"][0]
    start = names[0]
    urls = {}
    for n in names:
        urls[n] = (
            URL + key + "&" + urlencode(dict(b=key, u=start, v=n, region="Fit", free=1))
        )
    urls["face"] = (
        URL
        + src
        + "&"
        + urlencode(dict(b=key, u="plain", v=start, region="Face", free=1))
    )
    return key, urls


def source_comparison():
    """Package verified prompts and actual low-resolution tests independently of a live lease."""
    from krea_fit_ciara import RECIPES, original_text
    from krea_fit_review import record

    tags = ("ciarafit", "buildfirst", "balance", "smallturn")
    docs = {f"Media-Lab/{k}.txt": original_text(k) for k in RECIPES}
    for k in RECIPES:
        exact(ROOT / "brief" / (k + ".txt"), original_text(k), True)
    data = {
        n: record(n, v) for tag in tags for n, v in read(ROOT / (tag + ".json")).items()
    }
    if len(data) != 16 or len({v["request"] for v in data.values()}) != len(data):
        raise ValueError("Check Ciara comparison")
    docs["Readme.txt"] = (
        "Orla A1 • full-length design review\n\n"
        "The Media-Lab folder contains the original C11 and C16 prompt text including negatives. "
        "These were read from the Ciara recipes in ryannel/media-lab at e7d006f8693d1c4ff3f399f59c155e5f07781137. "
        "The original lab checkpoint differs from this trial.\n\n"
        "Each lower-case folder has a Krea output, ComfyUI API graph and readable prompt. "
        "All 16 start from noise on vanilla Krea 2 Turbo, seed 707. "
        "L1 to L4 adapt the clothing, bun, face and body text to the relaxed C11 camera. "
        "M1 to M4 test different build descriptions at the start. "
        "J1 to J4 change only M1's opening phrase. No regional resizing is used here.\n\n"
        "X1 and X3 are prompt-only four-view tests. X2 and X4 add joint drawings and the public pose adapter. "
        "The adapter does not contain a character likeness. Copy the file in inputs to ComfyUI/input for those tests. "
        "Each sheet is one generated design image. Camera angles and measurements are uncalibrated. "
        "These are working alternatives for review. Approval and technical capture remain open.\n"
    ).encode()
    archive(ROOT.parent / "Orla-Ciara-45.zip", list(data), data, True, docs)


def feature_comparison():
    """Keep these exact experiments portable if the next design study changes."""
    from krea_fit_review import record
    from krea_fit_sheet import check

    tags = (
        "parts",
        "featurefirst",
        "featureonly",
        "plainturn",
        "taper",
        "rowtest",
        "localtext",
    )
    docs = {}
    data = {"j1": record("j1", read(ROOT / "balance.json")["j1"])}
    for tag in tags:
        for n, item in read(ROOT / (tag + ".json")).items():
            data[n] = record(n, item)
            if data[n]["size"] == [1344, 768]:
                docs["metrics/" + n + "-teal.json"] = encode(check(n, teal=True))
    for n in ("y1", "y3", "u1", "u2", "u3", "u4", "e0", "e1", "e2", "e3"):
        docs["metrics/" + n + "-profile.json"] = encode(check(n, side=True))
    if len(data) != 29 or len({v["request"] for v in data.values()}) != len(data):
        raise ValueError("Check feature study")
    docs["Readme.txt"] = (
        "Orla • Individual feature prompts on vanilla Krea 2 Turbo\n\n"
        "Each folder includes a generated PNG, readable prompt and its exact ComfyUI API graph. "
        "All use seed 707, 8 Euler steps and guidance 1.5. No image, custom character LoRA or pose adapter enters these graphs. "
        "The model manifest also lists the pose adapter installed on the worker for other experiments.\n\n"
        "J1 is the tall control. K1 to K4 add one phrase for the seat, bust, thighs or waist respectively. "
        "F0 to F3 vary the opening while retaining the later body text. "
        "A0, A1B, A2B and A3B drop that paragraph and test no positive feature, seat, bust or both. "
        "E0 to E3 test the same pattern as sheets without the body terms in the negative prompt. "
        "E4 to E7 add a waist, legs, arms or all three to E3.\n\n"
        "Y1 and Y3 introduce the layout first. Y2 and Y4 put the subject first. "
        "U1 to U3 keep the Y3 description and use a soft mask to add Y1 wording over the seat, bust or both. "
        "U4 uses stronger wording in both regions. All four are sampled from scratch with no geometric scaling.\n\n"
        "Each sheet is one model output. Each row in metrics records projected garment edges in image pixels, "
        "or a count of distinct teal clothing regions. These are comparison aids only. "
        "The photographs are for design review and contain shadows and view inconsistencies.\n"
    ).encode()
    archive(ROOT.parent / "Orla-parts-707.zip", list(data), data, True, docs)


def deliver(names, write):
    from zipfile import ZipFile
    from krea_fit_ciara import RECIPES, original_text

    totals = account(closed=True)
    worker = ledger(ROOT, require_closed=True)["leases"][0]
    rows = backup(False)
    if not names or len(set(names)) != len(names) or not set(names) <= rows.keys():
        raise ValueError("Check shortlist")
    data = audited(rows)
    for k, row in rows.items():
        if any(data[k][f] != v for f, v in row.items()):
            raise ValueError(k)
    key, urls = view(names)
    detail = encode({n: data[n] for n in rows})
    exact(ROOT / "summary.json", detail, write)
    guide = (HERE / "KREA-FIT-README.md").read_bytes()
    face = {
        "A1-portrait/selected" + ext: (FACE / ("plain" + ext)).read_bytes()
        for ext in (".png", ".json", ".txt")
    }
    extras = dict(face, **{"Readme.md": guide})
    for k in RECIPES:
        extras["Media-Lab/" + k + ".txt"] = original_text(k)
    with ZipFile(ROOT.parent / "Orla-three-controls.zip") as source:
        inputs = read(ROOT / "three-controls.json")
        for targets in inputs.values():
            for samples in targets.values():
                if not set(samples) <= set(names):
                    raise ValueError("Missing linked samples")
                for n in samples:
                    for ext in (".png", ".txt", ".json"):
                        if (
                            source.read(n + "/" + n + ext)
                            != (ROOT / (n + ext)).read_bytes()
                        ):
                            raise ValueError("Changed comparison " + n)
        extras["index.html"] = source.read("index.html")
        extras["edges.json"] = source.read("edges.json")
        if extras["edges.json"] != encode(inputs):
            raise ValueError("Check saved garment measurements")
    archive(PICKS, names, rows, write, extras)
    doc = dict(
        previous=PRIOR,
        face=digest(FACE / "plain.png"),
        worker=worker,
        totals=totals,
        models=digest(ROOT / "lease/krea.json"),
        versions=digest(ROOT / "camera-versions.txt"),
        signed=False,
        samples=len(rows),
        executed=len(rows),
        receipts=digest(ROOT / "receipts.json"),
        measurements=digest(ROOT / "summary.json"),
        trials=key,
        selected=names,
        links=urls,
        archive={
            p.name: dict(bytes=p.stat().st_size, sha256=digest(p)) for p in (ALL, PICKS)
        },
    )
    exact(PIN, encode(doc), write)
    print("Verified", len(data), "trials", digest(PIN), totals)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    action = cli.add_mutually_exclusive_group()
    action.add_argument("--view", nargs="+")
    action.add_argument("--ciara", action="store_true")
    action.add_argument("--parts", action="store_true")
    action.add_argument("--pin", nargs="+")
    args = cli.parse_args()
    if args.parts:
        feature_comparison()
    elif args.ciara:
        source_comparison()
    elif args.view:
        print(encode(view(args.view)[1]).decode())
    else:
        deliver(args.pin or read(PIN)["selected"], bool(args.pin))
