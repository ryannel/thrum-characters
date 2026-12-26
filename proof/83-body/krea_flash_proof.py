"""Cross-check and pack separate stock Turbo and Anygles camera exposures offline."""

from zipfile import ZipFile, ZipInfo
from argparse import ArgumentParser

import numpy as np
from PIL import Image

from krea_camera import CAMERAS, VIEWS
from krea_consistency import silhouette, overlap
from krea_flash_plan import (
    choices,
    pilots,
    pose,
    selected,
    apertures,
    EXTRA,
    CUES,
    TURNS,
    COPPER,
    last_controls,
    copper,
)
from krea_flash_guide import key, make, INPUT, VIEWS as SHORT
from krea_heads import blocks
from krea_landmarks import measure, CHECK
from krea_latent_review import path, verify, gallery, prompt
from krea_latent_run import ROOT, check, LIMITS
from krea_review import digest, bank
from krea_repeat import VIEWS10
from krea_seed_checks import guard, high_frequency
from krea_seed_export import difference, present, verify_archive
from krea_seed_review import reception
from krea_switch import FIRST
from krea_trial import link

RUNS = ("photone", "phottwo")
GUARDED = ("lockone", "locktwo")
LABELS = dict(zip(CAMERAS, VIEWS10))


def receipts():
    plan = check(recreate=True)
    if len(plan) != sum(LIMITS.values()) or any(
        {p.stem for p in ROOT.glob("*." + e)} != set(plan)
        for e in ("sent", "history", "sha")
    ):
        raise ValueError("Check exposure count")
    result = {}
    seen = set()
    for n, r in plan.items():
        row = reception(n, r, directory=ROOT)
        if row["request"] in seen:
            raise ValueError("Repeated request id " + n)
        seen.add(row["request"])
        with Image.open(path(n)) as image:
            if image.size != (768, 960):
                raise ValueError(n)
            image.verify()
        result[n] = dict(**row, history=digest(path(n).with_suffix(".history")))
    print(len(result), "independent requests")
    return result


def selection():
    for k, n in (("choice", "clinic4"), ("extra", "lid63b")):
        if bank.read(ROOT / (k + ".json")) != dict(anchor=n):
            raise ValueError("Check anchor")
    final = bank.read(ROOT / "final.json")
    return final, selected(final["anchor"], final["pilot"])


def config(rebuild=False):
    final, params = selection()
    groups = {**pilots("clinic4"), **pilots("lid63b")}
    groups.update({run: {run + v: pose(v, *params) for v in CAMERAS} for run in RUNS})
    groups.update(apertures())
    groups.update(copper())
    groups.update(copper(red_selection()["pilot"]))
    checked = set()
    for group, graphs in groups.items():
        variants = CAMERAS if group in RUNS + GUARDED + TURNS else SHORT
        for v, (n, g) in zip(variants, graphs.items(), strict=True):
            g["save"]["inputs"]["filename_prefix"] = n
            if g != bank.read(path(n).with_suffix(".json")) or n != group + v:
                raise ValueError("Changed pose graph " + n)
            amount = variants_for(group, params)[2]
            if rebuild and (v, amount) not in checked:
                make(v, amount)
                checked.add((v, amount))
    return groups


def red_selection():
    choice = bank.read(ROOT / "redchoice.json")
    if choice["source"] != COPPER or choice["pilot"] not in (*CUES, "hybrid"):
        raise ValueError("Check seed 707")
    return choice


def variants_for(group, params):
    if group in TURNS:
        return last_controls(red_selection()["pilot"])
    return (
        params
        if group in RUNS
        else {**choices("clinic4"), **choices("lid63b"), **EXTRA, **CUES}[group]
    )


def pair(a, b, r):
    if (
        r[a]["inputs"] != r[b]["inputs"]
        or r[a]["request"] == r[b]["request"]
        or any(r[n]["samplerCached"] for n in (a, b))
    ):
        raise ValueError("Independent runs with the same guides needed")
    inputs = []
    for n in (a, b):
        g = bank.read(path(n).with_suffix(".json"))
        if g.pop("save")["inputs"]["filename_prefix"] != n:
            raise ValueError("Wrong result")
        inputs.append(g)
    if inputs[0] != inputs[1]:
        raise ValueError("Different controls")
    return difference(path(a), path(b))


def rgb(file):
    with Image.open(file) as im:
        return np.asarray(im.convert("RGB"))


def quality(n, v, amount):
    photo = rgb(path(n))
    mask = guard(v, photo)
    before = rgb(INPUT / key(v, "start", amount))
    guide = np.any(rgb(INPUT / key(v, "guide", amount)) > 0, axis=2)
    shared = mask & guard(v, before)
    stats = dict(
        coverage=int(mask.sum()),
        light=blocks(photo, mask),
        overlap={str(k): overlap(silhouette(photo, k), guide) for k in (9, 14, 20)},
        guide=blocks(before, shared),
        common=blocks(photo, shared),
        contrast=high_frequency(before, photo, shared),
    )
    if v in ("front", "quarter", "rightquarter"):
        roi = np.zeros_like(shared)
        roi[211:371, 258:494] = True
        stats["scalp"] = high_frequency(before, photo, shared & roi)
    return stats


def compare(groups, records, params):
    keys = {}
    extra = {}
    for group, graphs in groups.items():
        orders = CAMERAS if group in RUNS + GUARDED + TURNS else SHORT
        amount = variants_for(group, params)[2]
        listing = {}
        for v, n in zip(orders, graphs, strict=True):
            if (
                records[n]["camera"] != v
                or records[n]["group"] != group
                or records[n]["inputs"][key(v, "guide", amount)]
                != digest(INPUT / key(v, "guide", amount))
            ):
                raise ValueError("Camera or input mismatch " + n)
            listing[LABELS[v]] = n
            for role in ("edit", "projected"):
                k = key(v, role, amount)
                extra[k] = digest(INPUT / k)
            if group not in (RUNS[1], GUARDED[1], TURNS[1]):
                records[n]["sample"] = quality(n, v, amount)
        keys[group] = gallery(group + " heads", listing, records)
    a, b = RUNS
    diff = {v: pair(a + v, b + v, records) for v in CAMERAS}
    c, d = GUARDED
    veil = {v: pair(c + v, d + v, records) for v in CAMERAS}
    e, f = TURNS
    red = {v: pair(e + v, f + v, records) for v in CAMERAS}
    urls = dict(
        face=present(keys[a], "Front"),
        repeat=link(keys[a], keys[b]),
        low=link(keys[a], keys[b], "Fit", "Low R"),
        temple=link(keys["bald"], keys[a], "Fit", "L 45"),
        eyes=link(keys["plain"], keys[a], "Fit", "Low R"),
        strength=link(keys["grainlow"], keys["grainhigh"], "Fit", "Low L"),
        locked=link(keys[c], keys[d], "Fit", "Low L"),
        lockFace=present(keys[c], "Front"),
        lockTemple=link(keys[a], keys[c], "Fit", "L 45"),
        lockNose=link(keys["tone"], keys[c], "Fit", "Low R"),
        newFace=present(keys[e], "Front"),
        newPair=link(keys[e], keys[f], "Fit", "Front"),
        newLow=link(keys[e], keys[f], "Fit", "Low R"),
        newControl=link(
            keys[
                "cuepose"
                if red_selection()["pilot"] == "hybrid"
                else red_selection()["pilot"]
            ],
            keys[e],
            "Fit",
            "Low L",
        ),
        change=link(keys[c], keys[e], "Fit", "L 45"),
    )
    points = dict(
        camera=measure("flash-head", {v: path(a + v) for v in CHECK}),
        locked=measure("flash-lock", {v: path(c + v) for v in CHECK}),
        red=measure("flash-707", {v: path(e + v) for v in CHECK}),
        redStart=measure(
            "flash-707-source",
            {v: INPUT / key(v, "start", variants_for(e, params)[2]) for v in CHECK},
        ),
        starting=measure(
            "flash-source", {v: INPUT / key(v, "start", params[2]) for v in CHECK}
        ),
    )
    return dict(
        keys=keys,
        urls=urls,
        repeat=diff,
        guardedRepeat=veil,
        redRepeat=red,
        redChoice=red_selection(),
        extra=extra,
        landmarks=points,
        controls={**EXTRA, **CUES},
    )


NOTE = """Private camera tests, 768 x 960. Original Krea PNGs remain unmodified.

The first repeat pair uses photone and phottwo. The second pair, lockone and
locktwo, adds broad colour variation and nose and mouth protection. The tone
group only adds broad variation. The third pair redone and redtwo uses the
fresh 707 portrait for the smile, cheek, nose and centre of the eyes. Bare
eyelids, scalp and the conditioning image are from lid63b, seed 606. This
hybrid uses the 606 camera seeds and a lighter mask over the nostrils.
All groups use fixed cameras. The filenames
identify the camera and run. Short groups are deliberately included as controls.
Some have strong seams or distorted features. See evidence.json for every
request, chosen settings, files, guides and camera angles. All graphs start
from a posed image and condition on an orientation/depth image and one fixed
frontal image using community Anygles. The raw images used to build these
inputs are generated from text alone. The target supplied by the user was
seen only in review. No Media Lab character weights were used.

For ComfyUI, conditioning/ has the named PNGs referenced by the graphs.
The images ending in 'start' are invented proxies. The optional red channel
edit mask protects eye margins by reducing the local sampling intensity.
Projection strength in analysis/ expresses only a source contribution to the
guide. Neither it nor the added grain is a measurement of skin. Rear scalp
and estimated proportions are especially uncertain. The helper ZIP containing
raw portraits is Orla-Krea-text-latents.zip. Do not treat photographs or
analytical claims as measurements of albedo, exact anatomy or skin relief.
"""


def pack(rebuild=False):
    seen = receipts()
    groups = config(rebuild)
    final, params = selection()
    r = verify([n for group in groups.values() for n in group])
    if set(r) != {n for n, s in seen.items() if s["inputs"]}:
        raise ValueError("Check sequence")
    extra = compare(groups, r, params)
    inputs = {k: sha for item in r.values() for k, sha in item["inputs"].items()}
    extra["extra"] = {k: d for k, d in extra["extra"].items() if k not in inputs}
    original = bank.read(ROOT / "raw.json")["records"]
    sources = {n: original[n] for n in ("clinic4", "lookcolour606", "lid63b", COPPER)}
    evidence = dict(
        angles={v: VIEWS[v] for v in CAMERAS},
        records=r,
        choice=final,
        parameters=params,
        inputs=inputs,
        sources=sources,
        **extra,
    )
    proof = bank.encode(evidence)
    dest = FIRST / "Orla-Krea-camera-latents.zip"
    with ZipFile(dest, "w") as z:
        z.writestr(ZipInfo("README.txt"), NOTE.encode())
        z.writestr(ZipInfo("evidence.json"), proof)
        for n, row in {**sources, **r}.items():
            folder = "origins" if n in sources else row["group"]
            for ext, field in ((".json", "graph"), (".png", "photo")):
                p = path(n).with_suffix(ext)
                if digest(p) != row[field] or seen[n][field] != row[field]:
                    raise ValueError(n)
                z.writestr(
                    ZipInfo(folder + "/" + field + "s/" + p.name), p.read_bytes()
                )
            z.writestr(ZipInfo(folder + "/prompts/" + n + ".txt"), prompt(n).encode())
        for group, folder in ((inputs, "conditioning"), (extra["extra"], "analysis")):
            for n, sha in sorted(group.items()):
                if digest(INPUT / n) != sha:
                    raise ValueError(n)
                z.writestr(ZipInfo(folder + "/" + n), (INPUT / n).read_bytes())
    verify_archive(dest)
    (ROOT / "camera-proof.json").write_bytes(proof)
    return evidence


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--receipts", action="store_true")
    cli.add_argument("--guides", action="store_true")
    args = cli.parse_args()
    if args.receipts:
        receipts()
    else:
        pack(args.guides)
