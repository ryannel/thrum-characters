"""Reproduce the two-build pose comparison from the saved low-resolution samples.

Never submit a graph. No input from a previous view or treatment of guides as
observations. The second sample of each camera must have its own execution.
"""

from argparse import ArgumentParser
from zipfile import ZipFile, ZipInfo

import numpy as np
from PIL import Image

from krea_camera import CAMERAS, VIEWS, verify
from krea_repeat import VIEWS10
from krea_trial import link
from krea_seed_guide import filename, check
from krea_seed_plan import staged, full
from krea_seed_review import get, rows, gallery
from krea_seed_export import difference, add_capture, verify_archive, present
from krea_switch import ROOT, INPUT, FIRST
from krea_review import bank, digest
from krea_series import native, replace
from krea_landmarks import measure, CHECK

NAMES = {"a": "fit", "b": "slim"}
PARTS = ("body", "head")
RUNS = ("one", "two")
PILOTS = ("cameras", "bodies", "reverse")
CHOICE = {"portrait": "faint", "figure": "figure"}


def sequences(pilot):
    if pilot:
        return {k: g for k, g in staged().items() if k in PILOTS}
    if bank.read(ROOT / "settings.json") != CHOICE:
        raise ValueError("Check chosen controls")
    return full(CHOICE)


def read_checked(groups):
    names = []
    for group, graphs in groups.items():
        for n, g in graphs.items():
            g["save"]["inputs"]["filename_prefix"] = n
            if g != bank.read(get(n).with_suffix(".json")):
                raise ValueError("Recipe changed " + n)
            names.append(n)
    records = rows(names)
    for group, graphs in groups.items():
        if any(records[n]["group"] != group for n in graphs):
            raise ValueError(group)
    return records


def pair(a, b, records):
    r, s = records[a], records[b]
    if (
        r["request"] == s["request"]
        or r["inputs"] != s["inputs"]
        or r["samplerCached"]
        or s["samplerCached"]
    ):
        raise ValueError("Need independent runs with the same inputs")
    graphs = []
    for n in (a, b):
        g = bank.read(get(n).with_suffix(".json"))
        if g.pop("save")["inputs"]["filename_prefix"] != n:
            raise ValueError(n)
        graphs.append(g)
    if graphs[0] != graphs[1]:
        raise ValueError("Inconsistent control")
    return difference(get(a), get(b))


def join(prefix, v, records):
    body, head = [prefix + k + v for k in PARTS]
    name = prefix + "join" + v
    output = get(name)
    if (
        output.with_suffix(".sent").exists()
        or v not in CAMERAS
        or prefix not in {r + c for r in RUNS for c in NAMES}
    ):
        raise ValueError("Check output name")
    with Image.open(get(body)) as b, Image.open(get(head)) as h:
        if b.size != (768, 1152) or h.size != (768, 960):
            raise ValueError("Check dimensions")
        rect = tuple(round(i * 768 / 5632) for i in native(v))
        x, y, a, d = rect
        inp = np.asarray(
            h.convert("RGB").resize((a - x, d - y), Image.Resampling.LANCZOS)
        )
        base = np.array(b.convert("RGB"))
    top = replace(base, v, inp, rect)
    Image.fromarray(base).save(output, compress_level=3)
    return dict(
        size=[768, 1152],
        photo=digest(output),
        focus=records[body]["focus"],
        joined=top,
        body=records[body]["photo"],
        head=records[head]["photo"],
    )


def series(groups, records):
    stats = {}
    urls = {}
    for group, graphs in groups.items():
        if list(graphs) != [group + v for v in CAMERAS]:
            raise ValueError("Camera order")
        urls[group] = gallery(group, dict(zip(VIEWS10, graphs)), records)
    comparisons = {}
    for c, kind in NAMES.items():
        for run in RUNS:
            prefix = run + c
            jobs = {prefix + "join" + v: join(prefix, v, records) for v in CAMERAS}
            stats.update(jobs)
            urls[prefix + "join"] = gallery(
                prefix + " joined", dict(zip(VIEWS10, jobs)), jobs
            )
        for k in PARTS + ("join",):
            pairs = {}
            for v in CAMERAS:
                left, right = [r + c + k + v for r in RUNS]
                pairs[v] = (
                    pair(left, right, records)
                    if k != "join"
                    else difference(get(left), get(right))
                )
            comparisons[c + k] = dict(
                byView=pairs,
                exact=sum(r["identical"] for r in pairs.values()),
                over8=sum(r["over8"] for r in pairs.values()),
            )
    links = {
        f"{c} {k}": link(urls["one" + c + k], urls["two" + c + k])
        for c in NAMES
        for k in PARTS + ("join",)
    }
    links.update(
        {
            f"builds {k}": link(urls["onea" + k], urls["oneb" + k])
            for k in PARTS + ("join",)
        }
    )
    links["low"] = link(urls["oneahead"], urls["twoahead"], "Fit", "Low L")
    links["face"] = present(urls["oneahead"], "Front")
    links["head transfer"] = link(urls["oneabody"], urls["oneajoin"], "Face", "Front")
    return dict(joins=stats, repeat=comparisons, keys=urls, urls=links)


def pilots(groups, records):
    keys = {
        g: gallery(g + " pilots", {n: n for n in names}, records)
        for g, names in groups.items()
    }
    urls = {
        n: present(keys["cameras"], n)
        for n in ("faintfront", "facefront", "faintlowleft")
    }
    urls["faintlowleft"] = urls["faintlowleft"].replace("region=Face", "region=Fit")
    return dict(keys=keys, urls=urls)


def measure_heads():
    out = {}
    for c, kind in NAMES.items():
        out[c] = measure("seed-" + c, {v: get("one" + c + "head" + v) for v in CHECK})
        out[kind] = measure(
            "seed-" + kind, {v: INPUT / filename(v, True, kind, "start") for v in CHECK}
        )
    return out


def projection(inputs):
    extras = {}
    for c, kind in NAMES.items():
        for head in (True, False):
            for v in CAMERAS:
                src = filename(v, head, kind, "start")
                if src in inputs:
                    mask = filename(v, head, kind, "projected")
                    extras[mask] = digest(INPUT / mask)
    return extras


NOTE = """Krea 2 Turbo · two controlled silhouettes · private experiments

The photographs are separate original Krea PNGs. The graphs contain all
prompts, seeds and denoise settings. Camera positions use yaw and elevation
in degrees. The frontal source of subject A is O 606, generated entirely
from text. The subject B source is an earlier Krea depth control. Neither
uses the supplied Ciara photograph. The body pose and proportions are
supplied by the two rigs. Agreement measures adherence to those guides.

The start images are posed projections. Guide images encode orientation and
depth for the public Anygles pose adapter. Projection masks represent the
strength of the source contribution to the initial guide. They do not
measure visibility, photographic evidence or coverage of observed skin.
The 512-pixel limit applies to the reference encoder.

The optional review images combine the separate low-res body and head
exposures at a fixed camera crop. Only compare with the raw photographs
beside them. Treat invented profile and scalp detail, garment edges, hands
and casts of light with particular care. These frames illustrate the pose
and have no approval for sculpting, texturing, normals or a design change.
"""


def package(pilot=False):
    a = check()
    b = verify("controlfront")
    groups = sequences(pilot)
    records = read_checked(groups)
    extra = pilots(groups, records) if pilot else series(groups, records)
    if not pilot:
        extra.update(landmarks=measure_heads(), shape=bank.read(ROOT / "shapes.json"))
    name = "pilots" if pilot else "turn"
    path = FIRST / ("Orla-Krea-seed-" + name + ".zip")
    sources = {"casto606": a, "controlfront": b}
    inputs = {}
    with ZipFile(path, "w") as z:
        z.writestr(ZipInfo("README.txt"), NOTE.encode())
        for n, r in sources.items():
            for ext, field in ((".json", "graph"), (".png", "photo")):
                p = FIRST / (n + ext)
                if digest(p) != r[field]:
                    raise ValueError(n)
                z.writestr(ZipInfo("origins/" + p.name), p.read_bytes())
            for key, sha in r["inputs"].items():
                p = FIRST / "inputs" / key
                if digest(p) != sha:
                    raise ValueError(key)
                z.writestr(ZipInfo("origins/" + key), p.read_bytes())
        for n, row in records.items():
            add_capture(z, n, row["group"], row, inputs)
        masks = projection(inputs)
        for items, folder in ((inputs, "conditioning"), (masks, "projection")):
            for n, sha in sorted(items.items()):
                if digest(INPUT / n) != sha:
                    raise ValueError(n)
                z.writestr(ZipInfo(folder + "/" + n), (INPUT / n).read_bytes())
        for n, row in extra.get("joins", {}).items():
            if digest(get(n)) != row["photo"]:
                raise ValueError(n)
            z.writestr(ZipInfo("review/" + n + ".png"), get(n).read_bytes())
        result = dict(
            angles={v: VIEWS[v] for v in CAMERAS},
            origins=sources,
            records=records,
            inputs=inputs,
            masks=masks,
            **extra,
        )
        proof = bank.encode(result)
        z.writestr(ZipInfo("evidence.json"), proof)
    (ROOT / (name + "-audit.json")).write_bytes(proof)
    verify_archive(path)
    return result


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--pilots", action="store_true")
    cli.add_argument("--geometry", action="store_true")
    args = cli.parse_args()
    if args.geometry:
        from krea_seed_geometry import evidence

        names = [r + c + "body" + v for r in RUNS for c in NAMES for v in CAMERAS]
        rows(names)
        (ROOT / "shapes.json").write_bytes(bank.encode(evidence()))
    else:
        package(args.pilots)
