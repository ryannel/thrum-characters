"""Verify independent, small Krea photographs against the casting scripts offline."""

import re
from argparse import ArgumentParser
from urllib.parse import urlencode
from zipfile import ZipFile, ZipInfo

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from krea_a8 import HOME, TARGET, PORTRAIT, report, read, measure, bank, digest, URL
from krea_aperture import proportions
from krea_casting import LOOKS, build
from krea_review import publish

OUT = HOME / "series"
PICKS = [
    "casto606",
    "castu707",
    "castn707",
    "castaplain707",
    "casto701",
    "castw707",
    "castk707",
    "casth707",
    "castt707",
]


def exact(name, g):
    match = re.fullmatch(r"(?:cast|barecue)([a-z]+)(\d+)", name)
    if not match:
        raise ValueError("Not a casting graph")
    key, seed = match.groups()
    graph = build(LOOKS[key], int(seed))
    graph["save"]["inputs"]["filename_prefix"] = name
    if graph != g:
        raise ValueError("Check seed, prompt, sampler and image inputs")
    return key, int(seed)


def level(im, face, ipd=144):
    """Single similarity transform for comparison only. No local face alignment."""
    x, y = face["axis"]
    mat = np.array([[x, y], [-y, x]]) * (ipd / face["pupil"])
    offset = np.array([1.25, 1.25]) * ipd - mat @ face["eyes"]
    shape = round(ipd * 2.5), round(ipd * 3.125)
    return cv2.warpAffine(
        np.array(im), np.c_[mat, offset], shape, flags=cv2.INTER_LANCZOS4
    )


def skin(a, ipd=144):
    """Local intensity variation, inclusive of sensor noise and compression."""
    y = cv2.cvtColor(a.astype("float32"), cv2.COLOR_RGB2GRAY)
    fine = y - cv2.GaussianBlur(y, (0, 0), 2.3)
    areas = [
        (-0.29, -0.77, 0.29, -0.51),
        (-0.76, 0.245, -0.47, 0.5),
        (0.47, 0.245, 0.76, 0.5),
    ]
    out = []
    for box in areas:
        x, t, r, b = np.rint((np.array(box) + 1.25) * ipd).astype(int)
        cut = np.s_[t:b, x:r]
        out.append(
            dict(
                meanRGB=np.round(a[cut].mean((0, 1)), 2).tolist(),
                detailRMS=round(float(np.sqrt(np.mean(fine[cut] ** 2))), 3),
            )
        )
    return out


def describe(pic, row):
    face = row["face"]
    if face:
        row.update(
            roll=round(float(np.degrees(np.arctan2(*face["axis"][::-1]))), 2),
            skin=skin(level(pic, face)),
            proportions=proportions(pic),
        )
    return row


def verify(names):
    if digest(TARGET) != PORTRAIT or not names or len(set(names)) != len(names):
        raise ValueError("Check the original and trial list")
    info = measure(names)
    ref = bank.read(HOME / "results.json")["keys"]["target"]
    executed = set()
    for n, row in info.items():
        key, seed = exact(n, read(n))
        if row["inputs"] or row["samplerCached"] or row["size"] != [768, 960]:
            raise ValueError(n)
        request = bank.read(HOME / (n + ".history"))["prompt"][1]
        if request in executed:
            raise ValueError("Repeated sampler receipt")
        executed.add(request)
        row.update(
            seed=seed,
            variant=key,
            prompt=LOOKS[key],
            request=request,
            viewer=URL + ref + "&b=" + row["key"] + "&region=Face",
        )
        with Image.open(HOME / (n + ".png")) as photo:
            describe(photo.convert("RGB"), row)
    with Image.open(TARGET) as photo:
        source = describe(photo.convert("RGB"), report(TARGET, True))
    source.update(photo=PORTRAIT)
    return dict(concept=source, frames=info)


def compare(data, selections, path, *, aligned=True, ipd=130):
    keys = ("original", *selections)
    photos = []
    labels = []
    for k in keys:
        src = TARGET if k == "original" else HOME / (k + ".png")
        row = data["concept"] if k == "original" else data["frames"][k]
        with Image.open(src) as raw:
            p = raw.convert("RGB")
            if aligned:
                p = Image.fromarray(level(p, row["face"], ipd))
            else:
                p = p.resize(
                    (round(2.5 * ipd), round(3.125 * ipd)), Image.Resampling.LANCZOS
                )
        photos.append(p)
        labels.append(
            "Ciara"
            if k == "original"
            else row["variant"].upper() + "   " + str(row["seed"])
        )
    w, h = photos[0].size
    strip = Image.new("RGB", ((w + 4) * len(keys) - 4, h + 39), "#16191b")
    draw = ImageDraw.Draw(strip)
    font = ImageFont.load_default(size=17)
    for i, (p, title) in enumerate(zip(photos, labels)):
        x = i * (w + 4)
        strip.paste(p, (x, 0))
        draw.text((x + 10, h + 9), title, fill="#f3f5f4", font=font)
    strip.save(path)


README = """Krea 2 Turbo · text to image casting tests for Orla

These are independent 768 x 960 photographs, generated from text and noise.
No LoRA, input portrait, pose control, embedding, image initialization,
upscaling or postprocessing is present in any of the archived originals.
Every .json in graphs is an executable Comfy API graph. The name identifies
the prompt and seed. The supplied reference was used for visual direction
and for comparison after sampling. The camera trials are a separate study.

The standardized comparison rotates the whole photograph and matches the
distance between the pupils. The measurement is mean 2D landmark displacement
in units of eye spacing. Head direction and expression can change it.
It cannot measure identity or place the same freckles on a new subject.
The three skin patches cover forehead and cheeks. The residual after a
2.3-pixel blur includes both noise and real variation.
"""


def galleries(data, selections):
    rows = data["frames"]
    target = bank.read(HOME / "results.json")["keys"]["target"]
    captures = [
        n
        for n in rows
        if rows[n]["variant"] in {"x", "y", "z", "aa", "ab", "ac", "ad", "ae", "af"}
    ]
    pages = {
        "shortlist": selections,
        "portraits": [n for n in rows if n not in captures],
        "bare skin": captures,
    }
    out = {}
    for label, keys in pages.items():
        if not keys:
            continue
        names = {
            rows[k]["variant"].upper() + " " + str(rows[k]["seed"]): k for k in keys
        }
        if len(names) != len(keys):
            raise ValueError("Duplicated variant or seed")
        role = publish("Turbo " + label, names, rows)
        out[label] = (
            URL
            + target
            + "&"
            + urlencode(
                dict(b=role, u="Front", v=next(iter(names)), free=1, region="Face")
            )
        )
    return out


def package(data, selections):
    OUT.mkdir(exist_ok=True)
    data["viewers"] = galleries(data, selections)
    data["shortlist"] = selections
    evidence = bank.encode(data)
    (OUT / "casting.json").write_bytes(evidence)
    names = list(data["frames"])
    archive = HOME / "Orla-Turbo-text.zip"
    pairs = []
    for aligned, tag in [(False, "originals"), (True, "aligned")]:
        p = OUT / ("casting-" + tag + ".png")
        compare(data, selections[:3], p, aligned=aligned)
        pairs.append(p)
    with ZipFile(archive, "w") as z:

        def add(n, b):
            z.writestr(ZipInfo(n), b)

        add("README.txt", README.encode())
        add("measurements.json", evidence)
        add("comparison/Ciara.png", TARGET.read_bytes())
        for p in pairs:
            add("comparison/" + p.name, p.read_bytes())
        for key in sorted({v["variant"] for v in data["frames"].values()}):
            add("prompts/" + key + ".txt", (LOOKS[key] + "\n").encode())
        for n in names:
            add("graphs/" + n + ".json", (HOME / (n + ".json")).read_bytes())
            add("portraits/" + n + ".png", (HOME / (n + ".png")).read_bytes())
    with ZipFile(archive) as z:
        if len(set(z.namelist())) != len(z.namelist()) or z.testzip() is not None:
            raise ValueError("Check casting archive")
    print(len(names), archive, archive.stat().st_size, digest(archive), flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--show", nargs="+", default=PICKS)
    opts = cli.parse_args()
    names = sorted(
        p.stem
        for pattern in ("cast*.sent", "barecue*.sent")
        for p in HOME.glob(pattern)
    )
    package(verify(names), opts.show)
