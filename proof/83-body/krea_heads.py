"""Inspect the independently generated, fitted Krea heads. Private, offline only."""

from argparse import ArgumentParser
from zipfile import ZipFile, ZipInfo

import cv2
import numpy as np
from PIL import Image

from krea_aperture import proportions
from krea_camera import HOME, INPUT, CAMERAS, read, verify, VIEWS
from krea_refit import prepare
from krea_catalog import light, OUT, digest, bank
from krea_landmarks import direct
from krea_headlight import colour, silhouette
from krea_repeat import VIEWS10
from krea_review import report, distance, publish, TARGET
from krea_series import export, native
from krea_trial import link

PREFIX = "facecast"
WIDTH = 1600
SOURCE = "allownative"
LAYERS = ("raw", "soft", "colour", "original", "synthetic", "protection", "samples")
# Visible regions on the refitted 1600 px captures, scaled into the common
# 1280 px grid. The previous pilot crops put these over the cheek or chin.
OVERRIDE = {
    "profile": [(266, 801, 39, 45, 0), (172, 990, 56, 35, 22), (203, 1115, 71, 73, 0)],
    "right": [
        (1007, 809, 36, 36, 0),
        (1113, 994, 57, 38, -24),
        (1067, 1116, 75, 73, 0),
    ],
    "lowleft": [
        (492, 459, 86, 42, -30),
        (261, 648, 43, 59, 25),
        (323, 590, 96, 60, 27),
        (378, 676, 148, 69, -32),
    ],
    "lowright": [
        (789, 471, 91, 44, 28),
        (1035, 669, 30, 44, -18),
        (974, 607, 94, 58, -26),
        (926, 688, 153, 70, 30),
    ],
}


def prepare_one(v, verify_only=True):
    return prepare(
        v,
        prefix=PREFIX,
        body="cycle",
        w=WIDTH,
        eyes=SOURCE,
        denoise=0.385,
        steps=7,
        edge=640,
        trim=True,
        verify_only=verify_only,
    )


def blocks(rgb, valid):
    h, w = rgb.shape[:2]
    if min(h, w) < 64 or valid.shape != (h, w):
        raise ValueError("Check skin mask")
    y, x = (h % 64) // 2, (w % 64) // 2
    crop = np.s_[y : y + (h // 64) * 64, x : x + (w // 64) * 64]
    return light(rgb[crop], np.uint8(valid[crop]) * 255)


def possible(rgb, layers):
    """Interior skin away from the apertures, edges, costume and dark holes."""
    p = rgb.astype("f")
    selected = (
        silhouette(rgb)
        & (layers["protection"] == 0)
        & (p[:, :, 0] > p[:, :, 2] + 14)
        & (p[:, :, 1] > 75)
        & (p[:, :, 0] < 250)
        & (p[:, :, 0] > p[:, :, 1] + 5)
    )
    return cv2.erode(selected.astype("uint8"), np.ones((19, 19), "uint8")) > 0


def inspect(v):
    name = prepare_one(v)
    info = verify(name)
    src = HOME / (name + ".png")
    with Image.open(src) as im:
        rgb = np.array(im.convert("RGB"))
    if rgb.shape != (WIDTH * 5 // 4, WIDTH, 3):
        raise ValueError(name)
    graph = read(name)
    mask = graph["start"]["inputs"]["image"].removesuffix(".png") + "mask.png"
    layers, zones = colour(v, rgb, manual=OVERRIDE.get(v))
    if (layers["original"].astype(int) + layers["synthetic"]).max() > 256:
        raise ValueError("Pigment coverage")
    if v == "rear" and (layers["original"].any() or layers["protection"].any()):
        raise ValueError("Check rear projection")
    valid = possible(rgb, layers)
    layers["samples"] = np.uint8(valid) * 255
    entries = {}
    for layer in LAYERS:
        image = rgb if layer == "raw" else layers[layer]
        label = name if layer == "raw" else "studyhead" + layer + v
        sha = info["photo"] if layer == "raw" else export(label, image)
        entry = dict(name=label, photo=sha, size=list(image.shape[1::-1]))
        if layer == "raw":
            entry["graph"] = info["graph"]
        if layer in ("raw", "soft", "colour"):
            entry["skin"] = blocks(image, valid)
            if v == "front":
                entry["face"] = report(HOME / (label + ".png"), True)["face"]
                entry["gap"] = distance(report(TARGET, True)["face"], entry["face"])
                entry["proportions"] = proportions(Image.fromarray(image))
        else:
            entry["area"] = int((image > 127).sum())
        entries[layer] = entry
    print(
        v,
        {k: entries[k]["skin"].get("p05to95") for k in ("raw", "soft", "colour")},
        flush=True,
    )
    data = dict(
        capture=info,
        proxyMask=mask,
        maskSHA=digest(INPUT / mask),
        protected=zones,
        camera=list(VIEWS[v]),
        box=list(native(v)),
        layers=entries,
    )
    (OUT / ("nativehead-" + v + ".json")).write_bytes(bank.encode(data))
    return data


def group(items, layer):
    ids = {
        label: items[v]["layers"][layer]["name"] for label, v in zip(VIEWS10, CAMERAS)
    }
    rows = {
        items[v]["layers"][layer]["name"]: items[v]["layers"][layer] for v in CAMERAS
    }
    return publish("head " + layer, ids, rows)


NOTES = """Orla technical portraits · fitted Krea 2 Turbo camera experiment

Every image is a separate 1600 x 2000 exposure or its registered derivative.
The number before a name is a common camera index. Keep crop origins and
box coordinates when comparing directions. Front, diagonals, profiles,
underside and overhead all share an approximate posed head and body.

raw            Untouched Krea outputs. Use these for inspecting the generator.
soft           Review images with broad light reduced and shared pigmentation.
colour         Approximate skin colour study. Exclusions remain visible.
protection     Pixels near eyes, nostrils or lips with retained contrast.
samples        Broad interior skin test mask, excluding features and cloth.
original       Influence of the supplied facial skin signal, after projection.
synthetic      Influence of inferred pigment outside the frontal sample zones.

The masks are weights or test regions. A white sample does not certify albedo
or correspondence. Unseen marks are estimated in shared object coordinates.
Do not infer pores or displacement from the colour and soft layers. They
depend on the guide, as do the shape and the hidden views. This is separate
from the body sensor tests. The original signed design is unchanged.

Check facial shape and fine features in the raw photographs before use. The
low views include strong foreshortening. Calibration errors, hairlike strokes
and dark anatomical openings can survive. No layer has been approved for a
direct texture bake.
"""


def package(rebuild=False):
    items = {}
    inputs = {}
    seen = set()
    for v in CAMERAS:
        data = inspect(v) if rebuild else bank.read(OUT / ("nativehead-" + v + ".json"))
        name = PREFIX + v
        if data["capture"] != verify(name) or data["maskSHA"] != digest(
            INPUT / data["proxyMask"]
        ):
            raise ValueError("Changed capture " + name)
        uid = bank.read(HOME / (name + ".history"))["prompt"][1]
        if uid in seen or data["capture"]["samplerCached"]:
            raise ValueError("Repeated head")
        seen.add(uid)
        for k, r in data["layers"].items():
            if digest(HOME / (r["name"] + ".png")) != r["photo"]:
                raise ValueError("Changed layer " + k)
        items[v] = data
        inputs.update(data["capture"]["inputs"])
        inputs[data["proxyMask"]] = data["maskSHA"]
    keys = {layer: group(items, layer) for layer in LAYERS}
    links = [
        link(keys[a], keys[b], "Fit", v)
        for a, b, v in (
            ("raw", "soft", "Front"),
            ("soft", "colour", "L 45"),
            ("raw", "soft", "Low L"),
            ("raw", "soft", "Top R"),
            ("original", "synthetic", "Front"),
            ("protection", "samples", "R 45"),
        )
    ]
    result = dict(
        records=items,
        keys=keys,
        urls=links,
        landmarks=direct(PREFIX),
        source=dict(image=digest(TARGET), eyes=verify(SOURCE)["photo"]),
        inputs=inputs,
    )
    evidence = bank.encode(result)
    (OUT / "head-turn.json").write_bytes(evidence)
    path = HOME / "Orla-Krea-heads.zip"
    with ZipFile(path, "w") as archive:

        def add(key, payload):
            archive.writestr(ZipInfo(key), payload)

        add("README.txt", NOTES.encode())
        add("evidence.json", evidence)
        for idx, (v, item) in enumerate(items.items(), 1):
            k = f"{idx:02d}-{v}"
            # A JSON replay sorts dictionary keys. Use the same explicit order
            # for a fresh build and for a replay of previously verified layers.
            for layer in LAYERS:
                r = item["layers"][layer]
                add(
                    layer + "/" + k + ".png", (HOME / (r["name"] + ".png")).read_bytes()
                )
            add("graphs/" + k + ".json", (HOME / (PREFIX + v + ".json")).read_bytes())
        for n, sha in sorted(inputs.items()):
            if sha != digest(INPUT / n):
                raise ValueError("Input changed " + n)
            add("inputs/" + n, (INPUT / n).read_bytes())
    with ZipFile(path) as archive:
        if (
            len(archive.namelist()) != len(set(archive.namelist()))
            or archive.testzip() is not None
        ):
            raise ValueError("Corrupt export")
    print(path, path.stat().st_size, digest(path), flush=True)
    return result


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--inspect", nargs="+", choices=CAMERAS)
    cli.add_argument("--plan", action="store_true")
    cli.add_argument("--rebuild", action="store_true")
    args = cli.parse_args()
    if args.plan:
        print(" ".join(prepare_one(v, False) for v in CAMERAS))
    elif args.inspect:
        for v in args.inspect:
            inspect(v)
    else:
        package(rebuild=args.rebuild)
