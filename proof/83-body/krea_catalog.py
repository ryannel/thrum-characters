"""Audit the assembled individual exposures, share them in the reference viewer and archive them."""

import argparse
from zipfile import ZipFile, ZipInfo
import cv2
import numpy as np
from PIL import Image

from krea_camera import HOME, CAMERAS, VIEWS, project, verify
from krea_series import native, OUT, build, DIM
from krea_palette import observed
from krea_trial import publish_group, link, bank, digest
from krea_consistency import down, hull, silhouette

FRONT = dict(
    shape="shapeview", flat="flatview", colour="skincolour", eligible="eligible"
)
LABELS = dict(
    shape="02-shape", flat="01-soft", colour="03-colour", eligible="04-validity"
)
README = """Orla • Krea 2 Turbo • 23 December 2026 • private research

These are ten individual 5632 x 8448 camera frames, assembled from a
1408 x 2112 body image, native portrait passes and local refinement.
The number of pixels is a delivery grid. It does not imply a native
48 megapixel exposure or that each pixel is an independent measurement.

01-soft        soft, even review view. Use this for a first look.
02-shape       input for shape experiments, retaining shading and artifacts.
03-colour      broad light removed. A colour estimate for visual review.
04-validity    white permits experimental sampling from 03. Black is unknown.

Keep the original colour, normal and mask channels separate. The colour view
retains dark openings for readability. Its sampled area excludes the oblique
head, clothing and a margin at edges. Avoid baking any of these images as-is.
The oblique soft and colour views contain manually protected eye apertures,
lash corrections, and an estimated pigment layer shared across the crown.
Its position on the hidden scalp is inferred. The shape images omit that layer.

The single supplied portrait guides the front. Its two sides are not symmetric.
The body follows a shared, neutral Open hands guide in an opaque blue swimsuit.
The other nine poses are separately sampled using a common front. Tilt and yaw
are targets in the camera model. Landmarks and outline checks show disagreement,
especially near hands, toes and the chin in views from underneath. These are
proposals for inspection. No result has been promoted to signed geometry.
"""


def assemble(views, force=False):
    for v in views:
        if v == "front" or v not in CAMERAS:
            raise ValueError("Use krea_front.py for the reference portrait")
        jobs = bank.read(HOME / "windows" / ("cycle" + v + ".json"))["jobs"]
        absent = [k for k in jobs if not (HOME / (k + ".history")).exists()]
        if absent:
            print(v, len(absent), "windows pending", flush=True)
            continue
        if force or not (OUT / ("shape" + v + ".json")).exists():
            build(v)
        if force or not (OUT / ("colour" + v + ".json")).exists():
            observed(v)


def files(v):
    return FRONT if v == "front" else {k: k + v for k in FRONT}


def camera(v):
    c = project(v, False)[0]
    return dict(
        yawTilt=list(VIEWS[v]),
        rightUpNear=c.R.tolist(),
        scale=float(c.scale),
        offset=list(map(float, c.offset)),
        head=list(native(v)),
        size=list(DIM),
    )


def light(rgb, valid):
    """Stop range across 64px blocks almost completely within eligible skin."""
    if valid.shape != rgb.shape[:2] or np.any((valid != 0) & (valid != 255)):
        raise ValueError("Binary sample mask needed")
    shape = (rgb.shape[1] // 64, rgb.shape[0] // 64)
    if not all(s % 64 == 0 for s in rgb.shape[:2]):
        raise ValueError("Partial blocks")
    mass = cv2.resize(valid, shape, interpolation=cv2.INTER_AREA)
    use = mass == 255
    if not use.any():
        return dict(blocks=0)
    mean = cv2.resize(rgb, shape, interpolation=cv2.INTER_AREA)[use] / 255.0
    lin = np.where(mean <= 0.04045, mean / 12.92, ((mean + 0.055) / 1.055) ** 2.4)
    ev = np.log2(np.maximum(1e-6, lin @ [0.2126, 0.7152, 0.0722]))
    limits = np.percentile(ev, [5, 50, 95])
    return dict(
        blocks=int(len(ev)),
        p05to95=round(float(limits[2] - limits[0]), 4),
        limits=limits.round(4).tolist(),
        median=np.round(np.median(mean, axis=0) * 255, 1).tolist(),
    )


def inspect(v):
    names = files(v)
    info = {}
    if v == "front":
        ref = bank.read(HOME / "front" / "evidence.json")
        hashes = {
            k: ref["frames"][n]["sha256"] for k, n in FRONT.items() if k != "eligible"
        }
        hashes["eligible"] = ref["sha256"]["eligible.png"]
        shape = bank.read(HOME / "shapeview.review")
        tiles = shape["recipe"]["windows"]
        if len(tiles) != 19 or any(
            verify(n)["photo"] != q["photo"] for n, q in tiles.items()
        ):
            raise ValueError("Check front windows")
        info.update(
            base=verify("rigfull")["photo"],
            windows=len(tiles),
            front=digest(HOME / "front" / "evidence.json"),
        )
    else:
        source = bank.read(OUT / ("shape" + v + ".json"))
        colour = bank.read(OUT / ("colour" + v + ".json"))
        if source["shape"] != colour["source"] or source["tiles"]["missing"]:
            raise ValueError("Check shapes or window support")
        hashes = {k: colour["photos"][k] for k in ("flat", "colour")}
        hashes.update(eligible=colour["photos"]["mask"], shape=source["shape"])
        windows = bank.read(HOME / "windows" / ("cycle" + v + ".json"))
        if (
            source["base"] != verify("cycle" + v)["photo"]
            or source["detail"] != verify("detail" + v)["photo"]
        ):
            raise ValueError("Camera input changed")
        if set(windows["jobs"]) != set(source["tiles"]["records"]):
            raise ValueError("Changed coverage")
        checks = {}
        for name, row in source["tiles"]["records"].items():
            data = verify(name)
            if data["photo"] != row["photo"] or data["samplerCached"]:
                raise ValueError("Missing or cached window " + name)
            checks[name] = data["graph"]
        info.update(
            base=source["base"],
            join=source["join"],
            detail=source["detail"],
            windows=len(checks),
            rms=source["tiles"]["rms"],
            graphs=checks,
            support=source["tiles"]["support"],
        )
        for layer in ("projected", "borrowed", "repair", "revised"):
            if digest(HOME / (layer + v + ".png")) != colour["photos"][layer]:
                raise ValueError("Bad correction record")
    paths = {k: HOME / (n + ".png") for k, n in names.items()}
    for key, path in paths.items():
        if digest(path) != hashes[key]:
            raise ValueError("Incorrect bytes in " + str(path))
        with Image.open(path) as im:
            if im.size != DIM or im.mode != ("L" if key == "eligible" else "RGB"):
                raise ValueError("Check registration or channel")
    mask = np.array(Image.open(paths["eligible"]))
    x, y, a, b = native(v)
    count = int((mask > 0).sum())
    if v != "front" and (np.any(mask[y:b, x:a]) or count != colour["pixels"]):
        raise ValueError("Check sampling exclusions")
    if v == "front" and count != ref["usedPixels"]:
        raise ValueError("Bad front mask")
    info.update(names=names, sha256=hashes, camera=camera(v), samples=count, light={})
    # Hold the sample set constant across all three modalities.
    for layer in ("shape", "flat", "colour"):
        image = np.array(Image.open(paths[layer]))
        info["light"][layer] = light(image, mask)
        if layer == "shape":
            thumb = cv2.resize(image, (1408, 2112), interpolation=cv2.INTER_AREA)
        del image
    print(
        v,
        info["windows"],
        count,
        [r.get("p05to95") for r in info["light"].values()],
        flush=True,
    )
    return info, silhouette(thumb)


def review():
    records = {}
    masks = {}
    for v in CAMERAS:
        records[v], masks[v] = inspect(v)
    counts = sum(row["windows"] for row in records.values())
    if counts != 193:
        raise ValueError(f"{counts} native windows")
    keys = {}
    for layer in FRONT:
        rows = {}
        for v, r in records.items():
            n = r["names"][layer]
            rows[n] = dict(photo=r["sha256"][layer], size=list(DIM))
            if v == "front":
                src = "skincolour" if layer == "eligible" else n
                rows[n]["face"] = bank.read(HOME / (src + ".review"))["face"]
        keys[layer] = publish_group("krea-" + layer, list(rows), rows)
    urls = [
        link(keys[a], keys[b], reg, v)
        for a, b, reg, v in [
            ("shape", "flat", "Fit", "Front"),
            ("flat", "colour", "Face", "L 45"),
            ("shape", "flat", "Face", "Low L"),
            ("flat", "colour", "Face", "Low R"),
            ("shape", "flat", "Face", "Top R"),
            ("flat", "colour", "Face", "Rear"),
            ("shape", "flat", "Hand", "Front"),
            ("colour", "eligible", "Fit", "R 45"),
        ]
    ]
    # These are the actual assembled images at a common downsample, not
    # the ten unmodified bases and not just their common pose template.
    coverage = hull({v: down(m, 448) for v, m in masks.items()})[0]
    result = dict(
        records=records, keys=keys, urls=urls, windows=counts, coverage=coverage
    )
    (OUT / "catalog.json").write_bytes(bank.encode(result))
    print(urls[0], flush=True)
    return result


def pack(data, light_only=False):
    path = HOME / ("Orla-Krea-soft.zip" if light_only else "Orla-Krea-turn.zip")
    with ZipFile(path, "w") as archive:

        def add(location, contents):
            archive.writestr(ZipInfo(location), contents)

        note = (
            "This smaller archive contains only the soft review views. The full set has four layers.\n\n"
            if light_only
            else ""
        )
        add("README.txt", (note + README).encode())
        add("measurements.json", bank.encode(data))
        for i, v in enumerate(CAMERAS, 1):
            row = data["records"][v]
            for k, folder in LABELS.items():
                if light_only and k != "flat":
                    continue
                name = row["names"][k]
                p = HOME / (name + ".png")
                if digest(p) != row["sha256"][k]:
                    raise ValueError("Changed before export")
                add(
                    ("" if light_only else folder + "/") + f"{i:02}-{v}.png",
                    p.read_bytes(),
                )
            if not light_only and v != "front":
                for layer in ("projected", "borrowed", "repair"):
                    add(
                        f"05-head-masks/{i:02}-{v}-{layer}.png",
                        (HOME / (layer + v + ".png")).read_bytes(),
                    )
                add(
                    f"06-windows/{i:02}-{v}.json",
                    (HOME / "windows" / ("cycle" + v + ".json")).read_bytes(),
                )
                add(
                    f"06-windows/{i:02}-{v}-detail.json",
                    (OUT / ("shape" + v + ".json")).read_bytes(),
                )
    with ZipFile(path) as archive:
        if archive.testzip() is not None or len(set(archive.namelist())) != len(
            archive.namelist()
        ):
            raise ValueError("Check ZIP")
    print(path, path.stat().st_size, digest(path), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--assemble", nargs="*", help="Use all available views or list a subset"
    )
    cli.add_argument("--force", action="store_true")
    args = cli.parse_args()
    if args.assemble is not None:
        assemble(args.assemble or CAMERAS[1:], args.force)
    else:
        data = review()
        pack(data, True)
        pack(data)
