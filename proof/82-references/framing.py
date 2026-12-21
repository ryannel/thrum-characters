"""Separate camera centring from pose and shape error on unused front obliques."""

import argparse
import json
import cv2
import numpy as np
from bank import BANK, REVIEW, read, filehash, image, updating
from challenge import mesh
from depth.camera import Camera
from raster import raster
from refits import record, HOME
from reference_views import load
from sculpt.evidence import iou
from sculpt.store import Cache, encode


PALETTE = np.array(
    [[12, 19, 23], [255, 144, 74], [67, 198, 255], [165, 189, 190]], "uint8"
)
PAIRS = ("L 45", "R 45")


def bound(mask):
    y, x = np.nonzero(mask)
    return list(map(int, [x.min(), y.min(), np.ptp(x) + 1, np.ptp(y) + 1]))


def midpoint(mask, box):
    # Avoid the ears, jaw and shoulders. The median discounts occasional
    # isolated pixels and the nose on the near side of an oblique.
    _, y, _, h = box
    strip = mask[round(y + 0.03 * h) : round(y + 0.08 * h)]
    valid = strip.any(axis=1)
    if valid.sum() < 5:
        raise ValueError("Insufficient head rows")
    u = strip[valid]
    return (u.argmax(1) + u.shape[1] - 1 - u[:, ::-1].argmax(1)) * 0.5


def centre(observed, proxy):
    box = bound(observed)
    return round(
        float(np.median(midpoint(observed, box)) - np.median(midpoint(proxy, box))), 3
    )


def score(observed, projected):
    _, y, _, h = bound(observed)
    keep = slice(round(y + 0.16 * h), None)
    return dict(
        overall=round(iou(observed, projected), 5),
        below=round(iou(observed[keep], projected[keep]), 5),
        missed=int((observed & ~projected).sum()),
        outside=int((~observed & projected).sum()),
    )


def render(surface, cam, shape):
    h, w = shape
    return raster(cam.project(surface.xyz), surface.faces, w, h)[0] >= 0


def original(frame, channel):
    path = HOME / "review" / frame["images"][channel]
    if filehash(path) != path.stem:
        raise ValueError("Changed observation " + str(path))
    return cv2.imread(str(path))[:, :, ::-1]


def evaluate(name):
    f = REVIEW / "catalog.json"
    catalog = read(f)
    pointer = catalog[name]["contour"]["review"]
    wrapper = load(pointer)
    report = load(wrapper["report"])
    r = report["rough"]
    source = load(report["keys"]["contour"])
    if report["name"] != name or source["name"] != name:
        raise ValueError("Wrong set")
    cache = Cache(BANK, False)
    models = {
        k: record(r["models"][k]["key"]) for k in ("4-both", "rear6-both", "rear6-fit")
    }
    surfaces = {k: mesh(v) for k, v in models.items()}
    row = models["rear6-both"]
    frames = {}
    results = {}
    for i, angle in [(1, "L 45"), (7, "R 45")]:
        frame = row["frames"][i]
        if any(
            m["frames"][i]["name"] != angle
            or m["frames"][i]["used"]
            or m["frames"][i]["images"] != frame["images"]
            or m["frames"][i]["camera"] != frame["camera"]
            for m in models.values()
        ):
            raise ValueError("Need the same unused angle and nominal camera")
        observed = original(frame, "mask")[:, :, 0] > 128
        cam = Camera(**frame["camera"])
        fit = Camera(**r["cameras"][angle]["camera"])
        proxy = render(surfaces["4-both"], cam, observed.shape)
        shift = centre(observed, proxy)
        moved = Camera(cam.R, cam.scale, cam.offset + [shift, 0, 0])
        paths = {"colour": image(cache, original(frame, "source"))}
        scores = {}
        for label, surface in surfaces.items():
            results_for_model = {}
            for channel, camera in [
                ("nominal", cam),
                ("shift", moved),
                ("search", fit),
            ]:
                hit = render(surface, camera, observed.shape)
                stats = score(observed, hit)
                results_for_model[channel] = stats
                if channel == "nominal" and stats["overall"] != round(
                    models[label]["stats"]["views"][angle]["iou"], 5
                ):
                    raise ValueError("Original projection changed")
                if label == "rear6-both":
                    paths[channel] = image(
                        cache, PALETTE[2 * observed.astype("uint8") + hit]
                    )
            scores[label] = results_for_model
        results[angle] = dict(
            offsetPx=shift,
            zoom=round(fit.scale / cam.scale, 4),
            estimated=r["cameras"][angle]["search"]["angle"],
            scores=scores,
        )
        frames[angle] = dict(
            images=paths, box=bound(observed), thumb=source["frames"][angle]["thumb"]
        )
    data = dict(
        report=wrapper["report"],
        views=results,
        models={k: r["models"][k]["key"] for k in models},
    )
    row = dict(
        name=name,
        kind="body",
        size=source["size"],
        role="projection",
        stats={},
        inputs=source["inputs"],
        views=PAIRS,
        frames=frames,
        projection=data,
    )
    code = cache.blob(encode(row), "json").split(".")[0]
    with updating(f) as current:
        if current[name]["contour"].get("review") != pointer:
            raise ValueError("Set changed during camera check")
        current[name]["projection"] = dict(
            title="Camera centring · six views",
            key=code,
            kind="body",
            views=PAIRS,
            report=wrapper["report"],
        )
    return dict(key=code, **data)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("names", nargs="+")
    print(json.dumps({n: evaluate(n) for n in cli.parse_args().names}, indent=2))
