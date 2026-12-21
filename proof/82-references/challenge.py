"""Rescore unchanged rough meshes on another generated sheet with one common camera search."""

import json
import cv2
import numpy as np
from bank import LOCK, filehash, read, sources, verify, image
from refits import HOME, record, compare
from depth.rays import View
from sculpt.evidence import foreground, iou, Camera, orbit
from sculpt.calibrate import search
from sculpt.store import Cache, atomic, encode, key
from sculpt.surface import Surface
from raster import raster

CAMERAS = [
    ("L 25", [(25, 0), (-25, 0)]),
    ("L 155 request", [(155, 0), (205, 0)]),
    ("High", [(0, 35)]),
    ("Low", [(0, -35)]),
]


def mesh(d):
    path = HOME / "review" / d["glb"]
    if filehash(path) != path.stem:
        raise ValueError("Different export")
    return Surface.reload(path)[0]


def score(surface, cam, mask):
    h, w = mask.shape
    hit = raster(cam.project(surface.xyz), surface.faces, w, h)[0] >= 0
    return dict(
        iou=round(iou(mask, hit), 5),
        missed=int((mask & ~hit).sum()),
        outside=int((hit & ~mask).sum()),
    )


def calibrate(proxy, mask, height, angle):
    y, x = np.nonzero(mask)
    scale = np.ptp(y) / (height * np.cos(np.deg2rad(angle[1])))
    center = [(x.max() + x.min()) * 0.5, (y.max() + y.min()) * 0.5, 0.0]
    cam = Camera(orbit(*angle), scale, center)
    target = View("check", cam, np.zeros(mask.shape, "f"), mask, foreground=mask)
    obs, info = search(target, angle, proxy)
    return obs.camera, dict(
        **info,
        start=list(angle),
        before=score(proxy, cam, mask)["iou"],
        after=score(proxy, obs.camera, mask)["iou"],
    )


def evaluate(trials, compact=None, derived=None):
    name, role = "orla", "fine-check"
    cache = Cache(HOME, False)
    spec = read(LOCK)[name][role]
    verify(name, role, spec)
    data = cv2.imread(str(sources(name, role)["colour"]))[:, :, ::-1]
    h, w = data.shape[:2]
    base = record(trials["8-relaxed"]["key"])
    if spec["parent"] != base["inputs"]["sheet"]:
        raise ValueError("Wrong parent")
    proxy = mesh(base)
    frames = []
    cameras = []
    for i, (label, angles) in enumerate(CAMERAS):
        crop = data[:, round(i * w / 4) : round((i + 1) * w / 4)]
        rgb = cv2.resize(
            crop, (round(w / 4 * 600 / h), 600), interpolation=cv2.INTER_AREA
        )
        mask = foreground(rgb)
        variants = [calibrate(proxy, mask, spec["height"], a) for a in angles]
        cam, info = max(variants, key=lambda v: v[1]["after"])
        frames.append(
            dict(
                name=label,
                camera=cam.record(),
                shape=list(mask.shape),
                angle=info["angle"],
                used=False,
                alignment=[m for _, m in variants],
                images=dict(
                    source=image(cache, rgb),
                    mask=image(cache, mask.astype("uint8") * 255),
                ),
            )
        )
        cameras.append((cam, mask))
    registration = key([spec, frames, base["glb"]])
    summary = dict(
        input=spec["files"]["colour"],
        proxy=base["glb"],
        search={f["name"]: f["alignment"] for f in frames},
        results={},
    )
    stages = (
        "4-strict",
        "4-both",
        "6-both",
        "front6-both",
        "rear6-both",
        "8-strict",
        "8-both",
        "8-relaxed",
        "8-fit",
    )
    pairs = [(label, trials[label]["key"]) for label in stages]
    if compact:
        if read(LOCK)["orla"]["half"]["parent"] != spec["parent"]:
            raise ValueError("The reduced fields refer to a different source")
        pairs.extend(("half-" + label, compact[label]["key"]) for label in stages)
    if derived:
        registry = read(LOCK)["orla"]
        if not compact or any(
            registry["halfplane"]["files"][k] != registry["half"]["files"][k]
            for k in ("colour", "depth")
        ):
            raise ValueError("Unmatched normal experiment")
        pairs.extend(("plane-" + label, derived[label]["key"]) for label in stages)
        pairs.extend(
            ("half-" + label, compact[label]["key"])
            for label in ("4-depth", "rear6-depth", "8-depth")
        )
    for label, original in pairs:
        d = record(original)
        if label.startswith("plane-"):
            d["stage"] = label
            d["label"] = "Derived · " + d["label"]
        if label.startswith("half-"):
            d["stage"] = label
            d["label"] = "4K · " + d["label"]
        surf = mesh(d)
        stats = {
            f["name"]: score(surf, cam, mask)
            for f, (cam, mask) in zip(frames, cameras, strict=True)
        }
        d["stats"]["views"] = stats
        d.update(
            subject="orla-camera-test",
            title="Orla · Extra cameras",
            registration=registration,
            calibration=registration,
            frames=frames,
            comparisonSheet=spec["files"]["colour"],
            outlineOnly=True,
            original=original,
            source="New predictions conditioned on the 8K sheet",
            decision="Geometry never saw these four views. All models use the same camera search on the eight-view relaxed hull. Framing uses the test silhouettes. The rear view appears reversed. No physical ground truth.",
        )
        code = cache.blob(encode(d), "json").split(".")[0]
        atomic(HOME / "review/catalog" / (code + ".json"), encode(dict(key=code)))
        summary["results"][label] = dict(
            key=code,
            mean=round(float(np.mean([v["iou"] for v in stats.values()])), 5),
            scores=stats,
        )
    return summary


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--half", action="store_true")
    parser.add_argument("--planes", action="store_true")
    args = parser.parse_args()
    counts = [4, 6, 8, "front6", "rear6"]
    print(
        json.dumps(
            evaluate(
                compare("orla", "fine", counts),
                compare("orla", "half", counts) if args.half or args.planes else None,
                compare("orla", "halfplane", counts) if args.planes else None,
            ),
            indent=2,
        )
    )
