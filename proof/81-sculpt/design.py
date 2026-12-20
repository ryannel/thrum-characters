"""Measure existing GLBs against the earlier private Orla sheet. No fitting."""

import argparse
import json
from pathlib import Path
import sys
import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))
from sculpt.store import Cache, atomic, encode, digest, key  # noqa: E402
from sculpt.surface import Surface  # noqa: E402
from sculpt.evidence import foreground, iou, Camera  # noqa: E402
from raster import raster  # noqa: E402
from measure import blob, mask  # noqa: E402

EXPECTED = "6b695980cc79d3fd24cd7305dd907e913b2864169d1c424d39b818e10dad183a"


def check(home, run, sheet):
    if digest(sheet.read_bytes()) != EXPECTED:
        raise ValueError("Different design sheet")
    bank = home / "review"
    cache = Cache(home, False)
    photos = cv2.imread(str(sheet))
    frames = []
    images = []
    summary = dict(sheet=EXPECTED, views={}, builds={})
    baseline = json.loads(blob(bank, run["builds"]["fit"] + ".json"))
    calibration = key(
        [baseline["calibration"], EXPECTED, digest(Path(__file__).read_bytes())]
    )
    for cell, i in enumerate((0, 2, 4, 6)):
        f = baseline["frames"][i]
        h, w = f["shape"]
        cam = Camera(**f["camera"])
        width = photos.shape[1] / 4
        crop = photos[:, round(cell * width) : round((cell + 1) * width)]
        y, x = np.nonzero(foreground(crop))
        # One translation and an isotropic height scale. No per-part warping.
        factor = 1.71 * cam.scale / np.ptp(y)
        offset = (
            cam.offset[:2]
            - factor * np.array([x.max() + x.min(), y.max() + y.min()]) / 2
        )
        matrix = np.column_stack([np.eye(2) * factor, offset])
        photo = cv2.warpAffine(crop, matrix, (w, h), borderValue=(255, 255, 255))
        fg = foreground(photo)
        name = f["name"]
        similarity = iou(fg, mask(bank, f))
        summary["views"][name] = dict(designVsNewOutline=similarity)

        def save(a):
            return cache.blob(cv2.imencode(".png", a)[1].tobytes(), "png")

        frames.append(
            dict(
                name=name,
                camera=f["camera"],
                shape=[h, w],
                angle=f["angle"],
                used=False,
                alignment=matrix.tolist(),
                newOutlineIoU=similarity,
                images=dict(source=save(photo), mask=save(fg.astype("uint8") * 255)),
            )
        )
        images.append((cam, fg))
    for stage in ["strict", "fit", "guided"]:
        original = run["builds"][stage]
        record = json.loads(blob(bank, original + ".json"))
        if record["calibration"] != baseline["calibration"]:
            raise ValueError("Unmatched cameras")
        blob(bank, record["glb"])
        mesh, _ = Surface.reload(bank / record["glb"])
        stats = {}
        for f, (cam, fg) in zip(frames, images, strict=True):
            hit = raster(cam.project(mesh.xyz), mesh.faces, *fg.shape[::-1])[0] >= 0
            stats[f["name"]] = dict(
                iou=iou(fg, hit),
                missed=int((fg & ~hit).sum()),
                outside=int((hit & ~fg).sum()),
            )
            summary["views"][f["name"]][stage] = stats[f["name"]]["iou"]
        record["stats"]["views"] = stats
        record.update(
            subject="orla-design",
            title="Design check",
            registration=calibration,
            calibration=calibration,
            frames=frames,
            comparisonSheet=EXPECTED,
            outlineOnly=True,
            original=original,
            source="Study 65 · portrait-guided Orla",
            decision="Separate design, centred and scaled to the same height. No depth or normals. Similar outlines cannot verify identity.",
        )
        k = cache.blob(encode(record), "json").split(".")[0]
        summary["builds"][stage] = k
        entry = {
            name: record[name]
            for name in (
                "subject",
                "title",
                "task",
                "stage",
                "label",
                "registration",
                "calibration",
            )
        }
        atomic(bank / "catalog" / (k + ".json"), encode(dict(entry, key=k)))
    return summary


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("runs", type=Path)
    cli.add_argument("--home", type=Path, default=ROOT / ".cache/sculpt81")
    cli.add_argument(
        "--sheet", type=Path, default=ROOT / "proof/65-body-study/sheet.png"
    )
    args = cli.parse_args()
    run = next(
        r
        for r in map(json.loads, args.runs.read_text().splitlines())
        if r["subject"] == "orla"
    )
    print(json.dumps(check(args.home, run, args.sheet), indent=2))
