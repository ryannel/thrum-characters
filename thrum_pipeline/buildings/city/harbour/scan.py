"""Retain local evidence, analytic projection and rectified boxes for manual review."""

from pathlib import Path
from time import perf_counter
import argparse
import cv2
import numpy as np
from .project import fit, Plate
from .detect import detect, network, projected, proposal_preview
from ..addresses import read
from ..compile import fingerprint
from ....receipts import atomic_write_json, sha256_file


def scan(config, weights, out):
    start = perf_counter()
    control = read(config)
    src = config.parent / control["image"]
    digest = sha256_file(src)
    if control["image_sha256"] != digest:
        raise ValueError("Check the original image hash")
    model_sha = sha256_file(weights)
    root = Path(__file__).parent
    key = fingerprint(
        [
            digest,
            control,
            model_sha,
            *[sha256_file(root / name) for name in ("project.py", "detect.py")],
            *[
                sha256_file(root.parent / "research" / name)
                for name in ("benchmark.py", "window_net.py")
            ],
        ]
    )
    cache = out / "evidence.json"
    if cache.exists():
        receipt = read(cache)
        if receipt["key"] != key or any(
            sha256_file(out / f) != h for f, h in receipt["files"].items()
        ):
            raise ValueError("Changed evidence. Use a new scan folder.")
        return receipt
    image = cv2.imread(str(src))
    if image is None:
        raise ValueError("Missing or unreadable photo")
    model = network(weights)
    load_s = perf_counter() - start
    out.mkdir(exist_ok=True, parents=True)
    raw = detect(image, control, model)
    np.save(out / "sensor.npy", raw, allow_pickle=False)
    plate, records = fit(image, control, raw)
    flat = plate.raster(image)
    cv2.imwrite(str(out / "wall.png"), flat)
    atomic_write_json(out / "plate.json", plate.record())
    sensor_s = perf_counter() - load_s - start
    final = projected(flat, plate, model)
    np.save(out / "windows.npy", final, allow_pickle=False)
    proposal_preview(flat, final, out / "detections.png")
    files = {
        k: sha256_file(out / k)
        for k in (
            "plate.json",
            "sensor.npy",
            "wall.png",
            "windows.npy",
            "detections.png",
        )
    }
    report = dict(
        key=key,
        digest=digest,
        weights=model_sha,
        controls=control,
        files=files,
        width_samples=records,
        startup_s=load_s,
        sensor_s=sensor_s,
        wall_s=perf_counter() - sensor_s - load_s - start,
        seconds=perf_counter() - start,
    )
    atomic_write_json(cache, report)
    return report


def evidence(folder):
    record = read(folder / "evidence.json")
    if any(
        sha256_file(folder / name) != value for name, value in record["files"].items()
    ):
        raise ValueError("Observation no longer matches its manifest")
    plate = Plate(**read(folder / "plate.json"))
    image = cv2.imread(str(folder / "wall.png"))
    raw = np.load(folder / "windows.npy", allow_pickle=False)
    return record, plate, image, raw


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config", type=Path)
    p.add_argument("weights", type=Path)
    p.add_argument("out", type=Path)
    r = scan(**vars(p.parse_args()))
    print({k: v for k, v in r.items() if k.endswith("_s") or k == "seconds"})
