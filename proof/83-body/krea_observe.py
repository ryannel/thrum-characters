"""On the private worker, measure previously verified camera frames with Sapiens 2."""

from pathlib import Path
import json
import sys
import time
import numpy as np
from PIL import Image
import torch
import requests
from h3_fields import measure, load, digest, LOCK, SERVER


def run(folder):
    spec = json.loads((folder / "cameras.json").read_bytes())
    if spec["models"] != digest(LOCK) or spec["observer"] != digest(Path(__file__)):
        raise ValueError("Check measurement versions")
    images = spec["images"]
    if not 1 <= len(images) <= 10:
        raise ValueError("Unexpected camera count")
    for v, row in images.items():
        path = folder / (v + ".png")
        if (
            not v.isalpha()
            or digest(path) != row["sha256"]
            or (folder / (v + ".npz")).exists()
        ):
            raise ValueError(v)
        with Image.open(path) as im:
            if list(im.size) != row["size"] or im.mode != "RGB":
                raise ValueError(path)
    queue = requests.get(SERVER + "/queue", timeout=10).json()
    if queue.get("queue_running") or queue.get("queue_pending"):
        raise ValueError("Inference is busy")
    requests.post(
        SERVER + "/free", json={"unload_models": True, "free_memory": True}, timeout=15
    ).raise_for_status()
    torch.manual_seed(707)
    elapsed = {}
    for task in ["normal", "pointmap"]:
        start = time.monotonic()
        processor, model = load(task)
        elapsed[task] = dict(load=round(time.monotonic() - start, 3))
        print("loaded", task, flush=True)
        for v, row in images.items():
            first = time.monotonic()
            data = {}
            with Image.open(folder / (v + ".png")) as photo:
                for name, part in row["regions"].items():
                    if task not in part["tasks"]:
                        continue
                    w, h = part["size"]
                    crop = photo.crop(part["box"])
                    if name == "body":
                        crop = crop.resize((1364, 2046), Image.Resampling.LANCZOS)
                    data[task + "_" + name] = measure(
                        processor, model, task, crop, (h, w)
                    )
            elapsed[task][v] = round(time.monotonic() - first, 3)
            print(v, task, elapsed[task][v], flush=True)
            temp = folder / (v + "-normals.npz")
            if task == "normal":
                np.savez(temp, **data)
            else:
                out = folder / (v + ".npz")
                with np.load(temp) as normal:
                    np.savez_compressed(out, **normal, **data)
                info = dict(
                    source=row["sha256"],
                    sha256=digest(out),
                    models=digest(LOCK),
                    plan=digest(folder / "cameras.json"),
                    seconds={k: d[v] for k, d in elapsed.items()},
                )
                (folder / (v + ".json")).write_text(json.dumps(info, indent=2))
        del processor, model
        torch.cuda.empty_cache()
    (folder / "timing.json").write_text(json.dumps(elapsed, indent=2))
    print("OBSERVED", flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
