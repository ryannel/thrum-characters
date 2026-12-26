"""Pod-only registered surface observations on the covered Krea exposure."""

from pathlib import Path
import json
import sys
import time
import numpy as np
from PIL import Image
import torch
import requests
from h3_fields import measure, load, digest, LOCK, SERVER


def run(name, x, y, d):
    folder = Path(name)
    source = folder / "image.png"
    im = Image.open(source).convert("RGB")
    if (
        im.size != (5632, 8448)
        or digest(source) != (folder / "image.sha").read_text().strip()
    ):
        raise ValueError("Check full-resolution exposure")
    if (folder / "fields.json").exists():
        raise FileExistsError(name)
    requests.post(
        SERVER + "/free", json={"unload_models": True, "free_memory": True}, timeout=15
    ).raise_for_status()
    torch.manual_seed(707)
    # A full-height result and three independent samplings of exactly the same head.
    size = 3 * round(1.5 * d)
    top = max(0, round(y - 2.18 * d))
    box = (x - size // 2, top, x - size // 2 + size, top + round(size * 4 / 3))
    regions = {
        "full": (0, 0, *im.size),
        "_face": box,
        "_offset": (box[0] + 4, top + 4, box[2] + 4, box[3] + 4),
        "_soft": box,
        "_hand_l": (80, 2272, 1280, 3872),
        "_hand_r": (4352, 2272, 5552, 3872),
        "_foot_l": (1256, 6832, 2456, 8432),
        "_foot_r": (3176, 6832, 4376, 8432),
    }
    record = dict(
        image=digest(source), models=digest(LOCK), regions={}, view="front", seconds={}
    )
    data = {}
    for task in ("normal", "pointmap"):
        start = time.monotonic()
        processor, model = load(task)
        for key, b in regions.items():
            w, h = (682, 1023) if key == "full" else (768, 1024)
            crop = im.crop(b)
            if key == "full":
                crop = crop.resize((1364, 2046), Image.Resampling.LANCZOS)
            if key == "_soft":
                crop = crop.resize(
                    (crop.width // 4, crop.height // 4), Image.Resampling.LANCZOS
                ).resize(crop.size, Image.Resampling.LANCZOS)
            record["regions"][key] = dict(
                box=list(b), size=[w, h], input=list(crop.size)
            )
            data[task + ("" if key == "full" else key)] = measure(
                processor, model, task, crop, (h, w)
            )
        record["seconds"][task] = time.monotonic() - start
        print(task, record["seconds"][task], flush=True)
        del processor, model
        torch.cuda.empty_cache()
    np.savez_compressed(folder / "fields.npz", **data)
    record["sha256"] = digest(folder / "fields.npz")
    (folder / "fields.json").write_text(json.dumps(record, indent=2))


if __name__ == "__main__":
    run(sys.argv[1], *map(int, sys.argv[2:]))
