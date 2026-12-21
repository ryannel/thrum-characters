"""GPU-only observations for fully covered fictional figures. Raw predictions are never filled."""
import fcntl
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
import requests
import torch

from h3 import digest, write, SERVER
from h3_colour import spot, extra_mark, RIMS, detail_boxes

LOCK = Path("h3-turn-models.json")


def load(task):
    from transformers import (AutoImageProcessor, AutoModelForNormalEstimation,
                              AutoModelForPointmapEstimation, AutoModelForPoseEstimation)
    folder = Path("weights") / task
    auto = dict(normal=AutoModelForNormalEstimation, pointmap=AutoModelForPointmapEstimation,
                pose=AutoModelForPoseEstimation)[task]
    processor = AutoImageProcessor.from_pretrained(folder, local_files_only=True)
    model = auto.from_pretrained(folder, local_files_only=True, dtype=torch.float32).eval().to("cuda")
    return processor, model


def panels(img,joints=None):
    w, h = img.size
    item = img.resize((1364, 2046), Image.Resampling.LANCZOS)
    yield "", (0, 0, w, h), item, (1023, 682)
    box = tuple(round(v) for v in (w/2-h*.18, h*.135, w/2+h*.18, h*.615))
    upper = img.crop(box).resize((1152, 1536), Image.Resampling.LANCZOS)
    yield "_crop", box, upper, (1024, 768)
    if joints is not None:
        for suffix,box in detail_boxes(img.size,joints).items():
            native=img.crop(box)
            yield suffix,box,native,(1024,768)


@torch.inference_mode()
def measure(processor, model, task, img, shape):
    if task == "pose":
        boxes = [[[0., 0., float(img.width), float(img.height)]]]
        inputs = processor(img, boxes=boxes, return_tensors="pt").to("cuda")
        pred = processor.post_process_pose_estimation(model(**inputs), boxes=boxes)[0][0]
        xy = pred["keypoints"].cpu().numpy()[:63] / np.array(img.size)
        return np.column_stack([xy, pred["scores"].cpu().numpy().reshape(-1)[:63]]).astype("float32")
    inputs = processor(img, return_tensors="pt").to("cuda")
    outputs = model(**inputs)
    post = getattr(processor, "post_process_" + task + "_estimation")
    out = post(outputs, source_sizes=[img.size[::-1]], target_sizes=[shape])[0]
    value = out[{"normal": "normals", "pointmap": "pointmap"}[task]].permute(1, 2, 0).cpu().numpy()
    if not np.isfinite(value).all() or value.shape != (*shape, 3):
        raise ValueError(f"{task} output invalid")
    return value


def main(names, *, standalone=False):
    lock = open("gpu.lock", "a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if not names or not torch.cuda.is_available():
        raise ValueError("Supply at least one captured variant on a GPU")
    names = [Path(p) for p in names]
    records, arrays = {}, {}
    for folder in names:
        receipt = json.loads((folder / "receipt.json").read_bytes())
        if digest(folder / "image.png") != receipt["sha256"] or receipt["study"]["view"] == "sheet":
            raise ValueError("Expected one verified original")
        if (folder / "fields.json").exists() or (folder / "fields.npz").exists():
            raise FileExistsError(folder)
        if standalone and (len(names)!=1 or receipt.get("variant")!=folder.name
                           or receipt.get("extensions")!=digest(LOCK) or receipt["study"]["view"]!="rear"):
            raise ValueError("Check standalone rear job and model lock")
        records[folder] = dict(image=receipt["sha256"], models=digest(LOCK), regions={},
                               view=receipt["study"]["view"], seconds={})
        arrays[folder] = {}
    if not standalone:
        requests.post(SERVER + "/free", json={"unload_models": True, "free_memory": True}, timeout=15).raise_for_status()
    torch.manual_seed(12345)
    for task in ("pose", "normal", "pointmap"):
        start = time.monotonic()
        processor, model = load(task)
        print("Loaded", task, round(time.monotonic()-start, 2), flush=True)
        for folder in names:
            start = time.monotonic()
            record, data = records[folder], arrays[folder]
            with Image.open(folder / "image.png") as original:
                crops=folder.name in {"compact48","blend48","capture48_left45"} or folder.name.startswith("shot_")
                for suffix, box, img, shape in panels(original,data.get("pose") if crops else None):
                    record["regions"][suffix or "full"] = dict(box=box, size=shape[::-1], input=img.size)
                    data[task+suffix] = measure(processor, model, task, img, shape)
                    if task == "pose":
                        break
                    if suffix=="_crop" and record["view"] == "front":
                        # Negative control on clear abdomen. Only add an opaque mark to a copy.
                        # Preserve the local shading and use the exact same camera and pixel grid.
                        data[task+"_control"] = measure(processor, model, task, spot(img), shape)
                        if folder.name=="even48":
                            from h3_probe import signature
                            for kind,ratio in RIMS.items():
                                marked=extra_mark(img,kind)
                                cfg=dict(fraction=ratio,pixels=signature(marked))
                                if record.setdefault("rims",{}).setdefault(kind,cfg)!=cfg:
                                    raise ValueError("Mismatched paired control")
                                pred=measure(processor,model,task,marked,shape)
                                data[task+"_"+kind]=pred if task=="normal" else pred[:,:,2]
            record["seconds"][task] = round(time.monotonic()-start, 3)
            print(task, folder, record["seconds"][task], flush=True)
            if task == "pointmap":
                path = folder / "fields.npz"
                np.savez_compressed(path, **data)
                record["sha256"] = digest(path)
                write(folder / "fields.json", record)
                arrays[folder].clear()
        del model
        torch.cuda.empty_cache()
    print("FINISHED", flush=True)


if __name__ == "__main__":
    import argparse
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--standalone", action="store_true", help="Dedicated GPU with no image server")
    cli.add_argument("names", nargs="+")
    args = cli.parse_args()
    main(args.names, standalone=args.standalone)
