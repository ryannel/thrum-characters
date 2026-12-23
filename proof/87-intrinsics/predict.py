"""Private Metal inference, strictly offline. Each sample has an independent receipt."""

from pathlib import Path
import numpy as np
from PIL import Image
import os, json, sys, time, hashlib

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
from fetch import ROOT, PINS
import torch
from diffusers import MarigoldIntrinsicsPipeline


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def run(task, names, challenge=False):
    for group, key, digest in json.loads((ROOT / "weights.json").read_text()):
        if group == task and sha(ROOT / group / key) != digest:
            raise ValueError(key)
    model = None
    for name in names:
        if name not in "mara ivar orla arun ren sanaa lev".split():
            raise ValueError(name)
        src = ROOT.parents[1] / "sources" / name / "front.png"
        folder = ROOT / name
        folder.mkdir(exist_ok=True)
        if challenge:
            src = folder / "challenge.png"
        dst = folder / (("challenge-" if challenge else "") + task + ".npz")
        meta = dict(
            source=sha(src), model=PINS[task], seed=842, steps=4, resolution=768
        )
        if dst.exists():
            if json.loads(str(np.load(dst)["meta"])) != meta:
                raise ValueError("Stale " + name)
            continue
        if model is None:
            model = MarigoldIntrinsicsPipeline.from_pretrained(
                str(ROOT / task),
                variant="fp16",
                use_safetensors=True,
                local_files_only=True,
                torch_dtype=torch.float16,
            ).to("mps")
            model.set_progress_bar_config(disable=True)
        start = time.monotonic()
        out = model(
            Image.open(src).convert("RGB"),
            processing_resolution=768,
            num_inference_steps=4,
            match_input_resolution=False,
            generator=torch.Generator(device="cpu").manual_seed(meta["seed"]),
        )
        fields = json.loads((ROOT / task / "model_index.json").read_text())[
            "target_properties"
        ]["target_names"]
        x = out.prediction
        if len(x) != len(fields) or not np.isfinite(x).all() or x.std() < 0.01:
            raise ValueError(x.shape)
        seconds = round(time.monotonic() - start, 3)
        temp = dst.with_suffix(".tmp.npz")
        np.savez(temp, **dict(zip(fields, x)), seconds=seconds, meta=json.dumps(meta))
        temp.replace(dst)
        print(name, task, x.shape, seconds, flush=True)


if __name__ == "__main__":
    for task in PINS:
        run(task, sys.argv[1:])
        if os.getenv("CHALLENGE") == "1":
            run(task, sys.argv[1:], True)
