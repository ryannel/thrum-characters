"""Private, explicitly named measurements from the Orla E performance study."""

from pathlib import Path
import sys
import os
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "98-sculpt"))
os.environ.update(THRUM_OFFLINE="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
from target import HOME, read, write, digest, ROOT  # noqa: E402

BANK = HOME / "performance"
ANCHOR = "shape3/frame-front-reference.png"
REF = "f4ea63133807b9b4b2755b8ebd0bf19062cc7f00f35a9f32a960b97154e45749"
INITIAL = "contour4Skin"
SCULPT = "contour4"
BASIC = ("rest", "smileV1", "sadV1")


def path(key):
    if not key.isidentifier():
        raise ValueError("Check capture key")
    origin = HOME / ANCHOR
    if digest(origin) != REF:
        raise ValueError("Unexpected resting frame")
    if key == "rest":
        return origin
    file = BANK / key / "image.png"
    rec = read(file.parent / "receipt.json")
    if (
        rec["input_sha"] != REF
        or rec["lock"] != digest(HOME / "lock.json")
        or digest(file) != rec["sha"]
    ):
        raise ValueError(f"Stale capture {key}")
    return file


def photo(key):
    with Image.open(path(key)) as fd:
        return fd.convert("RGB")


def save_array(file, meta, **data):
    if file.exists() or file.with_suffix(".json").exists():
        raise FileExistsError(file)
    file.parent.mkdir(exist_ok=True, parents=True)
    part = file.with_suffix(".part")
    with part.open("wb") as fd:
        np.savez(fd, **data)
    part.replace(file)
    write(file.with_suffix(".json"), dict(meta, sha256=digest(file)))


def measurement(key, what):
    p = BANK / key / (what + ".npz")
    rec = read(p.with_suffix(".json"))
    if rec["source"] != digest(path(key)) or rec["sha256"] != digest(p):
        raise ValueError(f"Stale measurement {p}")
    with np.load(p, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


__all__ = [
    "HERE",
    "HOME",
    "ROOT",
    "BANK",
    "BASIC",
    "ANCHOR",
    "INITIAL",
    "SCULPT",
    "REF",
    "read",
    "write",
    "digest",
    "np",
    "Image",
    "path",
    "photo",
    "save_array",
    "measurement",
]
