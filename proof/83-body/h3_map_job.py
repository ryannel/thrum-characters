"""Prepare one missing rear prediction or check a return. No provider, upload or inference."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile, ZipInfo

import numpy as np

from h3_publish import bank, checked, h3, INDEX, ROOT
from h3_profile import ALL_BACK

# Public worker dependencies. h3.py provides digest, write and the model manifest
# imported by h3_setup. Only its "fields" bootstrap is needed. No ComfyUI server.
CODE = ("h3.py", "h3_setup.py", "h3_fields.py", "h3_colour.py", "h3-models.json", "h3-turn-models.json")
PACKAGES = ("numpy==2.5.5", "pillow==13.0.0", "requests==2.34.2", "safetensors==0.8.0",
            "scipy==1.18.1", "torch==2.16.0", "torchvision==0.29.2", "transformers==5.27.1")
REGIONS = {"full": dict(box=[0, 0, 5632, 8448], input=[1364, 2046], size=[682, 1023]),
           "_crop": dict(box=[1295, 1140, 4337, 5196], input=[1152, 1536], size=[768, 1024])}


def source(name):
    if name not in ALL_BACK:
        raise ValueError("Select a registered rear photograph")
    pins = bank.read(INDEX)["files"][name]
    r = checked(name, pins)
    if r["study"]["view"] != "rear" or r["size"] != REGIONS["full"]["box"][2:]:
        raise ValueError("Unexpected view or dimensions")
    # Keep the full graph, prompt and all other images on the controller.
    return dict(variant=name, study={"view": "rear"}, sha256=r["sha256"], extensions=r["extensions"])


def stage(receipt, home):
    name = receipt["variant"]
    if name not in ALL_BACK or any((ROOT / name / f).exists() for f in ("fields.npz", "fields.json")):
        raise ValueError("Check existing predictions before preparing work")
    image = (ROOT / name / "image.png").read_bytes()
    if hashlib.sha256(image).hexdigest() != receipt["sha256"]:
        raise ValueError("Original changed during staging")
    parts = {f: (h3.HERE / f).read_bytes() for f in CODE}
    parts["requirements.txt"] = ("\n".join(PACKAGES) + "\n").encode()
    parts[name + "/image.png"] = image
    parts[name + "/receipt.json"] = json.dumps(receipt, sort_keys=True).encode()
    home.mkdir(mode=0o700, parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=home) as fp:
        with ZipFile(fp, "w") as archive:
            for path, data in sorted(parts.items()):
                archive.writestr(ZipInfo(path), data)
        fp.flush()
        token = h3.digest(Path(fp.name))
        target = home / (token + ".zip")
        try:
            os.link(fp.name, target)
        except FileExistsError:
            if target.is_symlink() or h3.digest(target) != token:
                raise ValueError("Conflicting private packet")
    return target


def verify_return(receipt, folder):
    """Validate registration before a separate, explicit review and pinning step."""
    meta = bank.read(folder / "fields.json")
    path = folder / "fields.npz"
    if (meta["image"] != receipt["sha256"] or meta["models"] != receipt["extensions"]
            or meta["view"] != receipt["study"]["view"] or meta["regions"] != REGIONS
            or set(meta["seconds"]) != {"pose", "normal", "pointmap"}
            or any(not math.isfinite(t) or t < 0 for t in meta["seconds"].values())
            or meta["sha256"] != h3.digest(path)):
        raise ValueError("Wrong photograph, predictors, grids or field receipt")
    expected = {"pose": (63, 3)}
    for key, region in REGIONS.items():
        suffix = "" if key == "full" else key
        for task in ("normal", "pointmap"):
            expected[task + suffix] = (*region["size"][::-1], 3)
    with np.load(path, allow_pickle=False) as arrays:
        if sorted(arrays.files) != sorted(expected):
            raise ValueError("Missing or unexpected observation")
        for key, shape in expected.items():
            a = arrays[key]
            if a.shape != shape or a.dtype != np.float32 or not np.isfinite(a).all():
                raise ValueError("Invalid prediction " + key)
    return meta["sha256"]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("name", choices=ALL_BACK)
    action = cli.add_mutually_exclusive_group(required=True)
    action.add_argument("--plan", action="store_true")
    action.add_argument("--stage", action="store_true", help="Write one private packet to the local cache")
    action.add_argument("--check-return", type=Path, metavar="FOLDER", help="Read two files without publishing")
    args = cli.parse_args()
    receipt = source(args.name)
    print("Offline · zero renders, rentals, submissions or retries")
    print(ALL_BACK[args.name], receipt["sha256"])
    if args.check_return:
        print("Verified fields", verify_return(receipt, args.check_return))
    elif args.stage:
        print("Private packet", stage(receipt, ROOT.parent / "field-jobs"))
    else:
        print("Saved field files", [f for f in ("fields.npz", "fields.json") if (ROOT / args.name / f).exists()])
        print("One original PNG, minimal receipt, pinned setup and worker. No other guides.")
        print("On an authorised dedicated GPU, after checking the lease and installing requirements")
        print("python h3_setup.py fields")
        print("python h3_fields.py --standalone", args.name)
