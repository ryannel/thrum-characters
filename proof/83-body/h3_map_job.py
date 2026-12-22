"""Prepare one missing rear prediction or check a return. No provider, upload or inference."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile, ZipInfo

from h3_field_return import PACKAGES, REGIONS, verify_return as check_maps

from h3_publish import bank, checked, h3, INDEX, ROOT
from h3_profile import ALL_BACK

# Public worker dependencies. h3.py provides digest, write and the model manifest
# imported by h3_setup. Only its "fields" bootstrap is needed. No ComfyUI server.
CODE = ("h3.py", "h3_setup.py", "h3_fields.py", "h3_colour.py", "h3-models.json", "h3-turn-models.json")


def verify_return(receipt, folder):
    return check_maps(receipt, folder, REGIONS)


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
