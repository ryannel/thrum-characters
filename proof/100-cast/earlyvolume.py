"""Run one source through TRELLIS.2 without waiting for the other nine cameras."""

import sys
import argparse
import subprocess
from pathlib import Path
import os

from cache100 import (
    exact,
    verify,
    digest,
    valid,
    photo,
    folder,
    ROOT,
    proof,
    read,
    write,
)

sys.path.append(str(ROOT / "proof/98-sculpt"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from solid import STAGES, stage, pack, SEED


def start(src, tmp, part, *, legacy=False):
    from h3_outline import silhouette
    from h3_body import DIM
    import numpy as np
    from PIL import Image

    k = src.parent.name
    image = proof(k)
    if part == "head":
        from calipers import measure
        from portraits import capture

        rgb, mask, _ = measure(k)
        pose = np.zeros((3, 2))
        pose[1:3] = capture(k)["marks"][[468, 473], :2] * rgb.shape[1::-1] - 0.5
        return pack(image, mask, pose, digest(src), "portrait", part, tmp)
    if part != "body":
        raise ValueError(part)
    from calipers import person

    mask = (
        silhouette(np.asarray(image.resize(DIM, Image.Resampling.LANCZOS)))
        if legacy
        else person(k, DIM, image)
    )
    return pack(image, mask, None, digest(src), "front", part, tmp)


def inspect(root, size, part="body"):
    from prior import score, review

    bank = root / "solid" / (part + str(size))
    v, f = score.read(bank, size)
    info = score.stats(v, f)
    tri, fix = score.winding(v, f)
    print(info, fix, flush=True)
    view = bank / "audit.jpg"
    record = bank / "audit.json"
    if not record.exists():
        review(v, tri, part, view)
        write(
            record,
            dict(
                view=digest(view),
                mesh=digest(bank / f"mesh{size}.npz"),
                stats=info,
                winding=fix,
            ),
        )
    elif read(record)["view"] != digest(view) or read(record)["mesh"] != digest(
        bank / f"mesh{size}.npz"
    ):
        raise ValueError("Check existing audit")


def reuse_steps(source, target, size, part="body"):
    """Reuse only an identical, verified projection. Keep the final lock receipt."""
    previous = digest(target / "input.png")
    if previous != digest(source / "input.png"):
        raise ValueError("Different foreground or framing")
    steps = []
    for name in STAGES[1:]:
        data = source / f"{name}{size}.{'npz' if name == 'mesh' else 'safetensors'}"
        note = data.with_suffix(".json")
        meta = read(note)
        if (
            meta["stage"] != name
            or meta["size"] != size
            or meta["seed"] != SEED
            or meta["part"] != part
            or meta["input"] != previous
            or meta["output"] != digest(data)
        ):
            raise ValueError("Invalid cached shape chain")
        previous = meta["output"]
        steps.extend([data, note])
    for f in steps:
        exact(target / f.name, f.read_bytes())
    return previous


def cache(args, key):
    return folder(key) if args.head or args.legacy else folder(key) / "person"


def reuse(args):
    from target import HOME, RAW
    from cache100 import RUNS

    (key,) = args.keys
    lock = read(HOME / "lock.json")
    record = lock["portraits"]["rest"] if args.head else lock["frames"]["front"]
    if (
        RAW != RUNS
        or record["job"] != key
        or record["source"]["image.png"] != verify(key)["sha"]
    ):
        raise ValueError("Different front")
    args.stage = "prepare"
    if args.head:
        stage(args, init=lambda src, tmp, part: start(photo(key), tmp, part))
    else:
        stage(args)
    sub = Path("solid") / f"{args.parts[0]}{args.size}"
    source = cache(args, key) / sub
    target = HOME / sub
    if read(source / "input.json")["input"] != digest(photo(key)):
        raise ValueError("Unchecked capture")
    mesh = reuse_steps(source, target, args.size, args.parts[0])
    write(
        target / "reuse.json",
        dict(
            key=key,
            plate=digest(photo(key)),
            mesh=mesh,
            preflight=digest(source / "input.json"),
        ),
    )
    for name in STAGES[1:]:
        args.stage = name
        stage(args)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("keys", type=valid, nargs="+")
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--stage", choices=STAGES)
    group.add_argument("--reuse", action="store_true")
    cli.add_argument("--device", choices=("mps", "cpu"), default="mps")
    cli.add_argument("--size", choices=(512, 1024), type=int, default=512)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--head", action="store_true")
    mode.add_argument(
        "--legacy",
        action="store_true",
        help="Reproduce the earlier colour-based foreground comparison.",
    )
    args = cli.parse_args()
    args.parts = ["head" if args.head else "body"]
    os.environ.update(THRUM_OFFLINE="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    if args.reuse:
        reuse(args)
    elif args.stage:
        for key in args.keys:
            verify(key)
            from functools import partial

            stage(
                args, cache(args, key), photo(key), partial(start, legacy=args.legacy)
            )
    else:
        for step in STAGES:
            subprocess.run(
                [
                    sys.executable,
                    "-u",
                    str(Path(__file__)),
                    *sys.argv[1:],
                    "--stage",
                    step,
                ],
                check=True,
            )
        for key in args.keys:
            inspect(cache(args, key), args.size, args.parts[0])
