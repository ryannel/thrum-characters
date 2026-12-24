"""Run one source through TRELLIS.2 without waiting for the other nine cameras."""

import sys
import argparse
import subprocess
from pathlib import Path
import os

from cache100 import verify, digest, valid, photo, folder, ROOT, proof, read, write

sys.path.insert(0, str(ROOT / "proof/98-sculpt"))
from solid import STAGES, stage, pack


def start(src, tmp, part):
    from h3_outline import silhouette
    from h3_body import DIM
    import numpy as np
    from PIL import Image

    if part != "body":
        raise ValueError(part)
    k = src.parent.name
    image = proof(k)
    mask = silhouette(np.asarray(image.resize(DIM, Image.Resampling.LANCZOS)))
    return pack(image, mask, None, digest(src), "front", part, tmp)


def inspect(root, size):
    from prior import score, review

    bank = root / "solid" / ("body" + str(size))
    v, f = score.read(bank, size)
    info = score.stats(v, f)
    tri, fix = score.winding(v, f)
    print(info, fix, flush=True)
    view = bank / "audit.jpg"
    record = bank / "audit.json"
    if not record.exists():
        review(v, tri, "body", view)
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


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("keys", type=valid, nargs="+")
    cli.add_argument("--stage", choices=STAGES)
    cli.add_argument("--device", choices=("mps", "cpu"), default="mps")
    cli.add_argument("--size", choices=(512, 1024), type=int, default=512)
    args = cli.parse_args()
    args.parts = ["body"]
    os.environ.update(THRUM_OFFLINE="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    if args.stage:
        for key in args.keys:
            verify(key)
            stage(args, folder(key), photo(key), start)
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
            inspect(folder(key), args.size)
