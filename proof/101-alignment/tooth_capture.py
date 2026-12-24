"""Cache all automatic point-prompt results from local crops, outside git."""

from pathlib import Path
import argparse
from time import monotonic
import numpy as np
from PIL import Image
from archive101 import CACHE, ROOT, encoder, FIT, VALIDATE
from inspection.records import signature, checksum
from inspection.sam import stamp
from inspection.crown_sampler import points, cache_predictions
from cast101 import sources
from mouth import measured, GROUPS, CACHE, read, infer
from cache100 import valid
from target import write, SUBJECT

ACTIONS = ("smile", "bite", "aa", "ee", "labial")


def images(records, source, split):
    if split == "fit":
        for name in FIT + VALIDATE:
            src = ROOT / f"sources/{name}/mouth-study.png"
            with Image.open(src) as f:
                rgb = np.array(
                    f.convert("RGB").resize((680, 383), Image.Resampling.LANCZOS)
                )
            yield name, rgb, None, 92.5 / 680, dict(
                actor=name, image=checksum(src), view="front", action="legacy"
            )
    src = CACHE / valid(source)
    entry = read(src / "probes.json")
    if (
        checksum(CACHE / valid(entry["model"]) / "receipt.json") != entry["calibration"]
        or entry["actor"] != SUBJECT.stem.lower()
    ):
        raise ValueError("Check calibration or actor")
    for s in sources(ACTIONS, records, reserve=split == "reserved"):
        prob, sup, code = measured(src, entry, s)
        e = {k: infer(prob, ids, sup.shape, sup) for k, ids in GROUPS.items()}
        yield s.action + "_" + s.bearing, s.rgb, e, s.plane.step, dict(
            actor=SUBJECT.stem.lower(),
            action=s.action,
            view=s.bearing,
            image=s.source,
            evidence=code,
        )


def capture(label, source="headoral2", records="angles", split="fit"):
    start = monotonic()
    out = CACHE / valid(label)
    out.mkdir(exist_ok=True)
    if (out / "capture.json").exists():
        raise FileExistsError(label)
    net = encoder(4)
    log = {}
    for name, rgb, e, step, row in images(records, source, split):
        parts = []
        for flip in (False, True):
            x = slice(None, None, -1 if flip else 1)
            img = rgb[:, x].copy()
            pos = points(img, step, None if e is None else e["enamel"].likely[:, x])
            file = out / (name + ("_flip" if flip else "") + ".npz")
            sha = cache_predictions(net, file, img, pos)
            parts.append(dict(file=file.name, hash=sha, seeds=len(pos), mirror=flip))
        log[name] = dict(info=row, crop=stamp(rgb), runs=parts, step=step)
        print(
            name, [a["seeds"] for a in parts], round(monotonic() - start, 1), flush=True
        )
    write(
        out / "capture.json",
        dict(
            version=net.version,
            records=records,
            source=source,
            split=split,
            cases=log,
            seconds=round(monotonic() - start, 2),
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("label")
    cli.add_argument("--records", default="angles")
    cli.add_argument("--source", default="headoral2")
    cli.add_argument("--split", choices=["fit", "reserved"], default="fit")
    capture(**vars(cli.parse_args()))
