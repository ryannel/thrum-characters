"""Read the fit split or a known rigid control and cache bidirectional matches.

This step never accesses a provider or requests a model download.
"""

import argparse
from time import monotonic
from PIL import Image
import numpy as np
from pathlib import Path
from cache100 import ROOT, verify, valid, read, write, photo
from inspection.records import checksum, signature
from matcher102 import load, runpair, release, ASSETS

BASE = ROOT / ".cache/review102"
CONFIG = ROOT / ".cache/review101/.roma"
ORDER = ("front", "low", "right45", "right", "left")
PAIRS = (
    ("front", "low"),
    ("front", "right45"),
    ("right45", "right"),
    ("front", "left"),
    ("low", "right45"),
    ("low", "left"),
    ("front", "right"),
    ("low", "right"),
)
EXTRA = (
    ("front", "left45"),
    ("left45", "left"),
    ("low", "left45"),
    ("left45", "right45"),
)
REF = ROOT / ".cache/review101/skullcheck3/pairs.json"


RELATED = ("aa", "ee", "bite", "labial")


def edges(inputs, extra=False):
    pairs = (*PAIRS, *EXTRA) if extra else PAIRS
    return tuple((a, b) for a, b in pairs if a in inputs and b in inputs)


def sources(subject, *, extra=False):
    if subject in RELATED:
        if extra:
            raise ValueError("Reserved action angles")
        from face_angles import bearings

        table = read(REF)
        labels = {}
        allowed = set(bearings(subject, None, False))
        for k in ORDER:
            if k not in allowed:
                continue
            bank = table["pairs"][k]["tests"]
            base = bank["neutral"]
            record = bank[subject]
            if (
                not record["reliable"]
                or not base["reliable"]
                or record["fixed_sha"] != base["fixed_sha"]
                or verify(record["live"])["sha"] != record["live_sha"]
            ):
                raise ValueError("Check registered action")
            labels[k] = photo(record["live"])
        if not edges(labels):
            raise ValueError("No compatible pairs")
        return labels
    if extra and subject == "smile":
        raise ValueError("Reserved smile")
    if subject in ("neutral", "smile"):
        table = read(REF)
        labels = {}
        for k in ORDER:
            base = table["pairs"][k]["tests"]["neutral"]
            side = "live" if subject == "neutral" else "fixed"
            if not base["reliable"] or verify(base[side])["sha"] != base[side + "_sha"]:
                raise ValueError("Check registered image")
            labels[k] = photo(base[side])
        if extra:
            from target import HOME

            spec = read(HOME / "angles/cameras.json")
            if (
                checksum(HOME / "angles/cameras.json") != table["cameras"]
                or verify("cleft45")["sha"] != spec["records"]["left45"]["photo"]
            ):
                raise ValueError("Check neutral calibration")
            labels["left45"] = photo("cleft45")
        return labels
    home = BASE / valid(subject)
    meta = read(home / "control.json")
    labels = {
        k: home / (k + ".png") for k in (*ORDER, "left45") if extra or k != "left45"
    }
    if not meta["known"] or any(
        checksum(p) != meta["frames"][k] for k, p in labels.items()
    ):
        raise ValueError("Stale control")
    return labels


def unreflect(data):
    result = {}
    for k, m in data.items():
        a = m[:, ::-1].copy()
        if k.startswith("warp_"):
            a[..., 0] *= -1
        elif k.startswith("precision_"):
            a[..., 0, 1] *= -1
            a[..., 1, 0] *= -1
        elif not k.startswith("overlap_"):
            raise ValueError("Check match semantics")
        result[k] = a
    return result


def pack(data, step):
    saved = {}
    for pair in ("AB", "BA"):
        v = data["warp_" + pair]
        h, w = v.shape[:2]
        if h != w or not 1 <= step <= 8 or h % step:
            raise ValueError("Check sampling stride")
        for key in ("warp", "overlap", "precision"):
            table = data[key + "_" + pair]
            saved[key + "_" + pair] = table[step // 2 :: step, step // 2 :: step].copy()
    return dict(**saved, grid=np.asarray([h, w, step]))


def run(
    tag,
    subjects,
    setting="base",
    stride=4,
    count=None,
    extra=False,
    reuse=None,
    reflect=False,
):
    if (
        len(set(subjects)) != len(subjects)
        or not subjects
        or (count is not None and not 1 <= count <= len(PAIRS))
    ):
        raise ValueError("Check sources")
    folder = BASE / valid(tag)
    folder.mkdir(exist_ok=True)
    t = monotonic()
    weights = None
    for name in subjects:
        inputs = sources(name, extra=extra)
        for a, b in edges(inputs, extra)[:count]:
            label = "_".join((name, a, b))
            archive = folder / (label + ".npz")
            receipt = archive.with_suffix(".json")
            src = dict(
                set=name,
                a=a,
                b=b,
                first=checksum(inputs[a]),
                second=checksum(inputs[b]),
                setting=setting,
                stride=stride,
            )
            if reflect:
                src["reflect"] = True
            if receipt.exists():
                old = read(receipt)
                if (
                    old["inputs"] != src
                    or old["sha"] != checksum(archive)
                    or old["env"]["models"] != ASSETS
                    or not old["env"]["bidirectional"]
                    or old["env"]["setting"] != setting
                ):
                    raise ValueError("Stale pair")
                continue
            if archive.exists():
                raise FileExistsError(archive)
            if reuse and (a, b) in PAIRS:
                p = folder / ("_".join((valid(reuse), a, b)) + ".npz")
                prior = read(p.with_suffix(".json"))
                if (
                    prior["inputs"] != dict(src, set=reuse)
                    or prior["sha"] != checksum(p)
                    or prior["env"]["models"] != ASSETS
                ):
                    raise ValueError("Check existing pair for reuse")
                archive.hardlink_to(p)
                write(
                    receipt,
                    dict(
                        prior,
                        inputs=src,
                        reuse=checksum(p.with_suffix(".json")),
                        seconds=0.0,
                    ),
                )
                continue
            if weights is None:
                weights, env = load(CONFIG, setting)
                print("loaded", env["device"], round(monotonic() - t, 2), flush=True)
            now = monotonic()
            with Image.open(inputs[a]) as x, Image.open(inputs[b]) as y:
                p, q = x.convert("RGB"), y.convert("RGB")
                if reflect:
                    p, q = [
                        v.transpose(Image.Transpose.FLIP_LEFT_RIGHT) for v in [p, q]
                    ]
                data = runpair(weights, p, q)
                if reflect:
                    data = unreflect(data)
            saved = pack(data, stride)
            with archive.open("xb") as file:
                np.savez(file, **saved)
            stat = dict(
                inputs=src,
                sha=checksum(archive),
                env=env,
                seconds=round(monotonic() - now, 3),
            )
            write(receipt, stat)
            print(
                label,
                stat["seconds"],
                np.quantile(saved["overlap_AB"], [0.5, 0.9, 0.99, 1.0]).round(3),
                flush=True,
            )
            del data, saved
            release()
    print(tag, round(monotonic() - t, 2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("subjects", nargs="+")
    cli.add_argument("--setting", choices=("fast", "base", "precise"), default="base")
    cli.add_argument("--count", type=int)
    cli.add_argument("--stride", type=int, choices=(1, 2, 4, 8), default=4)
    cli.add_argument("--extra", action="store_true")
    cli.add_argument("--reuse")
    cli.add_argument("--reflect", action="store_true")
    run(**vars(cli.parse_args()))
