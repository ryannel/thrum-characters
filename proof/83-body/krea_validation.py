"""Plan a controlled single-queue test on a fresh instance. Read-only replay by default."""

import argparse
from PIL import Image
import numpy as np
from krea_camera import HOME, CAMERAS, read, verify, INPUT, lock
from krea_portrait import write, edit
from krea_trial import OUT, bank, cached, pair, summarise
from krea_consistency import silhouette, overlap
from krea_project import prepare

# Models and adapter remain loaded across the two distinctly sampled sweeps.
# The same names for input files allow byte-for-byte graph comparison.
RECHECK = [p + v for p in ("cycle", "cycleb") for v in CAMERAS]
EYES = (
    "tracehd",
    "allowhd",
    "sparehd",
    "allowclear",
    "allownative",
    "allowdeep",
    "opentraced",
    "openallow",
    "openspare",
)
PHOTO = ("freshphoto", "freshclean", "freshgrain", "freshwan")


def reproduce(prefix, names):
    result = []
    for base in names:
        verify(base)
        g = read(base)
        graph = g["sampler"]["inputs"]
        if (
            graph["seed"] != 707
            or g["base"]["inputs"]["unet_name"] != "krea2_turbo_fp8_scaled.safetensors"
        ):
            raise ValueError("Check seed and model")
        write(prefix + base, g)
        result.append(prefix + base)
    return result


def portrait():
    """Reference-conditioned portrait sensor with a ladder of native resolutions."""
    for name, w, d, wan, steps in zip(
        PHOTO,
        (2048, 2048, 2048, 2560),
        (0.125, 0.155, 0.21, 0.115),
        (True, False, True, True),
        (6, 6, 6, 6),
    ):
        edit(
            name,
            read("a8gentle")["positive"]["inputs"]["text"],
            start="target",
            w=w,
            h=w * 5 // 4,
            denoise=d,
            wan=wan,
            steps=steps,
            plain=True,
        )
    return list(PHOTO)


def classify(prefix, baseline=RECHECK):
    checks = {}
    for name in baseline:
        repeat = prefix + name
        test = pair(name, repeat)
        test["adapterCached"] = ["adapter" in cached(run) for run in (name, repeat)]
        info = bank.read(HOME / (repeat + ".history"))
        test["timeMS"] = info["status"]["messages"][0][1]["timestamp"]
        checks[name] = test
    return checks


def sequential(prefix="fresh"):
    if bank.read(HOME / "camera-lease" / "krea.json") != lock() or bank.read(
        HOME / "validation-lease" / "krea.json"
    ) != lock(with_depth=True):
        raise ValueError("Wrong pinned software or model")
    versions = {}
    for name in ("camera", "validation"):
        content = (HOME / (name + "-versions.txt")).read_text().splitlines()
        versions[name] = [
            x
            for x in content
            if x.startswith(
                (
                    "torch==",
                    "numpy==",
                    "pillow==",
                    "transformers==",
                    "torchvision==",
                    "safetensors==",
                    "scipy==",
                    "comfy-kitchen==",
                    "comfy-aimdo==",
                )
            )
        ]
    checks = classify(prefix)
    mixed = {}
    for k in RECHECK:
        other = (
            "cyclebagain" + k[6:] if k.startswith("cycleb") else "cycleagain" + k[5:]
        )
        mixed[k] = dict(
            match=verify(other)["photo"] == checks[k]["first"]["photo"],
            adapterCached="adapter" in cached(other),
        )
    selected = [checks[n]["timeMS"] for n in RECHECK]
    if selected != sorted(set(selected)):
        raise ValueError("Different execution order")
    for p in HOME.glob("*.history"):
        data = bank.read(p)
        if selected[0] <= data["status"]["messages"][0][1]["timestamp"] <= selected[
            -1
        ] and p.stem not in {prefix + n for n in RECHECK}:
            raise ValueError("Another graph interrupted the sequence")
    rows = {
        root: summarise({v: checks[root + v] for v in CAMERAS})
        for root in ("cycle", "cycleb")
    }
    report = dict(
        sequence=prefix,
        first=checks,
        previous=mixed,
        software=versions,
        numbers=rows,
        matchedEnvironment=versions["camera"] == versions["validation"],
    )
    (OUT / (prefix + "-sequential.json")).write_bytes(bank.encode(report))
    print(rows, report["matchedEnvironment"], flush=True)
    return report


def pilot_summary(names):
    result = {}
    for name in names:
        info = verify(name)
        params = read(name)
        path = INPUT / params["start"]["inputs"]["image"]
        with Image.open(path) as a, Image.open(HOME / (name + ".png")) as b:
            x = np.asarray(a.convert("RGB"))
            y = np.asarray(b.convert("RGB"))
        if x.shape != y.shape:
            raise ValueError(name)
        k = overlap(silhouette(x), silhouette(y))
        result[name] = dict(
            **info, guideIoU=k, denoise=params["sampler"]["inputs"]["denoise"]
        )
        print(name, k, info["seconds"], flush=True)
    return result


def transition():
    """Keep the first sample in the comparison. Record the cache boundary."""
    cold = bank.read(OUT / "fresh-sequential.json")
    warm = bank.read(OUT / "warm-sequential.json")
    events = [source["first"][k] for source in (cold, warm) for k in RECHECK]
    stamp = [q["timeMS"] for q in events]
    if stamp != sorted(set(stamp)):
        raise ValueError("Check sequence order")
    for p in HOME.glob("*.history"):
        start = bank.read(p)["status"]["messages"][0][1]["timestamp"]
        if stamp[0] <= start <= stamp[-1] and p.stem not in {
            run + n for run in ("fresh", "warm") for n in RECHECK
        }:
            raise ValueError("Other request between contiguous sweeps")
    rows = {}
    for name in RECHECK:
        row = pair("fresh" + name, "warm" + name)
        if (
            row["first"] != cold["first"][name]["second"]
            or row["second"] != warm["first"][name]["second"]
        ):
            raise ValueError("Check comparison sources")
        rows[name] = row
    data = dict(
        cold=cold["numbers"],
        warm=warm["numbers"],
        repeat=summarise(rows),
        samples=rows,
        adapterStayedLoaded=[q["adapterCached"][1] for q in events],
    )
    (OUT / "fresh-warm.json").write_bytes(bank.encode(data))
    print(data["repeat"], flush=True)
    return data


def projected(
    other, body_prefix, *, prefix, eyes="", w=None, amount=None, views=CAMERAS
):
    if w is None:
        w = 1024 if other else 1280
    if amount is None:
        amount = 0.48 if other else 0.44
    names = []
    for v in views:
        names.append(
            prepare(
                prefix,
                v,
                other=other,
                w=w,
                body=body_prefix + v,
                amount=amount,
                eyes=eyes,
            )
        )
    return names


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--plan", action="store_true")
    cli.add_argument("--prefix", choices=["fresh", "warm"], default="fresh")
    args = cli.parse_args()
    if args.plan:
        print(" ".join(reproduce(args.prefix, RECHECK)))
        print(" ".join([*EYES, *portrait()]))
    else:
        sequential(args.prefix)
        if args.prefix == "warm":
            transition()
