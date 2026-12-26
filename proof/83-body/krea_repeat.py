"""Audit independent Krea requests, their replays and their calibrated outlines."""

import numpy as np
from PIL import Image
from krea_camera import HOME, CAMERAS, VIEWS, read
from krea_consistency import pose, study, verify, bank, silhouette, overlap
from krea_open import LABELS
from krea_review import publish, URL, report

OUT = HOME / "series"
GROUPS = ("cycle", "cycleb")
VIEWS10 = LABELS[: len(CAMERAS)]


def execution(name):
    proof = verify(name)
    if proof["samplerCached"]:
        raise ValueError(f"{name} reused its samples")
    history = bank.read(HOME / (name + ".history"))
    g = read(name)
    if g.pop("save")["inputs"]["filename_prefix"] != name:
        raise ValueError(name)
    if g["base"]["inputs"]["unet_name"] != "krea2_turbo_fp8_scaled.safetensors":
        raise ValueError("Checkpoint changed")
    return proof, history["prompt"][1], g


def pair(name, repeat, allow_swap=False, *, mapped=None):
    a, id_a, first = execution(name)
    b, id_b, second = execution(repeat)
    if allow_swap or mapped is not None:
        # A separately sampled body controls its own separate head pass.
        # The source pixels can change. Keep that change in the audit.
        left = first["start"]["inputs"]["image"]
        right = second["start"]["inputs"]["image"]
        if mapped is not None:
            if (
                allow_swap
                or left == right
                or (left, right) != mapped
                or not all(f.startswith("studymapped") for f in mapped)
            ):
                raise ValueError("Check mapped body context")
        elif right == left or right != left.replace("firstcycle", "firstcycleagain"):
            raise ValueError("Bad repeat path")
        second["start"]["inputs"]["image"] = left
        links = {k: v for k, v in a["inputs"].items() if k != left} == {
            k: v for k, v in b["inputs"].items() if k != right
        }
    else:
        links = a["inputs"] == b["inputs"]
    if id_a == id_b or first != second or not links:
        raise ValueError(f"Different conditions or reused request for {name}")
    with (
        Image.open(HOME / (name + ".png")) as photo,
        Image.open(HOME / (repeat + ".png")) as check,
    ):
        if photo.mode != check.mode or photo.size != check.size:
            raise ValueError(name)
        rgb = np.asarray(photo.convert("RGB"))
        alt = np.asarray(check.convert("RGB"))
        change = np.abs(rgb.astype(np.int16) - alt)
        iou = overlap(silhouette(rgb), silhouette(alt))
        size = list(photo.size)
    return dict(
        first=a,
        second=b,
        identical=a["photo"] == b["photo"],
        size=size,
        differentPixels=int(np.any(change, axis=2).sum()),
        maximum=int(change.max()),
        mean=round(float(change.mean()), 6),
        over8=int((change.max(2) > 8).sum()),
        silhouetteIoU=iou,
    )


def group(prefix):
    records = {}
    names = [prefix + v for v in CAMERAS]
    repeats = [prefix + "again" + v for v in CAMERAS]
    for v, n, r in zip(CAMERAS, names, repeats):
        info = pair(n, r)
        info["guide"] = pose(n)
        info["camera"] = list(VIEWS[v])
        if info["size"] != [1408, 2112]:
            raise ValueError(n)
        records[n] = info
        print(
            n,
            info["identical"],
            info["differentPixels"],
            info["guide"]["iou"],
            flush=True,
        )
    stats = {
        k: dict(graph=info["first"]["graph"], **report(HOME / (k + ".png")))
        for k, info in records.items()
    }
    for k, n in zip(repeats, names):
        stats[k] = dict(
            graph=records[n]["second"]["graph"], **report(HOME / (k + ".png"))
        )
    one = publish(prefix, dict(zip(VIEWS10, names)), stats)
    two = publish(prefix + "again", dict(zip(VIEWS10, repeats)), stats)
    values = np.array([i["guide"]["iou"] for i in records.values()])
    row = dict(
        records=records,
        keys=[one, two],
        url=URL + one + "&b=" + two,
        exact=sum(i["identical"] for i in records.values()),
        minGuide=values.min(0).tolist(),
        meanGuide=values.mean(0).round(5).tolist(),
    )
    OUT.mkdir(exist_ok=True)
    (OUT / (prefix + "-repeat.json")).write_bytes(bank.encode(row))
    print(prefix, row["exact"], row["meanGuide"], flush=True)
    return row


def coverage():
    tests = {}
    for prefix, control in [("cycle", True), ("cycle", False), ("cycleb", False)]:
        for w, t in [(320, 14), (448, 14), (320, 9), (320, 20)]:
            if control and t != 14:
                continue
            key = ("rig" if control else prefix) + str(w) + "_" + str(t)
            tests[key] = study(prefix, w, control, t)
    OUT.mkdir(exist_ok=True)
    (OUT / "consistency.json").write_bytes(bank.encode(tests))
    return tests


if __name__ == "__main__":
    for prefix in GROUPS:
        group(prefix)
    coverage()
