"""Audit generated PNGs and compare clothed pose proposals. Local files only."""

import argparse
from io import BytesIO
import time
from zipfile import ZipFile, ZipInfo
import numpy as np
from PIL import Image

from krea_fit import ROOT, FACE, HERE, planned
from krea_tint import read, digest, exact, encode
from krea_seed_review import reception
from krea_seed_export import verify_archive
from krea_fit_pose import points
from krea_review import detect, distance
import samples

ALL = ROOT.parent / "Orla-A1-fit-tests.zip"
PICKS = ROOT.parent / "Orla-A1-fit.zip"
PIN = HERE / "krea-fit.json"


def record(n, item):
    r = reception(n, item, directory=ROOT)
    g = read(ROOT / (n + ".json"))
    res = g["latent"]["inputs"]
    p = ROOT / (n + ".png")
    with Image.open(p) as photo:
        photo.load()
        if photo.format != "PNG" or photo.size != (res["width"], res["height"]):
            raise ValueError("Check original " + n)
        r["size"] = list(photo.size)
    r["history"] = digest(p.with_suffix(".history"))
    return r


def checked():
    rows = planned()
    if any(
        {p.stem for p in ROOT.glob("*." + suffix)} != set(rows)
        for suffix in ("sent", "history", "sha")
    ):
        raise ValueError("Check receipt count")
    data = {n: record(n, item) for n, item in rows.items()}
    if not data or len({r["request"] for r in data.values()}) != len(data):
        raise ValueError("Duplicate or missing request")
    return data


def description(n):
    g = read(ROOT / (n + ".json"))
    res = g["latent"]["inputs"]
    s = g["sampler"]["inputs"]
    prompt = g["positive"]["inputs"]
    lines = [
        f"Orla A1 | {n} | vanilla Krea 2 Turbo scaled FP8",
        f"Qwen3-VL BF16, Wan 2.1, {res['width']} x {res['height']}",
        f"Seed {s.get('seed', s.get('noise_seed'))} | {s['steps']} Euler simple steps | final CFG {s['cfg']}",
        "Use the API graph and manifest for exact settings. Start from noise.",
    ]
    if "depth" in g:
        lines += [
            "Rendered depth of the same relaxed rig. " + g["guide"]["inputs"]["image"],
            "Krea 2 depth adapter by Patil at strength "
            + str(g["depth"]["inputs"]["strength"]),
        ]
        if "ground" in g:
            lines[3] = (
                "Use the API graph and manifest for exact settings. Start from the synthetic colour model."
            )
            lines.append(
                "Wan VAE encode of "
                + g["paint"]["inputs"]["image"]
                + ", denoise "
                + str(s["denoise"])
            )
            if "spatial" in g:
                lines.append(
                    "Differential diffusion using the red channel of "
                    + g["field"]["inputs"]["image"]
                )
    elif "guide" in g:
        name = g["guide"]["inputs"]["image"]
        label = (
            "Relaxed joint drawing"
            if "openrest" in name or "openstill" in name
            else "Open hands joint drawing"
        )
        lines.append(label + ": " + name)
        lines.append(
            "Krea 2 Turbo OpenPose LoRA by thedeoxen, strength "
            + str(g["pose"]["inputs"]["strength_model"])
        )
    if "early" in g:
        mode = "with pose" if "guide" in g else "from text"
        lines.append(
            f"Steps 1 to {s['start_at_step']} at CFG {g['early']['inputs']['cfg']} {mode}"
        )
    if "initial" in g:
        lines.extend(
            [
                "",
                g["initial"]["inputs"]["text"],
                "",
                f"Continue with the following text from step {s['start_at_step'] + 1}",
            ]
        )
    lines.extend(["", prompt.get("prompt") or prompt["text"]])
    if "inset" in g:
        lines.extend(
            [
                "",
                "Upper region text"
                if "lower" in g
                else "Second text on the soft masks specified in the graph",
                "",
                g["inset"]["inputs"]["text"],
            ]
        )
    if "lower" in g:
        lines.extend(["", "Lower region text", "", g["lower"]["inputs"]["text"]])
    if g["negative"]["class_type"] == "TextEncodeKrea2OstrisEdit":
        lines.extend(
            ["", "Negative with same pose", "", g["negative"]["inputs"]["prompt"]]
        )
    if g["negative"]["class_type"] == "CLIPTextEncode":
        lines.extend(["", "Negative", "", g["negative"]["inputs"]["text"]])
    if "hips" in g:
        lines.extend(
            [
                "",
                "Proportion trial. The graph resizes and blends parts of the noisy sample at the step break. See graph for regions.",
            ]
        )
    if "detail" in g:
        lines.extend(
            [
                "",
                f"Steps {s['start_at_step'] + 1} to {s['steps']} with stock Turbo",
                "",
                g["detail"]["inputs"]["text"],
                "",
                "Negative",
                "",
                g["avoid"]["inputs"]["text"],
            ]
        )
    return ("\n".join(lines) + "\n").encode()


def entries(names, data):
    yield "receipts.json", encode({n: data[n] for n in names})
    yield "models.json", (ROOT / "lease/krea.json").read_bytes()
    if any(n.startswith("dt") for n in names):
        yield "depth-pins.json", (ROOT / "lease/depth-pins.json").read_bytes()
    includes = set()
    for n in names:
        for ext in (".png", ".json", ".txt"):
            path = ROOT / (n + ext)
            if ext == ".txt":
                exact(path, description(n), True)
            yield n + "/" + n + ext, path.read_bytes()
        includes.update(data[n]["inputs"])
    for f in sorted(includes):
        yield "inputs/" + f, (ROOT / "inputs" / f).read_bytes()


def archive(path, names, data, write, extra=None):
    def contents():
        yield from entries(names, data)
        yield from (extra or {}).items()

    if write and not path.exists():
        with ZipFile(path, "x") as z:
            for k, raw in contents():
                z.writestr(ZipInfo(k), raw)
    verify_archive(path)
    with ZipFile(path) as z:
        count = 0
        for k, raw in contents():
            count += 1
            if z.read(k) != raw:
                raise ValueError("Check " + k)
            if k.endswith(".png"):
                with Image.open(BytesIO(raw)) as im:
                    im.load()
        if len(z.namelist()) != count:
            raise ValueError("Unexpected archive members")


def backup(write=False):
    data = checked()
    exact(ROOT / "receipts.json", encode(data), write)
    archive(ALL, list(data), data, write)
    print(
        "Verified",
        len(data),
        "executed samplers, original PNGs, graphs, and second copies",
    )
    return data


def garment_widths(a, threshold=10):
    """Projected spans only. Same front framing, uninterrupted teal one-piece."""
    h, w, _ = a.shape
    c = a.astype(np.int16)
    teal = (np.minimum(c[:, :, 1], c[:, :, 2]) - c[:, :, 0]) >= threshold
    widths = {}
    for label, y in (("chest", 355), ("waist", 450), ("hip", 595)):
        middle = round(y * h / 1248)
        values = []
        for row in teal[middle - 5 : middle + 6]:
            runs = np.flatnonzero(np.diff(np.r_[False, row, False])).reshape(-1, 2)
            valid = [b - a for a, b in runs if a <= w / 2 < b]
            if valid and valid[0] > w * 0.13:
                values.append(valid[0])
        if len(values) < 8:
            raise ValueError(f"No continuous garment across {label}")
        widths[label] = float(np.median(values))
    return widths


def pose_error(joints, target, h):
    # Compare visible shoulder, elbow, wrist, knee and ankle pairs. Hidden
    # limbs in rotated views remain unobserved, not zero-error fits.
    measured = joints[[12, 14, 16, 11, 13, 15, 26, 28, 25, 27]]
    guide = target[[2, 3, 4, 5, 6, 7, 9, 10, 12, 13], :2]
    error = np.linalg.norm(measured[:, :2] - guide, axis=1) * 100 / h
    keep = measured[:, 2] > 0.5
    return dict(
        observed=int(keep.sum()),
        mean=round(float(error[keep].mean()), 3) if keep.any() else None,
        max=round(float(error[keep].max()), 3) if keep.any() else None,
    )


def measure(n, info):
    r = record(n, info)
    with Image.open(ROOT / (n + ".png")) as photo:
        a = np.array(photo.convert("RGB"))
    w, h = r["size"]
    guide = next(iter(r["inputs"]), "")
    graph = read(ROOT / (n + ".json"))
    if "ground" in graph:
        guide = graph["guide"]["inputs"]["image"]
    if w > h:
        r.update(view="sheet", pose=None, face=None, a1=None)
        exact(ROOT / (n + ".metrics"), encode(r), True)
        print(n, "sheet", r["size"], flush=True)
        return r
    if not guide and (info["group"] in ("natural", "ease") or w * 7 == h * 4):
        pose = samples.detect(a, "pose")
        observed = None if pose is None else pose.round(3).tolist()
        face = detect(a, [w // 4, 0, w // 2, h // 4])
        r.update(
            view="rightquarter",
            pose=observed,
            face=face,
            a1=distance(read(FACE / "plain.metrics")["face"], face),
        )
        exact(ROOT / (n + ".metrics"), encode(r), True)
        print(n, "relaxed", r["size"], r["a1"], flush=True)
        return r
    view = (
        guide.removeprefix("studyfitopen").split(".")[0].rstrip("0123456789") or "front"
    )
    if info["group"] == "tiltplain":
        if guide or not n.startswith("cp"):
            raise ValueError("Check text-only camera")
        # Compare with the same target without providing it to the generator.
        view = "still" + n.removeprefix("cp")
    if info["group"] == "platform" and n == "glass2" and not guide:
        view = "stilllowright"
    if guide.startswith("studyfitdepth"):
        geo = guide.removeprefix("studyfitdepth").removesuffix("768.png")
        if geo.startswith("range"):
            geo = geo.removeprefix("range")
            if not geo.startswith("head"):
                geo = ("gentle" if geo.startswith("low") else "") + "freeform" + geo
        geo = geo.removeprefix("trim").removeprefix("round")
        for label in ("less", "more", "relax", "draw"):
            geo = geo.removeprefix(label)
        if geo.startswith("head"):
            direction = (
                geo.removeprefix("head").removeprefix("gentle").removeprefix("freeform")
            )
            face = detect(a, None)
            r.update(
                view=direction,
                pose=None,
                face=face,
                a1=distance(read(FACE / "plain.metrics")["face"], face),
            )
            exact(ROOT / (n + ".metrics"), encode(r), True)
            print(
                n,
                "head",
                direction,
                r["size"],
                "IPD",
                (face or {}).get("pupil"),
                flush=True,
            )
            return r
        pitch = "gentle" if geo.startswith("gentle") else ""
        geo = geo.removeprefix("gentle")
        view = (
            pitch
            + ("freestill" if geo.startswith("free") else "still")
            + geo.removeprefix("free").removeprefix("form")
        )
    target = points(view, w)[0]
    view = (
        view.removeprefix("gentle")
        .removeprefix("free")
        .removeprefix("still")
        .removeprefix("rest")
        .removeprefix("reach")
        .removeprefix("close")
        .removeprefix("lens")
        .removeprefix("long")
    )
    r.update(face=None, pose=None, view=view)
    pose = samples.detect(a, "pose")
    if pose is not None:
        r.update(pose=pose.round(3).tolist(), error=pose_error(pose, target, h))
    if view in ("front", "quarter", "rightquarter"):
        center = target[0, :2] if pose is None else pose[0, :2]
        x, y = np.rint(np.maximum(0, center - h * 0.112)).astype(int)
        r["face"] = detect(a, [int(x), int(y), round(h * 0.224), round(h * 0.212)])
    ref = read(FACE / "plain.metrics")["face"]
    r["a1"] = distance(ref, r["face"])
    print(
        n,
        view,
        r["size"],
        r.get("error"),
        "A1",
        r["a1"],
        "IPD",
        (r["face"] or {}).get("pupil"),
        flush=True,
    )
    exact(ROOT / (n + ".metrics"), encode(r), True)
    return r


def inspect(names=None, follow=False):
    plan = planned()
    waiting = list(names or plan)
    end = time.monotonic() + 1800
    while waiting:
        for n in list(waiting):
            if follow and not all(
                (ROOT / (n + ext)).is_file() for ext in (".sha", ".history", ".png")
            ):
                continue
            measure(n, plan[n])
            waiting.remove(n)
        if waiting:
            if time.monotonic() >= end:
                raise TimeoutError(waiting)
            time.sleep(2)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    action = cli.add_mutually_exclusive_group(required=True)
    action.add_argument("--backup", action="store_true")
    action.add_argument("--verify", action="store_true")
    action.add_argument("--measure", action="store_true")
    action.add_argument("--follow", nargs="+")
    args = cli.parse_args()
    if args.measure or args.follow:
        inspect(args.follow, bool(args.follow))
    else:
        backup(args.backup)
