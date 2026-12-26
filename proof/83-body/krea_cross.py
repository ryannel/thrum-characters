"""Audit paired, separately sampled camera sweeps with mapped front guidance.

Run from the root with THRUM_OFFLINE=1 and the archived inputs and receipts.
No network, inference, resubmission, or changes to the signed library.
"""

from argparse import ArgumentParser
from zipfile import ZipFile, ZipInfo
from PIL import Image
import numpy as np
from krea_camera import HOME, INPUT, CAMERAS, VIEWS, read, verify, fused, lock
from krea_landmarks import direct
from krea_project import crop, prior, face_source
from krea_series import scaled_head, replace, export, OUT, pixels
from krea_repeat import VIEWS10, pair
from krea_trial import (
    bank,
    digest,
    publish_group,
    link,
    compare,
    report,
    summarise,
    cached,
)
from krea_consistency import pose, down, silhouette, hull


def require_picture(path, expected):
    with Image.open(path) as original:
        if (
            original.mode != expected.mode
            or original.size != expected.size
            or original.tobytes() != expected.tobytes()
        ):
            raise ValueError(f"Different source pixels in {path.name}")


def provenance(name, body, v, other=False, eyes=""):
    """Match the start, spatial guide, source and visibility weights byte for byte."""
    g = read(name)
    info = verify(name)
    w, h = Image.open(HOME / (name + ".png")).size
    if 5 * w != 4 * h or w % 64 or not name.endswith(v):
        raise ValueError("Check portrait scale and camera")
    start = g["start"]["inputs"]["image"]
    mask = start.removesuffix(".png") + "mask.png"
    source = g["source"]["inputs"]["image"]
    guide = g["guide"]["inputs"]["image"]
    if start != f"studymapped{body}{eyes}{w}.png":
        raise ValueError("Wrong camera or source")
    photo, weights = prior(v, crop(v, body, w), other, eyes)
    require_picture(INPUT / start, photo)
    require_picture(INPUT / mask, weights)
    ref = Image.fromarray(face_source(other, eyes)).resize(
        (w, h), Image.Resampling.LANCZOS
    )
    require_picture(INPUT / source, ref)
    require_picture(INPUT / guide, fused(v, True, w, clamp=True))
    if set(info["inputs"]) != {source, guide, start}:
        raise ValueError("Extra condition input")
    return dict(
        body=body,
        head=name,
        start=start,
        mask=mask,
        maskDigest=digest(INPUT / mask),
        projectedPixels=int((np.asarray(weights) > 0).sum()),
        bodySHA=verify(body)["photo"],
        adapterCached="adapter" in cached(name),
    )


def combine(v, body, head):
    rgb = pixels(body)
    if rgb.shape != (2112, 1408, 3) or not head.endswith(v):
        raise ValueError("Check camera and size")
    rect, face = scaled_head(v, rgb.shape[1::-1], head[: -len(v)])
    return rgb, replace(rgb, v, face, rect)


def audit(person, bodies, heads, *, eyes="", tag="mapped"):
    if person not in ("a", "b") or len(set(bodies)) != 2 or len(set(heads)) != 2:
        raise ValueError("Two distinct runs required")
    other = person == "b"
    if other and eyes:
        raise ValueError("Do not mix characters")
    labels = [tag + person + k for k in ("one", "two")]
    if not all(k.isalpha() and k.islower() for k in labels):
        raise ValueError("Bad output prefix")
    OUT.mkdir(exist_ok=True)
    records = {k: {} for k in ("body", "head", "combined")}
    outputs = {}
    contexts = {}
    masks = [{}, {}]
    for v in CAMERAS:
        body, head = [[prefix + v for prefix in roots] for roots in (bodies, heads)]
        ctx = [provenance(h, b, v, other, eyes) for h, b in zip(head, body)]
        contexts[v] = ctx
        one = pair(*body)
        one["adapterCached"] = ["adapter" in cached(k) for k in body]
        one["guide"] = pose(body[0])
        records["body"][v] = one
        two = pair(*head, mapped=tuple(c["start"] for c in ctx))
        two["sameConditionPixels"] = (
            two["first"]["inputs"][ctx[0]["start"]]
            == two["second"]["inputs"][ctx[1]["start"]]
        )
        if one["identical"] and not two["sameConditionPixels"]:
            raise ValueError("Mapping changed on an identical body")
        records["head"][v] = two
        frames = []
        for i, k in enumerate(labels):
            frame, join = combine(v, body[i], head[i])
            name = k + v
            data = dict(
                photo=export(name, frame),
                size=list(frame.shape[1::-1]),
                join=join,
                body=body[i],
                head=head[i],
            )
            if v == "front":
                data["face"] = report(HOME / (name + ".png"))["face"]
            outputs[name] = data
            frames.append(frame)
            masks[i][v] = down(silhouette(frame), 448)
        delta = compare(*frames)
        delta["identical"] = (
            outputs[labels[0] + v]["photo"] == outputs[labels[1] + v]["photo"]
        )
        if delta["identical"] != (delta["differentPixels"] == 0):
            raise ValueError("Different PNG coding between joined frames")
        records["combined"][v] = delta
        print(person, v, one["identical"], two["identical"], delta["mean"], flush=True)
    measurements = {k: direct(k) for k in heads}
    coverage = [hull(m)[0] for m in masks]
    stats = {k: summarise(values) for k, values in records.items()}
    keys = [publish_group(k, [k + v for v in CAMERAS], outputs) for k in labels]
    result = dict(
        subject=person,
        prefixes=dict(body=bodies, head=heads, combined=labels),
        eyes=eyes,
        data=records,
        context=contexts,
        summary=stats,
        keys=keys,
        outputs=outputs,
        landmarks=measurements,
        coverage=coverage,
        url=link(*keys),
    )
    (OUT / (tag + person + "-pairs.json")).write_bytes(bank.encode(result))
    print(person, stats, flush=True)
    return result


NOTES = """Krea 2 Turbo · two adults · two runs each · ten cameras per run

Start at combined in each numbered folder. These are control tests at 1408 x
2112 with a separate native head per view. No tile pass and no final colour
flattening were applied. These are not the high-resolution Orla references.

Each pair has separate body and head sampling requests. The body determines
the crop for its own head. Each head also uses a projected front on an HM08
proxy and a spatial camera guide. The same frontal identity image and the
same pose guide are deliberately held fixed across the two runs for a person.
Both subjects share a build. Variation across physiques was not tested.

Inspect the images as well as the numbers. Similar outlines on repeated
runs do not establish that the generated angles fit a single 3D surface.
Look at the hands, toes, under-chin areas, swimsuit and ear transitions.
Projected and inferred detail cannot be used to validate the input geometry.

The JSON evidence includes errors, actual image hashes, input digests, pose
targets, internal filenames, and private localhost comparison links. Graphs
are the original ComfyUI requests. Original bodies, heads and their inputs
are included for offline review. No credentials or model weights. Running
the graphs requires a configured worker and can cost money.

The cold-start comparison preserves the complete initial sweep on the new
worker. Its first image had a newly loaded adapter. The two principal
body sweeps ran on separate workers after the model had already run.
All the head pairs were sampled on the second worker. They use distinct
requests and their own matching body render in each case. Sequence evidence
also records the earlier mixed-queue trial. Strip only save destinations
and equivalent input names when comparing the graphs.
"""


def package(a, b, tag="mapped"):
    if tuple(a["prefixes"]["body"]) != ("cycle", "warmcycle") or tuple(
        b["prefixes"]["body"]
    ) != ("cycleb", "warmcycleb"):
        raise ValueError("The principal body runs must use the recorded warm workers")
    runs = {
        key: bank.read(OUT / (key + ".json"))
        for key in ("fresh-sequential", "warm-sequential", "fresh-warm")
    }
    result = dict(
        views=VIEWS10,
        cameras={v: VIEWS[v] for v in CAMERAS},
        software=lock(with_depth=True),
        subjects=[a, b],
        compare=link(a["keys"][0], b["keys"][0]),
        sequences=runs,
    )
    evidence = bank.encode(result)
    (OUT / (tag + "-evidence.json")).write_bytes(evidence)
    path = HOME / ("Krea-" + tag + "-repeats.zip")
    inputs = set()
    requests = set()
    logs = {}
    with ZipFile(path, "w") as archive:

        def add(key, payload):
            archive.writestr(ZipInfo(key), payload)

        add("README.txt", NOTES.encode())
        add("evidence.json", evidence)

        def receipt(name):
            history = bank.read(HOME / (name + ".history"))
            request = history["prompt"][1]
            if request in requests:
                raise ValueError("Reused request")
            requests.add(request)
            logs[name] = dict(
                request=request,
                executed=history["status"]["completed"],
                start=history["status"]["messages"][0][1]["timestamp"],
                finish=history["status"]["messages"][-1][1]["timestamp"],
                cached=cached(name),
                graph=digest(HOME / (name + ".json")),
                photo=digest(HOME / (name + ".png")),
            )
            add("graphs/" + name + ".json", (HOME / (name + ".json")).read_bytes())

        for folder, data in (("A-Orla", a), ("B-Control", b)):
            for idx, v in enumerate(CAMERAS, 1):
                first = data["prefixes"]["body"][0] + v
                name = "fresh" + first
                original = runs["fresh-sequential"]["first"][first]["second"]
                if original != verify(name) or original["samplerCached"]:
                    raise ValueError("Cold-start sample changed")
                receipt(name)
                inputs.update(original["inputs"])
                add(
                    f"{folder}/cold-start/{idx:02}-{name}.png",
                    (HOME / (name + ".png")).read_bytes(),
                )
            for idx in range(2):
                run = f"{folder}/{idx + 1:02}"
                for j, v in enumerate(CAMERAS, 1):
                    for layer, labels in data["prefixes"].items():
                        name = labels[idx] + v
                        src = HOME / (name + ".png")
                        if layer == "combined":
                            if digest(src) != data["outputs"][name]["photo"]:
                                raise ValueError(name)
                        else:
                            rec = data["data"][layer][v][("first", "second")[idx]]
                            if rec != verify(name):
                                raise ValueError("Receipt changed " + name)
                            receipt(name)
                            inputs.update(rec["inputs"])
                        add(f"{run}/{layer}/{j:02}-{name}.png", src.read_bytes())
                    mask = data["context"][v][idx]["mask"]
                    add(f"{run}/projection/{j:02}-{v}.png", (INPUT / mask).read_bytes())
        for name in sorted(inputs):
            add("inputs/" + name, (INPUT / name).read_bytes())
        add("executions.json", bank.encode(logs))
    with ZipFile(path) as archive:
        if (
            len(requests) != 100
            or len(set(archive.namelist())) != len(archive.namelist())
            or archive.testzip() is not None
        ):
            raise ValueError("Incomplete repeat archive")
    print(path, path.stat().st_size, digest(path), flush=True)
    return result


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--bodies", nargs=2, default=("cycle", "warmcycle"))
    cli.add_argument("--heads", nargs=2, default=("fixed", "refixed"))
    cli.add_argument("--control-heads", nargs=2, default=("fixedb", "refixedb"))
    cli.add_argument("--eyes", default="")
    cli.add_argument("--tag", default="mapped")
    args = cli.parse_args()
    a = audit("a", args.bodies, args.heads, eyes=args.eyes, tag=args.tag)
    b = audit("b", [k + "b" for k in args.bodies], args.control_heads, tag=args.tag)
    package(a, b, args.tag)
