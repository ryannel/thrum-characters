"""Recover facial controls relative to the locked neutral and its actual camera.

Keep the additional bearings out of the inverse solve and the actor's rest
shape unchanged. A face classification score is only a weak prior.
"""

import argparse
import time
from dataclasses import asdict
import numpy as np
from cache100 import valid, photo, proof
from target import HOME, SUBJECT, write, read, digest
from harness.stage import Lens, apply, rigid
from harness.orbit import rotate
from harness.elastic import limit_operator
from portraits import capture

ACTIONS = ("smile", "sad", "aa", "oo", "seal", "blink")


def camera(frame, box, size, points):
    ob = frame.sensor.view
    c, shift = frame.camera
    R = rotate(c[None])[0]
    origin = (np.array([0, ob.height / 2, 0]) - shift) * 1.0e3
    scale = (box[2:] - box[:2]) / ob.size
    if np.ptp(scale) > 1.0e-6:
        raise ValueError("Anisotropic sampling")
    focal = c[2] / ob.pitch * scale[0] * 0.001
    center = (ob.pixels(c[None, :2])[0] + 0.5) * scale + box[:2] - 0.5
    lens = Lens(np.array(size), R, origin, focal, center, c[6] * 0.001)
    truth = (frame.raw(points)[:, :2] + 0.5) * scale + box[:2] - 0.5
    if np.max(abs(lens.project(points * 1000)[:, :2] - truth)) > 1.0e-5:
        raise ValueError("Native projection mismatch")
    return lens


def source(k):
    x = proof(k)
    f = capture(k)
    return (
        np.array(x),
        f["marks"][:, :2] * x.size - 0.5,
        dict(zip(f["names"], f["scores"].astype(float))),
    )


def record(label, master="ease", src="balanced", lens="aural", rest="clear"):
    from inspect_master import open_file
    from canthus100 import shape
    from master import AXES
    from details import window
    from likeness import reload

    start = time.monotonic()
    out, base, bundle, origin = [HOME / valid(s) for s in (label, master, src, lens)]
    if (
        out in (base, bundle, origin)
        or read(HOME / "selection.json")["portraits"]["rest"] != rest
    ):
        raise ValueError("Check acting set")
    out.mkdir(exist_ok=True, parents=True)
    data = np.load(bundle / "level0.npz")
    blink = np.load(bundle / "blink.npz")
    span = np.linalg.norm(blink["Left"][0] - blink["Right"][0]) * 1000
    body, rig = open_file(base)
    keys = body.data.shape_keys.key_blocks
    x = shape(keys[0].data) @ AXES
    v = x + [0, float(data["ground"]), 0]
    q = data["q"]
    L = limit_operator(q, len(v))
    limit = (L @ v) * 1000
    names = [
        k.name
        for k in keys[1:]
        if k.name.startswith(("eye", "cheek", "mouth", "nose", "jaw", "brow", "tongue"))
    ]
    fields = np.array(
        [(shape(keys[key].data) @ AXES - x) * 1e3 for key in names], dtype="f"
    )
    if len(names) != 52 or not np.isfinite(fields).all():
        raise ValueError("Expected 52 editable controls")
    frames = reload(v, origin)
    neutral, marks, scores = source(rest)
    view = camera(frames["front"], window("front")["box"], neutral.shape[1::-1], v)
    pitch = span / np.linalg.norm(marks[473] - marks[468])
    report = {}
    for name in ACTIONS:
        ref = "act" + name
        im, points, weights = source(ref)
        if im.shape != neutral.shape:
            raise ValueError("Frame mismatch")
        z, stats = rigid(neutral, im, marks, points)
        delta = (apply(z, points) - marks) * pitch
        prior = np.array(
            [max(weights.get(k, 0.0) - scores.get(k, 0.0), 0.0) for k in names]
        )
        stats.update(
            source=digest(photo(ref)),
            key=ref,
            change=delta.tolist(),
            prior=prior.tolist(),
        )
        report[name] = stats
    path = out / "basis.npz"
    np.savez_compressed(
        path,
        v=v * 1000,
        q=q,
        names=names,
        fields=fields,
        limit=limit,
        rings=np.array([blink[k + "rings"][2] for k in ("Right", "Left")]),
        ground=float(data["ground"]) * 1000,
        marks=marks,
        pitch=pitch,
        **asdict(view),
    )
    write(
        out / "acting.json",
        dict(
            master=master,
            file=digest(base / SUBJECT.blend),
            rest=rest,
            src=src,
            lens=lens,
            lock=read(HOME / "lock.json")["fingerprint"],
            photo=digest(photo(rest)),
            basis=digest(path),
            actions=report,
            seconds=round(time.monotonic() - start, 3),
        ),
    )
    print(
        "basis",
        len(names),
        len(v),
        round(pitch, 4),
        round(time.monotonic() - start, 2),
        flush=True,
    )


def load(label):
    src = HOME / valid(label)
    args = read(src / "acting.json")
    path = src / "basis.npz"
    if (
        args["lock"] != read(HOME / "lock.json")["fingerprint"]
        or args["basis"] != digest(path)
        or args["file"] != digest(HOME / args["master"] / SUBJECT.blend)
        or args["photo"] != digest(photo(args["rest"]))
        or any(digest(photo(x["key"])) != x["source"] for x in args["actions"].values())
    ):
        raise ValueError("Changed inputs")
    with np.load(path, allow_pickle=False) as archive:
        raw = dict(archive)
    camera = Lens(**{k: raw.pop(k) for k in Lens.__dataclass_fields__})
    return args, raw, camera


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--label", required=True)
    cli.add_argument("--master", default="ease")
    cli.add_argument("--src", default="balanced")
    cli.add_argument("--lens", default="aural")
    cli.add_argument("--rest", default="clear")
    record(**vars(cli.parse_args()))
