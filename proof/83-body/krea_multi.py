"""Prepare and verify a single registered observation per camera."""

import sys
from PIL import Image
import numpy as np
from krea_camera import HOME, CAMERAS, HERE
from krea_catalog import files, native, camera, bank, digest, DIM, OUT

OBS = HOME / "observations"


def regions(v):
    def item(box, normal_only=False):
        a, b, c, d = box
        if not (0 <= a < c <= DIM[0] and 0 <= b < d <= DIM[1]):
            raise ValueError(box)
        body = tuple(box) == (0, 0, *DIM)
        if not body and 4 * (c - a) != 3 * (d - b):
            raise ValueError("Anisotropic head")
        return dict(
            box=list(box),
            size=[682, 1023] if body else [768, 1024],
            tasks=["normal"] if normal_only else ["normal", "pointmap"],
        )

    x, y, a, b = native(v)
    if v == "front":
        box = bank.read(HOME / "front" / "fields.json")["regions"]["_face"]["box"]
    else:
        w = 6 * round((a - x) / 6.0)
        h = 4 * w // 3
        left = round((x + a - w) / 2)
        top = max(0, round((y + b - h) / 2))
        box = [left, top, left + w, top + h]
    data = dict(
        body=item([0, 0, *DIM]), head=item(box), offset=item([i + 4 for i in box], True)
    )
    # More pixels per millimetre in a tight crop can create false relief.
    # Measure these windows twice, with a different context, before use.
    if v in ("front", "quarter", "rightquarter"):
        left, top, right, bottom = box
        width = 3 * round((right - left) * 0.62 / 3)
        height = 4 * width // 3
        for i, col in enumerate((left, right - width)):
            for j, row in enumerate((top, bottom - height)):
                name = f"close{i}{j}"
                area = [col, row, col + width, row + height]
                data[name] = item(area, True)
                data[name + "shift"] = item([s + 8 for s in area], True)
    return data


def plan(views=CAMERAS):
    info = {}
    for v in views:
        if v not in CAMERAS:
            raise ValueError(v)
        name = files(v)["shape"]
        path = HOME / (name + ".png")
        expected = (
            bank.read(HOME / "shapeview.review")["photo"]
            if v == "front"
            else bank.read(OUT / (name + ".json"))["shape"]
        )
        if digest(path) != expected:
            raise ValueError("Wrong capture " + name)
        with Image.open(path) as im:
            if im.size != DIM or im.mode != "RGB":
                raise ValueError("Check size")
        info[v] = dict(name=name, sha256=expected, regions=regions(v), **camera(v))
    return dict(
        models=digest(HERE / "h3-turn-models.json"),
        observer=digest(HERE / "krea_observe.py"),
        images=info,
    )


def save():
    OBS.mkdir(exist_ok=True)
    spec = plan()
    path = OBS / "cameras.json"
    if path.exists() and bank.read(path) != spec:
        raise ValueError("The archived observation plan has changed")
    path.write_bytes(bank.encode(spec))
    print("Planned", len(spec["images"]), "registered cameras", digest(path))


def validate(v, spec, path):
    row = spec["images"][v]
    item = bank.read(path / (v + ".json"))
    if (
        item["models"] != spec["models"]
        or item["source"] != row["sha256"]
        or item["plan"] != digest(OBS / "cameras.json")
        or item["sha256"] != digest(path / (v + ".npz"))
    ):
        raise ValueError("Check digests " + v)
    with np.load(path / (v + ".npz"), allow_pickle=False) as data:
        expected = {
            t + "_" + name: (q["size"][1], q["size"][0], 3)
            for name, q in row["regions"].items()
            for t in q["tasks"]
        }
        if set(data.files) != set(expected):
            raise ValueError("Check regions")
        for key, shape in expected.items():
            a = data[key]
            if a.shape != shape or not np.isfinite(a).all() or a.dtype != np.float32:
                raise ValueError("Bad output " + key)
    return item


def main(action):
    if action == "plan":
        return save()
    if action != "check":
        raise ValueError(action)
    spec = bank.read(OBS / "cameras.json")
    if spec != plan():
        raise ValueError("Selection changed")
    return {v: validate(v, spec, OBS) for v in CAMERAS}


if __name__ == "__main__":
    main(*sys.argv[1:])
