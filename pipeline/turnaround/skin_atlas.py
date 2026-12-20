"""One generated sheet, with reviewed colour preparation before map capture.

Both inputs have independent manifests. Never submit the original as one
field's source and its prepared copy as the other's. No post-fit editing.
"""

from io import BytesIO
from pathlib import Path
from hashlib import sha256

import numpy as np
from PIL import Image

from banana import publish, sha
from . import capture, skin_pass
from .check import detect

RECIPE = dict(method="ungroomed-v3", format="JPEG", quality=97, subsampling=0, optimize=True)


def build(sheet, report):
    with Image.open(sheet) as im:
        original = im.convert("RGB")
    result = Image.new("RGB", original.size)
    logs = []
    for cell in report["cells"]:
        region = cell["crop"]
        rgb = np.asarray(original.crop(region))
        pose = detect([rgb])[0]
        if pose is None:
            flip = detect([np.ascontiguousarray(rgb[:, ::-1])])[0]
            points = None
            if flip is not None:
                points = flip.landmarks.copy()
                points[:, 0] = rgb.shape[1] - 1 - points[:, 0]
        else:
            points = pose.landmarks
        clean, metrics = skin_pass.process(rgb, points)
        metrics.update(
            crop=region,
            source=sha256(rgb.tobytes()).hexdigest(),
            pixels=sha256(clean.tobytes()).hexdigest(),
        )
        result.paste(Image.fromarray(clean), tuple(region))
        logs.append(metrics)
        print("Skin pass", cell["index"], "of", len(report["cells"]), flush=True)
    stream = BytesIO()
    result.save(stream, **{k: v for k, v in RECIPE.items() if k != "method"})
    return result, stream.getvalue(), logs


def prepare(folder, portrait, review):
    """The original is never overwritten. Only clean a reviewed original."""
    from .admit import approved

    source = folder / "generated"
    if (source / "generated").exists():
        raise ValueError("Nested preparation is forbidden")
    sheet = approved(source, portrait, review)
    raw = capture.check(sheet, "sheet", portrait)
    dest = folder / "sheet.jpg"
    if dest.exists():
        verify(dest, portrait, replay=True)
        return dest
    result, blob, steps = build(sheet, capture.read(source / "review.json"))
    meta = dict(
        inputs=raw["inputs"],
        source=sha(sheet),
        review=review,
        config=raw["config"],
        process=RECIPE,
        program=sha(Path(skin_pass.__file__)),
        cells=steps,
    )
    return publish(dest, result, meta, blob)


def verify(path, portrait, *, replay=False):
    """Check the original transport, both pixel hashes and the exact operation."""
    source = path.parent / "generated"
    original = capture.plate(source)
    raw = capture.check(original, "sheet", portrait)
    meta = capture.read(path.with_suffix(".json"))
    report = source / "review.json"
    records = capture.read(report)
    if (
        meta["source"] != sha(original)
        or meta["review"] != sha(report)
        or records["sha256"] != meta["source"]
        or records["portrait"] != sha(portrait)
        or records["blocked"] != []
        or len(records["cells"]) != 10
        or (source / "geometry-only.json").exists()
        or meta["inputs"] != raw["inputs"]
        or meta["config"] != raw["config"]
        or meta["process"] != RECIPE
        or meta["size"] != raw["size"]
        or meta["sha256"] != sha(path)
        or len(meta["cells"]) != len(records["cells"])
        or [c["crop"] for c in meta["cells"]] != [c["crop"] for c in records["cells"]]
    ):
        raise ValueError("Invalid colour preparation or source")
    with Image.open(path) as im:
        if im.format != RECIPE["format"] or list(im.size) != meta["size"]:
            raise ValueError("Bad prepared encoding")
        im.verify()
    if replay:
        _, blob, steps = build(original, records)
        if sha256(blob).hexdigest() != meta["sha256"] or steps != meta["cells"]:
            raise ValueError("Colour processing did not reproduce the saved input")
    return meta
