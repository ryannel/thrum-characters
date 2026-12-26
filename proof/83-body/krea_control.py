"""Re-measure the exact face box under two colour treatments and one exposure gradient."""

import json
from pathlib import Path
import numpy as np
from PIL import Image


def prepare(folder):
    from h3 import digest

    fields = json.loads((folder / "fields.json").read_text())
    box = fields["regions"]["_face"]["box"]
    record = dict(reference=fields["image"], box=box, crops={})
    for name in ("shapeview", "flatview", "skincolour"):
        path = folder.parent / (name + ".png")
        if digest(path) != json.loads(path.with_suffix(".review").read_text())["photo"]:
            raise ValueError(name)
        img = Image.open(path).convert("RGB").crop(box)
        if name == "shapeview":
            # Identical facial geometry with a smooth lighting change in linear RGB.
            if digest(path) != fields["image"]:
                raise ValueError("Check reference")
            value = np.asarray(img, dtype="f") / 255.0
            linear = np.where(
                value <= 0.04045, value / 12.92, ((value + 0.055) / 1.055) ** 2.4
            )
            linear *= np.exp2(np.linspace(-1.0, 0.0, img.width, dtype="f"))[
                None, :, None
            ]
            rgb = np.where(
                linear <= 0.0031308, 12.92 * linear, 1.055 * linear ** (1 / 2.4) - 0.055
            )
            img = Image.fromarray(np.uint8(np.clip(rgb * 255 + 0.5, 0, 255)))
            name = "gradient"
        out = folder / (name + ".png")
        img.save(out)
        record["crops"][name] = digest(out)
    (folder / "controls.json").write_text(json.dumps(record, indent=2))


def run(folder):
    from h3_fields import load, measure, digest
    import torch

    torch.manual_seed(707)
    record = json.loads((folder / "controls.json").read_text())
    fields = json.loads((folder / "fields.json").read_text())
    if (
        record["reference"] != fields["image"]
        or record["box"] != fields["regions"]["_face"]["box"]
    ):
        raise ValueError("Control is out of register")
    values = {}
    for task in ("normal", "pointmap"):
        processor, model = load(task)
        for name, check in record["crops"].items():
            path = folder / (name + ".png")
            if digest(path) != check:
                raise ValueError(name)
            values[task + "_" + name] = measure(
                processor, model, task, Image.open(path).convert("RGB"), (1024, 768)
            )
        del processor, model
        torch.cuda.empty_cache()
        print(task, flush=True)
    np.savez_compressed(folder / "controls.npz", **values)
    (folder / "controls.sha").write_text(digest(folder / "controls.npz"))


if __name__ == "__main__":
    run(Path("front"))
