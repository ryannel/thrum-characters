"""Layer shot-specific panel data on a checked, reusable PBR library without editing it."""

from pathlib import Path
import shutil
from ..buildings.city.detail import library
from ..buildings.city.relief import seams
from ..receipts import atomic_write_json, sha256_file
from .capture import read, frame, digest
from . import panels


def configure(base, directory, b, depth=None):
    if not base:
        if b.get("details"):
            raise ValueError(
                "This asset uses fabric or binding studies. Pass the prepared --materials library."
            )
        return None
    if b["coverage"] != "walk":
        raise ValueError("Interior material libraries are for walk coverage")
    base_id = library.validate(base)
    if not b.get("details"):
        return base
    key = dict(
        base=base_id,
        sources={name: sha256_file(frame(directory, name)) for name in b["details"]},
        adapter=[
            sha256_file(Path(filename))
            for filename in (panels.__file__, seams.__file__, __file__)
        ],
        field=sha256_file(depth) if depth else None,
    )
    if depth and "bindings" not in b["details"]:
        raise ValueError("The optional local depth here belongs to the bindings study")
    out = directory / "cache" / "materials" / digest(key)[:20]
    receipt = out / "ready.json"
    if receipt.is_file():
        library.validate(out)
        if read(receipt).get("layers") != key:
            raise ValueError("Stale material layers")
        return out
    out.mkdir(exist_ok=True, parents=True)
    metadata = read(base / "ready.json")
    for name in metadata["maps"]:
        shutil.copyfile(base / name, out / name)
    if "bindings" in b["details"]:
        panels.bind(frame(directory, "bindings"), out, depth)
    if "textile" in b["details"]:
        panels.weave(frame(directory, "textile"), out)
    files = {
        p.name: sha256_file(p)
        for p in sorted(out.iterdir())
        if p.is_file() and p.suffix in (".jpg", ".png", ".json") and p != receipt
    }
    atomic_write_json(receipt, dict(code=metadata["code"], maps=files, layers=key))
    library.validate(out)
    return out
