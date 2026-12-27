"""Whole-cell reuse between street editions. Treat the recipes as the source of truth."""

from pathlib import Path
import json
from .compile import code_digest, fingerprint
from ...receipts import atomic_write_json, sha256_file

LAYERS = ("street", "block", "far")


def compiler():
    root = Path(__file__).parent
    dependencies = [
        root / f
        for f in ("package.py", "proxy.py", "cell.py", "district.py", "reuse.py")
    ]
    dependencies.extend(
        root.parents[2] / "pipeline" / f for f in ("raster.cpp", "raster.py")
    )
    return fingerprint(
        [
            code_digest("shell"),
            code_digest("public"),
            code_digest("shell", "timber"),
            code_digest("shell", "harbour"),
            sha256_file(root / "harbour" / "distant.py"),
            *[sha256_file(p) for p in dependencies],
        ]
    )


def inputs(folder, version):
    return fingerprint(
        [
            version,
            sha256_file(folder / "layout.json"),
            sha256_file(folder / "style.json"),
        ]
    )


def commit(folder, version):
    keys = {
        file: sha256_file(folder / file)
        for name in LAYERS
        for file in (name + ".glb", name + ".json")
    }
    atomic_write_json(
        folder / "cell.json", dict(key=inputs(folder, version), files=keys)
    )


def verify(folder, expected):
    receipt = folder / "cell.json"
    if not receipt.is_file():
        return None
    data = json.loads(receipt.read_text())
    matches = data.get("key") == expected
    for name in LAYERS:
        for ext in (".json", ".glb"):
            file = name + ext
            path = folder / file
            if not path.is_file() or sha256_file(path) != data["files"].get(file):
                raise ValueError(
                    f"{path} was edited or removed. Preserve that edition and choose another output."
                )
    if not matches:
        return None
    return tuple(json.loads((folder / (name + ".json")).read_text()) for name in LAYERS)
