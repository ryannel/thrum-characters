"""Prepare a pinned CC0 material library for use in fully offline builds.

Only the explicit --fetch command can contact the two asset hosts. Only raster
map members are read from archives. No third-party Blender files are opened.
"""

import argparse
import json
import os
from pathlib import Path
from zipfile import ZipFile
from urllib.request import urlopen, Request
from urllib.parse import urlparse
import cv2
import numpy as np
from ....receipts import (
    atomic_write_json,
    atomic_write_bytes,
    sha256_bytes,
    sha256_file,
)

ROOT = Path(__file__).parent
CATALOG = ROOT / "catalog.json"
ITEMS = json.loads(CATALOG.read_text())


def archive(base, k, fetch=False):
    item = ITEMS[k]
    path = base / item["path"]
    if not path.is_file() and fetch:
        if os.environ.get("THRUM_OFFLINE", "1") != "0":
            raise ValueError("Fetching requires THRUM_OFFLINE=0 and --fetch")
        url = item["url"]
        if urlparse(url).hostname not in (
            "images.metmuseum.org",
            "ambientcg.com",
        ) or not url.startswith("https://"):
            raise ValueError("Unexpected source")
        print("Caching", k, flush=True)
        req = Request(
            url, headers={"User-Agent": "Thrum/1.0 offline building material library"}
        )
        with urlopen(req, timeout=85) as stream:
            raw = stream.read(48 * 1024 * 1024)
        if sha256_bytes(raw) != item["sha256"]:
            raise ValueError(f"{k} changed at source")
        path.parent.mkdir(exist_ok=True, parents=True)
        atomic_write_bytes(path, raw)
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}. Prepare the optional CC0 library once before building."
        )
    if sha256_file(path) != item["sha256"]:
        raise ValueError(f"Modified original {path}")
    return path


def emit(out, name, array, quality=92):
    ok, encoded = cv2.imencode(".jpg", array, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("Map packing failed")
    atomic_write_bytes(out / (name + ".jpg"), encoded.tobytes())


def bundle(base, out, key):
    path = archive(base, key)
    if path.suffix == ".jpg":
        atomic_write_bytes(out / (key + ".jpg"), path.read_bytes())
        return
    with ZipFile(path) as z:

        def channel(name):
            item = z.getinfo(f"{path.stem}_{name}.jpg")
            if item.file_size > 24 * 1024 * 1024:
                raise ValueError("Unexpected map size")
            return cv2.imdecode(np.frombuffer(z.read(item), np.uint8), cv2.IMREAD_COLOR)

        color = channel("Color")
        normal = channel("NormalGL")
        rough = channel("Roughness")[:, :, 0]
    # glTF uses G for roughness and B for metallic. Keep R open for occlusion.
    # This map describes the surface only, independent of the light rig.
    orm = np.zeros_like(color)
    orm[:, :, 2] = 255
    orm[:, :, 1] = rough
    if key in ["Fabric041", "Fabric017"]:
        # Neutral weave tinted in the material. Normalize in linear space.
        linear = (color[:, :, ::-1].astype(np.float32) / 255) ** 2.2
        y = linear @ np.array([0.2126, 0.7152, 0.0722], np.float32)
        y = np.clip(y * (0.647 / np.mean(y)), 0.07, 1.0)
        color = np.repeat(
            np.rint(y ** (1 / 2.2) * 255).astype(np.uint8)[:, :, None], 3, axis=-1
        )
    for name, pixels in [("C", color), ("N", normal), ("M", orm)]:
        emit(out, key + "_" + name, pixels, 94 if name == "N" else 91)


def stamp():
    from .bindings import fonts

    return sha256_bytes(
        json.dumps(
            [
                sha256_file(x)
                for x in (
                    CATALOG,
                    Path(__file__),
                    ROOT / "bindings.py",
                    ROOT / "gilding.py",
                    *fonts(),
                )
            ]
        ).encode()
    )


def validate(folder):
    receipt = folder / "ready.json"
    if not receipt.is_file():
        raise ValueError(f"Prepare the material library in {folder} first")
    data = json.loads(receipt.read_text())
    if data["code"] != stamp() or any(
        not (folder / k).is_file() or sha256_file(folder / k) != v
        for k, v in data["maps"].items()
    ):
        raise ValueError("Modified or stale material library. Use a fresh cache.")
    return sha256_file(receipt)


def prepare(base, out, fetch=False):
    if (out / "ready.json").is_file():
        validate(out)
        return
    for k in ITEMS:
        archive(base, k, fetch)
    out.mkdir(exist_ok=True, parents=True)
    for k in ITEMS:
        bundle(base, out, k)
    from .bindings import generate

    generate(out)
    from . import gilding

    gilding.generate(out)
    atomic_write_json(out / "sources.json", ITEMS)
    atomic_write_json(
        out / "ready.json",
        dict(
            code=stamp(),
            maps={
                p.name: sha256_file(p)
                for p in sorted(out.iterdir())
                if p.is_file()
                and p.suffix in (".jpg", ".png", ".json")
                and p.name != "ready.json"
            },
        ),
    )
    validate(out)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("base", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--fetch", action="store_true")
    prepare(**vars(cli.parse_args()))
