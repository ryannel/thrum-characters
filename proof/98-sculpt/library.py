"""Fetch only published anatomy data. The default command is an offline verification."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile
import subprocess
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2]
STORE = ROOT / ".cache/sculpt98"
ASSETS = STORE / "library"
BLENDER = "https://download.blender.org/demo/asset-bundles/human-base-meshes/human-base-meshes-bundle-v1.4.1.zip"
MHR = "https://github.com/facebookresearch/MHR/releases/download/v1.2.2/"
SOMA = "https://huggingface.co/nvidia/SOMA-X/resolve/75acbe89a5082d2d36f1150bde8fb7d7b8d77f42/"


def obtain(file, url, sha, download):
    path = ASSETS / file
    if not path.exists():
        if not download or os.environ.get("THRUM_OFFLINE") == "1":
            raise FileNotFoundError(f"Missing {path}. Run library.py --fetch once.")
        data = subprocess.check_output(
            [
                "curl",
                "--fail",
                "--silent",
                "--show-error",
                "--location",
                "--max-time",
                "180",
                url,
            ]
        )
        if sha256(data).hexdigest() != sha:
            raise ValueError(f"Unexpected download for {file}")
        with tempfile.NamedTemporaryFile(dir=ASSETS, delete=False) as temp:
            temp.write(data)
        os.replace(temp.name, path)
    if sha256(path.read_bytes()).hexdigest() != sha:
        raise ValueError(f"Checksum mismatch on {path}")
    print(path.name, path.stat().st_size, "verified", flush=True)
    return path


def main(download=False):
    ASSETS.mkdir(parents=True, exist_ok=True)
    pack = obtain(
        "blender-1.4.1.zip",
        BLENDER,
        "811f43accbb31a88266d932f8f5563b2d13586fca0ba2693aad1f5fe582b3515",
        download,
    )
    with ZipFile(pack) as z:
        asset = z.read("human-base-meshes-bundle-v1.4.1/human_base_meshes_bundle.blend")
        file = ASSETS / "human-base.blend"
        if not file.exists():
            file.write_bytes(asset)
        if file.read_bytes() != asset:
            raise ValueError("Blender library changed")
    mhr = json.loads(
        obtain(
            "mhr-index.json",
            MHR + "mhr-assets-v1.json",
            "b937a5e5b5b0ba3775fd82b844b06fe317bdd9e8238a29b6cab05bd35cdfa22a",
            download,
        ).read_bytes()
    )
    for item in (mhr["common"], mhr["lods"]["0"]):
        name = item["filename"]
        obtain(name, MHR + name, item["sha256"], download)
    soma = json.loads(
        obtain(
            "soma-index.json",
            SOMA + "SOMA-X-HF-MANIFEST.json",
            "a692a3752ce494062d7bfe81bf34226a026b5c86abf9d4bb7778baa2cd42e850",
            download,
        ).read_bytes()
    )
    for item in soma["files"]:
        if item["path"] in ("SOMA_neutral.npz", "SOMA_procedural_transforms.json"):
            obtain(item["path"], SOMA + item["path"], item["sha256"], download)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--fetch", action="store_true")
    main(cli.parse_args().fetch)
