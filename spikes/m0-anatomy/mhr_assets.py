"""Read the pinned MHR release without materializing the 2.76 GB pose basis.

Only the explicit --fetch entry point uses the network. The existing LOD0
cache has the unused corrective basis stripped. LOD1 is read in archive order
from the release, retaining only the same nine geometry, skin and metadata arrays.
"""

from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import tempfile
from zipfile import ZipFile

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
LIB = ROOT / ".cache/sculpt98/library"
UPSTREAM = ROOT / "workspace/m0-anatomy/upstream"
OUT = ROOT / "workspace/m0-anatomy/mhr"
RELEASE = "https://github.com/facebookresearch/MHR/releases/download/v1.2.2/"
LOD1 = UPSTREAM / "mhr-assets-v1-lod1.zip"
TEETH = ROOT / "templates/teeth/teeth_base/teeth_base.obj"
TONGUE = ROOT / "templates/tongue/tongue01/tongue01.obj"
PINS = {
    LIB / "rig.npz": "58edb549bda280c0f42a991b5d7f623cf5193c95afc524b252bf0c546de276b7",
    LIB / "mhr.npz": "612f2e4c1e56a1b80ed3c6ea75543dcfd646411fff6e561aacde2118be16ccfa",
    LIB / "mhr-index.json": "b937a5e5b5b0ba3775fd82b844b06fe317bdd9e8238a29b6cab05bd35cdfa22a",
    LIB / "mhr-assets-v1-common.zip": "e8fa874ccdaa12a87ee830d5aac84581c68bde6dceb919836d75c39671c05724",
    LIB / "mhr-assets-v1-lod0.zip": "9fb40c41bb2a629c670c2133bde36341546ee37a08ed0128ea2cbe3eb8fb9183",
    LOD1: "2ce8cb91de90873ec80813a0c587344738496819ba3f09fefbc5393c40dc6e2e",
    TEETH: "f55198069e55d360c4b4cc7ecb1cc292b2c7665753ab8b65eabf46a8783f2875",
    TONGUE: "12f4a6a9f85abae2ce3b4aa42d8119e1f679a437e0e89cb928ec68b29a7a1587",
}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch():
    if LOD1.exists():
        if digest(LOD1) != PINS[LOD1]:
            raise ValueError(f"{LOD1.name} already exists with wrong SHA-256")
        return
    if os.environ.get("THRUM_OFFLINE"):
        raise RuntimeError("Explicit download refused in offline mode")
    import urllib.request
    import shutil

    UPSTREAM.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=UPSTREAM) as tmp:
        with urllib.request.urlopen(RELEASE + LOD1.name, timeout=120) as stream:
            shutil.copyfileobj(stream, tmp)
        tmp.flush()
        if digest(Path(tmp.name)) != PINS[LOD1]:
            raise ValueError("MHR LOD1 download corrupted")
        shutil.copyfile(tmp.name, LOD1)


@lru_cache(maxsize=1)
def check():
    for path, want in PINS.items():
        if digest(path) != want:
            raise ValueError(f"Bad SHA-256 for {path}")
    index = json.loads((LIB / "mhr-index.json").read_text())
    for item in (index["common"], index["lods"]["0"], index["lods"]["1"]):
        path = LOD1 if item["filename"] == LOD1.name else LIB / item["filename"]
        if item["sha256"] != PINS[path] or path.stat().st_size != item["size"]:
            raise ValueError("MHR release mismatch")


@lru_cache(maxsize=2)
def source(lod):
    check()
    if lod == 0:
        with np.load(LIB / "mhr.npz") as data:
            return dict(data)
    if lod != 1:
        raise ValueError("M0-B compares MHR LODs 0 and 1 only")
    with ZipFile(LOD1) as archive, archive.open("lod1.npz") as stream:
        with ZipFile(stream) as nested:
            arrays = {}
            for name in nested.namelist():
                if name != "corrective_blendshapes.npy":
                    with nested.open(name) as fp:
                        arrays[name.removesuffix(".npy")] = np.lib.format.read_array(fp, allow_pickle=False)
    if arrays["lod"].item() != 1:
        raise ValueError("Expected MHR LOD1")
    return arrays


@lru_cache(maxsize=1)
def rig():
    check()
    with np.load(LIB / "rig.npz") as data:
        raw = data["inverse_bind_pose"].astype(float)
        joints = Rotation.from_quat(raw[:, 3:7]).inv().apply(-raw[:, :3] / raw[:, 7:])
        return dict(zip(data["joint_names"].tolist(), joints * 10.0, strict=True))


def convert(v):
    """Right-handed MHR centimetres (+Y up +Z forward) to Blender-axis mm."""
    return v[..., [0, 2, 1]].astype(float) * [10, -10, 10]


def islands(faces, n):
    i = faces.ravel()
    j = np.roll(faces, 1, axis=1).ravel()
    graph = coo_matrix((np.ones(len(i)), (i, j)), shape=(n, n))
    return connected_components(graph, directed=False)[1]


@lru_cache(maxsize=2)
def donor(path):
    check()
    vertices, uv, faces = [], [], []
    for line in path.read_text().splitlines():
        bits = line.split()
        if bits[:1] == ["v"]:
            vertices.append(bits[1:4])
        elif bits[:1] == ["vt"]:
            uv.append(bits[1:3])
        elif bits[:1] == ["f"]:
            faces.append([[int(k) - 1 for k in pair.split("/")[:2]] for pair in bits[1:]])
    q, uvq = np.array(faces, dtype=np.int32).transpose(2, 0, 1)
    return convert(np.asarray(vertices, float)) * 10, q, np.asarray(uv, float)[uvq]


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true", help="explicit network opt-in for missing LOD1")
    args = parser.parse_args()
    if args.fetch:
        fetch()
    check()
    for path, sha in PINS.items():
        print(sha, path.relative_to(ROOT))
    UPSTREAM.mkdir(parents=True, exist_ok=True)
    with ZipFile(LOD1) as z:
        (UPSTREAM / "MHR-LICENSE.txt").write_bytes(z.read("LICENSE.txt"))
