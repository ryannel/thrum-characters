"""Pinned USC ICT-FaceKit Light intake. Only an explicit --fetch uses the network."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tarfile
from tempfile import NamedTemporaryFile

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "workspace/m0-anatomy/ict"
UPSTREAM = WORK.parent / "upstream/ict"
SOURCE = UPSTREAM / "ICT-FaceKit.tar.gz"
REV = "da5f95a607f5e6b37755b38d3385d7f2853732e5"
URL = f"https://codeload.github.com/USC-ICT/ICT-FaceKit/tar.gz/{REV}"
SHA256 = "425663f4b9773b898b5f50ed98e995d5927f3edda4ea91e1a8ac29ae803032fa"
LICENSE = "b20a78d8fc51657e14f3e00c8abb538d786ad00aa63210328c22565e583167e1"
CACHE = WORK / "Light.npz"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def acquire():
    if SOURCE.exists():
        return
    if os.environ.get("THRUM_OFFLINE") == "1":
        raise RuntimeError("THRUM_OFFLINE=1 precludes --fetch")
    UPSTREAM.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=UPSTREAM) as tmp:
        subprocess.run(["curl", "-fsSL", "--retry", "2", "--max-time", "300",
                        "--max-filesize", "230000000", URL, "-o", tmp.name], check=True)
        if digest(Path(tmp.name)) != SHA256:
            raise ValueError(f"{URL} no longer matches pinned archive SHA-256")
        # A concurrent reader can never see a partially written tarball.
        os.link(tmp.name, SOURCE)


def vertices(blob):
    section = blob[blob.index(b"\nv ") + 3:blob.index(b"\nvt ")]
    xyz = np.fromstring(section.replace(b"\nv ", b" "), sep=" ").reshape(26719, 3)
    # Source cm, +Y up, +Z forward -> trial mm, +Z up, -Y forward.
    return xyz[:, [0, 2, 1]] * [10, -10, 10]


def topology(blob):
    uv = []
    polys = []
    uv_polys = []
    for line in blob.splitlines():
        if line.startswith(b"vt "):
            uv.append([float(c) for c in line.split()[1:3]])
        if line.startswith(b"f "):
            corners = [tuple(int(i) - 1 for i in c.split(b"/")[:2]) for c in line.split()[1:]]
            if len(corners) == 3:
                corners.append((-1, -1))
            verts, loops = zip(*corners, strict=True)
            polys.append(verts)
            uv_polys.append(loops)
    return dict(polys=np.asarray(polys, np.int32), uv=np.asarray(uv, np.float64),
                uv_polys=np.asarray(uv_polys, np.int32))


def prepare():
    if not SOURCE.is_file():
        raise FileNotFoundError(f"{SOURCE} is missing. Run ict_source.py --fetch once.")
    if digest(SOURCE) != SHA256:
        raise ValueError("ICT-FaceKit archive failed SHA-256 verification")
    WORK.mkdir(exist_ok=True, parents=True)
    raw = {}
    hashes = {}
    with tarfile.open(SOURCE, "r|gz") as archive:
        for member in archive:
            prefix = f"ICT-FaceKit-{REV}/"
            if not member.isfile() or not member.name.startswith(prefix):
                continue
            name = member.name[len(prefix):]
            if name in {"LICENSE", "CREDITS.md", "README.md"}:
                data = archive.extractfile(member).read()
                (UPSTREAM / name).write_bytes(data)
            elif name == "FaceXModel/vertex_indices.json":
                data = archive.extractfile(member).read()
                idx = json.loads(data)
            elif name.startswith("FaceXModel/") and name.endswith(".obj"):
                data = archive.extractfile(member).read()
                raw[Path(name).stem] = vertices(data)
                if name == "FaceXModel/generic_neutral_mesh.obj":
                    mesh = topology(data)
            else:
                continue
            hashes[name] = hashlib.sha256(data).hexdigest()
    if hashes["LICENSE"] != LICENSE:
        raise ValueError("Missing or altered USC notice")
    paths = idx["expressions"]
    if len(paths) != 53 or len(mesh["polys"]) != 26384:
        raise ValueError("Unexpected Light topology or expression set")
    neutral = raw["generic_neutral_mesh"]
    np.savez_compressed(
        CACHE,
        **mesh, neutral=neutral, landmarks=idx["idx_to_landmark_verts"],
        names=paths, facs=np.stack([raw[k] - neutral for k in paths]),
        pca=np.stack([raw[f"identity{i:03d}"] - neutral for i in range(100)]),
    )
    receipt = dict(license="MIT", credit="Copyright (c) 2020 USC Institute for Creative Technologies",
                   url=URL, archive=SHA256, members=hashes, cache=digest(CACHE))
    (WORK / "source.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")


def load():
    receipt = WORK / "source.json"
    if not (CACHE.exists() and receipt.exists()):
        prepare()
    record = json.loads(receipt.read_text())
    if (record["archive"] != SHA256 or digest(CACHE) != record["cache"] or
            digest(UPSTREAM / "LICENSE") != LICENSE):
        raise ValueError("ICT cache or notice changed. Verify source with ict_source.py.")
    with np.load(CACHE, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true", help="Download missing MIT archive once")
    if parser.parse_args().fetch:
        acquire()
    prepare()
    print(SHA256, SOURCE.relative_to(ROOT))
    print(LICENSE, (UPSTREAM / "LICENSE").relative_to(ROOT))
    print(digest(CACHE), CACHE.relative_to(ROOT))
