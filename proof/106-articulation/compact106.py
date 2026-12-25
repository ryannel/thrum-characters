"""Lossless storage for the large temporary motion arrays only. Offline."""

import argparse
import hashlib
from io import BytesIO
from time import monotonic
from zipfile import ZipFile, ZIP_DEFLATED
import numpy as np
from cache100 import ROOT, valid, read, digest

OUT = ROOT / ".cache/review106"
CHUNK = 32


def files(tag):
    root = OUT / valid(tag)
    if root.is_symlink() or root.resolve().parent != OUT.resolve():
        raise ValueError("Check replay folder")
    if (root / "samples.json").is_file():
        doc = read(root / "samples.json")
        if digest(root / "mesh.npz") != doc["mesh"]:
            raise ValueError("Changed capture")
        v = np.load(root / "mesh.npz")["neutral"]
        yield root / "samples.npy", doc["samples"], len(doc["frames"]), v.size, 8
    elif (root / "export.json").is_file():
        doc = read(root / "export.json")
        src = OUT / valid(doc["source"]) / "samples.json"
        if digest(src) != doc["take"] or digest(root / "portrait.glb") != doc["clip"]:
            raise ValueError("Changed export")
        n = len(read(src)["frames"])
        for k in ("blender", "three"):
            rho = read(root / (k + ".json"))
            if rho["manifest"] != digest(root / "export.json") or rho["reader"] != k:
                raise ValueError("Changed decoder")
            yield root / (k + ".raw"), rho["samples"], n, doc["count"] * 3, 4
    else:
        raise ValueError("Check motion tag")


def store(path, target, n, cols, size):
    off = path.stat().st_size - n * cols * size
    if not 0 <= off <= 4096:
        raise ValueError("Check vertex count")
    with path.open("rb") as f, ZipFile(
        target, "x", compression=ZIP_DEFLATED, compresslevel=4
    ) as z:
        z.writestr("prefix", f.read(off))
        for i in range(0, n, CHUNK):
            count = min(n - i, CHUNK)
            a = (
                np.frombuffer(f.read(count * cols * size), np.uint8)
                .reshape(count, cols, size)
                .copy()
            )
            # Preserve the actual bits of each float, including tiny differences
            # between the live, Three.js and Blender paths.
            a[1:] = np.bitwise_xor(a[1:], a[:-1])
            z.writestr(str(i), a.transpose(2, 1, 0).tobytes())


def chunks(path, n, cols, size):
    with ZipFile(path) as z:
        if z.getinfo("prefix").file_size > 4096:
            raise ValueError("Check header")
        yield z.read("prefix")
        for i in range(0, n, CHUNK):
            count = min(n - i, CHUNK)
            if z.getinfo(str(i)).file_size != count * cols * size:
                raise ValueError("Check motion block")
            a = np.frombuffer(z.read(str(i)), np.uint8).reshape(size, cols, count)
            yield np.bitwise_xor.accumulate(a, axis=2).transpose(2, 1, 0).tobytes()


def motion(path, expected):
    """Read an unmodified motion array in its plain or compact representation."""
    if path.name not in ("samples.npy", "blender.raw", "three.raw"):
        raise ValueError("Check file kind")
    plain = path.is_file()
    if plain:
        if digest(path) != expected:
            raise ValueError("Changed original array")
        if path.name == "samples.npy":
            return np.load(path, mmap_mode="r")
        return np.memmap(path, dtype="f", mode="r")
    routes = {p: (sha, shape) for p, sha, *shape in files(path.parent.name)}
    if path not in routes or expected != routes[path][0]:
        raise ValueError("Mismatched motion receipt")
    raw = b"".join(chunks(path.with_suffix(path.suffix + ".xor.zip"), *routes[path][1]))
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("Motion array hash changed")
    if path.name == "samples.npy":
        a = np.load(BytesIO(raw))
        a.flags.writeable = False
        return a
    return np.frombuffer(raw, dtype="f")


def run(tags, mode):
    for tag in tags:
        for file, expected, *config in files(tag):
            t = monotonic()
            archive = file.with_suffix(file.suffix + ".xor.zip")
            if file.is_symlink() or archive.is_symlink():
                raise ValueError("Expected local scratch arrays")
            if file.exists() and digest(file) != expected:
                raise ValueError("Changed motion data")
            if mode in ("pack", "compact") and not archive.exists():
                store(file, archive, *config)
            h = hashlib.sha256()
            length = 0
            for b in chunks(archive, *config):
                length += len(b)
                h.update(b)
            if h.hexdigest() != expected:
                raise ValueError("Replayed hash differs from original receipt")
            if mode == "restore" and not file.exists():
                with file.open("xb") as f:
                    for part in chunks(archive, *config):
                        f.write(part)
                if digest(file) != expected:
                    raise ValueError("Check restored data")
            if mode == "compact" and file.exists():
                if archive.stat().st_size >= length or digest(file) != expected:
                    raise ValueError("Keep the plain array")
                file.unlink()
            print(
                tag,
                file.name,
                length,
                archive.stat().st_size,
                round(monotonic() - t, 2),
                flush=True,
            )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("pack", "verify", "restore", "compact"))
    cli.add_argument("tags", nargs="+")
    run(**vars(cli.parse_args()))
