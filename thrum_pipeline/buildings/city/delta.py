"""Incremental HTTP releases. Reference identical geometry by its content digest."""

import argparse
import gzip
from pathlib import Path
import re
from .addresses import read
from ...receipts import atomic_write_bytes, atomic_write_json, sha256_file


def checked(folder, key, info):
    if not re.fullmatch(r"[a-f0-9]{64}\.(?:jpg|png|bin|gltf)", key):
        raise ValueError("Unknown resource name")
    path = folder / key
    if (
        not path.is_file()
        or path.stat().st_size != info["bytes"]
        or sha256_file(path) != key[:64]
    ):
        raise ValueError(f"Stale resource {key} in {folder}")
    return path


def binary(path):
    data = path.read_bytes()
    return dict(
        sha256=sha256_file(path),
        bytes=len(data),
        gzip=len(gzip.compress(data, compresslevel=3, mtime=0)),
    )


def create(base, edition, out):
    """The HTTP viewer embeds its manifest. Keep world.json for the next update."""
    prior = read(base / "world.json")["files"]
    required = read(edition / "world.json")["files"]
    added = sorted(set(required) - set(prior))
    links = {}
    for key, info in required.items():
        folder = edition if key in added else base
        path = checked(folder, key, info)
        if folder == edition:
            links[key] = path
    names = ["index.html", "world.json"]
    if (edition / "CREDIT.txt").exists():
        names.append("CREDIT.txt")
    mutable = {name: binary(edition / name) for name in names}
    report = dict(
        previous={k: sha256_file(base / k) for k in ("world.json", "index.html")},
        replace=mutable,
        added=added,
        inherited=len(required) - len(added),
        resource_bytes=sum(required[k]["bytes"] for k in added),
        gzip_resources=sum(required[k]["gzip"] for k in added),
    )
    report["transfer_gzip_bytes"] = report["gzip_resources"] + sum(
        v["gzip"] for v in mutable.values()
    )
    out.mkdir(exist_ok=False, parents=True)
    for k, path in links.items():
        atomic_write_bytes(out / k, path.read_bytes())
    for name in names:
        atomic_write_bytes(out / name, (edition / name).read_bytes())
    atomic_write_json(out / "delta.json", report)
    return report


def apply(base, delta, out):
    """Reconstruct a separate serving tree from an older HTTP tree and a patch."""
    report = read(delta / "delta.json")
    for key in ("index.html", "world.json"):
        if sha256_file(base / key) != report["previous"][key]:
            raise ValueError("Wrong baseline for this update")
    replacements = report["replace"]
    if (
        not {"index.html", "world.json"}
        <= set(replacements)
        <= {"index.html", "world.json", "CREDIT.txt"}
    ):
        raise ValueError("Invalid replacement list")
    for key, record in replacements.items():
        if sha256_file(delta / key) != record["sha256"]:
            raise ValueError("Corrupt release metadata")
    files = read(delta / "world.json")["files"]
    added = set(report["added"])
    if added != set(files) - set(read(base / "world.json")["files"]):
        raise ValueError("Update does not match the previous release")
    sources = {
        k: checked(delta if k in added else base, k, v) for k, v in files.items()
    }
    out.mkdir(exist_ok=False, parents=True)
    for key, path in sources.items():
        atomic_write_bytes(out / key, path.read_bytes())
    for key in replacements:
        atomic_write_bytes(out / key, (delta / key).read_bytes())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("delta", type=Path)
    p.add_argument("out", type=Path)
    apply(**vars(p.parse_args()))
