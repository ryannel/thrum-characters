"""Immutable review blobs and resumable dependency-keyed numerical work."""

from hashlib import sha256
import json
from pathlib import Path
import tempfile
import time
import os


def encode(obj):
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def digest(payload):
    return sha256(payload).hexdigest()


def key(obj):
    return digest(encode(obj))


def atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(data)
    os.replace(f.name, path)


class Cache:
    def __init__(self, home, plan):
        self.home = home
        self.plan = plan
        self.trace = []
        self.bytes = 0

    def read(self, path):
        data = path.read_bytes()
        self.bytes += len(data)
        return data

    def blob(self, data, suffix):
        name = digest(data) + "." + suffix
        target = self.home / "review" / name
        if not target.is_file() or self.read(target) != data:
            atomic(target, data)
        return name

    def stage(self, label, dependencies, fn):
        start = time.perf_counter()
        fingerprint = key(dependencies)
        folder = self.home / "work" / fingerprint
        receipt = folder / "result.json"
        valid = False
        if receipt.is_file():
            try:
                meta = json.loads(self.read(receipt))
                valid = (
                    meta["key"] == fingerprint
                    and key(meta["result"]) == meta["checksum"]
                    and all(
                        digest(self.read(folder / name)) == value
                        for name, value in meta["files"].items()
                    )
                )
            except (OSError, ValueError, TypeError, KeyError):
                valid = False
        status = "reuse" if valid else "stale" if folder.exists() else "build"
        if not valid and not self.plan:
            folder.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
                work = Path(tmp)
                result = fn(work)
                files = {f.name: digest(self.read(f)) for f in work.iterdir()}
                meta = dict(
                    key=fingerprint,
                    result=result,
                    checksum=key(result),
                    files=files,
                    seconds=time.perf_counter() - start,
                )
                folder.mkdir(exist_ok=True)
                for name in files:
                    os.replace(work / name, folder / name)
                atomic(receipt, encode(meta))
        active = valid or not self.plan
        self.trace.append(
            dict(
                stage=label,
                key=fingerprint,
                state=status,
                seconds=round(time.perf_counter() - start, 5),
                previousSeconds=round(meta["seconds"], 5) if active else None,
            )
        )
        return folder, meta["result"] if active else None
