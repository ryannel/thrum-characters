"""Fetch only the pinned public model artifacts. No camera data or provider SDK."""

from pathlib import Path
import hashlib
import shutil
import subprocess
import os
import argparse
import time

CACHE = Path(__file__).resolve().parents[2] / ".cache" / "sculpt98" / "tools"
PREPROCESSOR = "53fd4cfbd0ad755107ce4fb9b33c97a823286be5"
PINS = {
    "normal": (
        "3480505c6690732dfdc91e7078213dba14844ab3",
        "853af9dbf0a62f9fe0e02f7bd39c129e5a35d5f1",
        "74283c838275d30022149e14b1512797c35c95b971f74a43fc010f1dd15ea012",
        6157412276,
    ),
    "pointmap": (
        "54215eb82a4d9cbeabdc5c2c2e1b09086212e6f1",
        "d0a14b0869b6d5249ef41e949dfe2fb86ba945cf",
        "8080030066063231a47f02ce65b9ae27d7f7510d6320c4842f815620c832ec00",
        6518452960,
    ),
}


def validate(p, h):
    if len(h) == 40:
        data = p.read_bytes()
        real = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
    else:
        with p.open("rb") as f:
            real = hashlib.file_digest(f, "sha256").hexdigest()
    if real != h:
        raise ValueError(f"Unverified model file {p.name}")
    return real


def files(key, fetch=False):
    base = CACHE / ("sapiens2-" + key + "-1b")
    if fetch and os.environ.get("THRUM_OFFLINE") == "1":
        raise ValueError("Offline")
    rev, config, model, size = PINS[key]
    base.mkdir(exist_ok=True, parents=True)
    for name, h in [
        ("config.json", config),
        ("preprocessor_config.json", PREPROCESSOR),
        ("model.safetensors", model),
    ]:
        path = base / name
        if not path.exists():
            if not fetch:
                raise FileNotFoundError(path)
            if shutil.disk_usage(base).free < size + 16 * 1024**3:
                raise OSError("Keep workspace headroom")
            partial = base / (name + ".part")
            url = f"https://huggingface.co/facebook/{base.name}/resolve/{rev}/{name}"
            if not partial.exists() or partial.stat().st_size != size:
                print("fetch", base.name, name, flush=True)
                subprocess.run(
                    [
                        "curl",
                        "-q",
                        "--fail",
                        "--location",
                        "--silent",
                        "--show-error",
                        "--proto",
                        "=https",
                        "--proto-redir",
                        "=https",
                        "--max-time",
                        "1300",
                        "--retry",
                        "3",
                        "--continue-at",
                        "-",
                        "--output",
                        str(partial),
                        url,
                    ],
                    check=True,
                )
            validate(partial, h)
            partial.replace(path)
        else:
            validate(path, h)
        print("verified", path.name, flush=True)
    return base


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("key", choices=list(PINS))
    cli.add_argument("--fetch", action="store_true")
    t = time.monotonic()
    files(**vars(cli.parse_args()))
    print("seconds", time.monotonic() - t)
