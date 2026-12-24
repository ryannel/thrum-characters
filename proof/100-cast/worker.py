"""Loopback ComfyUI. Only new graph jobs, remote inputs and public pinned weights."""

from pathlib import Path
import sys
import time
import json
import hashlib
import subprocess as sp
from concurrent.futures import ThreadPoolExecutor
import requests
import shutil
import re

BASE = Path("ComfyUI")
SERVER = "http://127.0.0.1:8188"


def sha(f):
    with f.open("rb") as h:
        return hashlib.file_digest(h, "sha256").hexdigest()


def download(path, url, digest):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        part = path.with_suffix(".part")
        sp.run(
            [
                "curl",
                "-fsSL",
                "--proto",
                "=https",
                "--max-time",
                "750",
                "--retry",
                "2",
                url,
                "-o",
                str(part),
            ],
            check=True,
        )
        if sha(part) != digest:
            raise ValueError(path)
        part.rename(path)
    elif sha(path) != digest:
        raise ValueError(path)
    print("verified", path, flush=True)


def setup(early=False):
    import fcntl

    guard = open("start.lock", "a")
    try:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("Another server is already starting")
        return
    models = json.loads(Path("models.json").read_text())
    if not early:
        bootstrap()
    install(models, early)


def bootstrap():
    download(
        Path("comfy.tgz"),
        "https://codeload.github.com/Comfy-Org/ComfyUI/tar.gz/1d52500c4fc7e10521c0dca67363dacf8f90a913",
        "3b1c1e5d05fe2eecd38e9b9e1d02c1a886f16f25e0be17856b9699eb696bf1bf",
    )
    BASE.mkdir(exist_ok=True)
    sp.run(
        ["tar", "xzf", "comfy.tgz", "-C", str(BASE), "--strip-components=1"], check=True
    )


def install(models, early):
    with ThreadPoolExecutor(5) as pool:
        jobs = [
            pool.submit(download, BASE / "models" / name, *d)
            for name, d in models.items()
            if not early
        ]
        sp.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "-q",
                "--no-cache-dir",
                "-r",
                str(BASE / "requirements.txt"),
            ],
            check=True,
        )
        for job in jobs:
            job.result()
        if early:
            for name, d in models.items():
                if "minimax" in name:
                    continue
                target = BASE / "models" / name
                for _ in range(150):
                    if target.exists():
                        break
                    time.sleep(2)
                if not target.is_file() or sha(target) != d[1]:
                    raise ValueError(name)
    with open("versions.txt", "w") as file:
        sp.run([sys.executable, "-m", "pip", "freeze"], stdout=file, check=True)
    sp.run(
        [
            sys.executable,
            "-u",
            "main.py",
            "--listen",
            "127.0.0.1",
            "--offline",
            "--disable-metadata",
            "--disable-all-custom-nodes",
        ],
        cwd=BASE,
        check=True,
    )


def submit(k):
    if not re.fullmatch("[a-z][a-z0-9_]{0,49}", k):
        raise ValueError(k)
    d = Path(k)
    g = json.loads((d / "graph.json").read_bytes())
    plan = json.loads((d / "plan.json").read_bytes())
    if sha(d / "graph.json") != plan["sha"]:
        raise ValueError(k)
    for name, value in plan["inputs"].items():
        if not re.fullmatch("[a-z][a-z0-9_]{0,49}", name):
            raise ValueError(name)
        src = Path(name) / "image.png"
        if sha(src) != value:
            raise ValueError(name)
        target = BASE / "input" / (name + ".png")
        if not target.is_file():
            shutil.copyfile(src, target)
        if sha(target) != value:
            raise ValueError("Stale input")
    start = time.monotonic()
    (d / "submit").touch(exist_ok=False)
    res = requests.post(SERVER + "/prompt", json={"prompt": g}, timeout=30)
    if not res.ok:
        print(res.text[:1200], flush=True)
    res.raise_for_status()
    key = res.json()["prompt_id"]
    (d / "id").write_text(key)
    while time.monotonic() - start < 1800:
        item = requests.get(SERVER + "/history/" + key, timeout=20).json().get(key)
        if not item:
            time.sleep(0.6)
            continue
        (d / "history.json").write_text(json.dumps(item))
        if not item["status"]["completed"]:
            print(str(item["status"]["messages"][-1])[:410])
            raise RuntimeError(item["status"]["status_str"])
        out = item["outputs"]["save"]["images"]
        if len(out) != 1:
            raise ValueError("One frame per job")
        (BASE / "output" / out[0]["filename"]).rename(d / "image.png")
        (d / "digest").write_text(sha(d / "image.png"))
        print(k, round(time.monotonic() - start, 2), flush=True)
        return
    raise TimeoutError(k)


if __name__ == "__main__":
    if sys.argv[1:] == ["setup"]:
        setup()
    elif sys.argv[1:] == ["early"]:
        setup(True)
    elif len(sys.argv) == 2:
        submit(sys.argv[1])
    else:
        raise SystemExit(2)
