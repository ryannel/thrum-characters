"""Private, loopback-only ComfyUI for the Orla experiment."""

import concurrent.futures
import hashlib
import json
from pathlib import Path
import subprocess as sp
import sys
import time
import requests

root = Path("ComfyUI")
url = "http://127.0.0.1:8188"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(path, source, sha):
    path.parent.mkdir(exist_ok=True, parents=True)
    if not path.exists():
        tmp = path.with_suffix(".part")
        sp.run(
            [
                "curl",
                "-fsSL",
                "--proto",
                "=https",
                "--max-time",
                "700",
                source,
                "-o",
                str(tmp),
            ],
            check=True,
        )
        if digest(tmp) != sha:
            raise ValueError(path)
        tmp.replace(path)
    elif digest(path) != sha:
        raise ValueError(path)
    print("verified", path, flush=True)


def setup():
    models = json.loads(Path("krea.json").read_bytes())
    fetch(
        Path("comfy.tgz"),
        "https://codeload.github.com/Comfy-Org/ComfyUI/tar.gz/1d52500c4fc7e10521c0dca67363dacf8f90a913",
        "3b1c1e5d05fe2eecd38e9b9e1d02c1a886f16f25e0be17856b9699eb696bf1bf",
    )
    root.mkdir(exist_ok=True)
    sp.run(
        ["tar", "xzf", "comfy.tgz", "-C", str(root), "--strip-components=1"], check=True
    )
    with concurrent.futures.ThreadPoolExecutor(6) as pool:
        jobs = [
            pool.submit(
                fetch,
                (root if k.startswith("custom_nodes/") else root / "models") / k,
                *v,
            )
            for k, v in models.items()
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
                "ComfyUI/requirements.txt",
            ],
            check=True,
        )
        for job in jobs:
            job.result()
    with open("versions.txt", "w") as out:
        sp.run([sys.executable, "-m", "pip", "freeze"], stdout=out, check=True)
    nodes = sorted({k.split("/")[1] for k in models if k.startswith("custom_nodes/")})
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
            *(["--whitelist-custom-nodes", *nodes] if nodes else []),
        ],
        cwd=root,
        check=True,
    )


def run(name):
    start = time.monotonic()
    graph = json.loads(Path(name + ".json").read_bytes())
    response = requests.post(url + "/prompt", json={"prompt": graph}, timeout=30)
    print(response.text[:1500], flush=True)
    key = response.json()["prompt_id"]
    while time.monotonic() - start < 900:
        row = requests.get(url + "/history/" + key, timeout=20).json().get(key)
        if row:
            Path(name + ".history").write_text(json.dumps(row))
            if not row["status"]["completed"]:
                raise RuntimeError(row["status"]["status_str"])
            path = root / "output" / row["outputs"]["save"]["images"][0]["filename"]
            path.rename(name + ".png")
            Path(name + ".sha").write_text(digest(Path(name + ".png")))
            print(name, round(time.monotonic() - start, 2), flush=True)
            return
        time.sleep(1)
    raise TimeoutError(key)


if __name__ == "__main__":
    if sys.argv[1:] == ["setup"]:
        setup()
    else:
        for name in sys.argv[1:]:
            run(name)
