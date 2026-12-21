"""Pod-only bootstrap. Bind ComfyUI to loopback and verify all weights before upload."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess as sp
import sys
import time
from urllib.request import urlopen
from h3 import digest, LOCK, SERVER

os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
root = Path("ComfyUI")


def run(*args):
    sp.run(args, check=True)


def fetch(path):
    spec = LOCK["files"][path]
    dest = root / "models" / path
    dest.parent.mkdir(exist_ok=True, parents=True)
    if not dest.exists():
        url = f'https://huggingface.co/{LOCK["repo"]}/resolve/{LOCK["revision"]}/{path}'
        tmp = dest.with_suffix(".part")
        print("Downloading", path, flush=True)
        run("curl", "--fail", "--silent", "--show-error", "--location", "--proto", "=https",
            "--connect-timeout", "30", "--max-time", "1300", "--output", str(tmp), url)
        if tmp.stat().st_size != spec["size"] or digest(tmp) != spec["sha256"]:
            raise ValueError(f"Unverified weights {path}")
        tmp.replace(dest)
    elif digest(dest) != spec["sha256"]:
        raise ValueError(path)
    print("Verified", path, flush=True)


def setup():
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    print(torch.cuda.get_device_name(), torch.__version__, flush=True)
    if not (root / "main.py").exists():
        url = "https://codeload.github.com/Comfy-Org/ComfyUI/tar.gz/" + LOCK["comfyui"]
        run("curl", "-fsSL", "--proto", "=https", url, "-o", "src.tgz")
        if digest(Path("src.tgz")) != "3b1c1e5d05fe2eecd38e9b9e1d02c1a886f16f25e0be17856b9699eb696bf1bf":
            raise ValueError("Check upstream archive")
        root.mkdir(exist_ok=True)
        run("tar", "-xzf", "src.tgz", "-C", str(root), "--strip-components=1")
    with ThreadPoolExecutor(3) as pool:
        futures = [pool.submit(fetch, path) for path in LOCK["files"]]
        run(sys.executable, "-m", "pip", "install", "--no-cache-dir", "-q",
            "-r", "ComfyUI/requirements.txt", "comfy-script[runtime]==" + LOCK["comfyscript"])
        for f in futures:
            f.result()
    with open("versions.txt", "w") as out:
        sp.run([sys.executable, "-m", "pip", "list", "--format=freeze"], stdout=out, check=True)
    with open("comfy.log", "w") as log:
        proc = sp.Popen([sys.executable, "-u", "main.py", "--listen", "127.0.0.1",
                         "--port", "8188", "--offline", "--disable-all-custom-nodes",
                         "--disable-metadata"], cwd=root, stdout=log, stderr=sp.STDOUT,
                        start_new_session=True)
    for _ in range(120):
        if proc.poll() is not None:
            raise RuntimeError("Server exited, see comfy.log")
        try:
            with urlopen(SERVER + "/object_info/MiniMaxH3ImageConditioning", timeout=5) as response:
                if b"MiniMaxH3ImageConditioning" in response.read():
                    print("READY", flush=True)
                    return
        except OSError:
            pass
        time.sleep(2)
    raise RuntimeError("Server did not load")


if __name__ == "__main__":
    setup()
