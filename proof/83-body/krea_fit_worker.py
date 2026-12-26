"""On the paid fitting worker only. Run a depth test beside the original private server."""

import json
from pathlib import Path
import subprocess as sp
import sys
import time
import requests

import krea_worker as worker

DEPTH = "http://127.0.0.1:8189"
ALLOWED = {
    "custom_nodes/depth/nodes.py",
    "custom_nodes/depth/__init__.py",
    "loras/depth-control-lora.safetensors",
}


def models():
    pins = json.loads(Path("depth-pins.json").read_bytes())
    if set(pins) != ALLOWED:
        raise ValueError("Check controller pins")
    for k, (url, sha) in pins.items():
        p = worker.root if k.startswith("custom_nodes/") else worker.root / "models"
        worker.fetch(p / k, url, sha)


def idle(url):
    queue = requests.get(url + "/queue", timeout=10).json()
    if queue["queue_running"] or queue["queue_pending"]:
        raise RuntimeError("Wait for active jobs")


def serve():
    models()
    idle(worker.url)
    requests.post(
        worker.url + "/free",
        json={"unload_models": True, "free_memory": True},
        timeout=15,
    ).raise_for_status()
    time.sleep(2)
    sp.run(
        [
            sys.executable,
            "-u",
            "main.py",
            "--listen",
            "127.0.0.1",
            "--port",
            "8189",
            "--offline",
            "--disable-metadata",
            "--disable-all-custom-nodes",
            "--whitelist-custom-nodes",
            "depth",
            "--user-directory",
            str(Path("depth-user").resolve()),
            "--temp-directory",
            str(Path("depth-temp").resolve()),
        ],
        cwd=worker.root,
        check=True,
    )


def check():
    for _ in range(60):
        try:
            r = requests.get(DEPTH + "/object_info/Krea2ControlApply", timeout=4)
            if r.ok and "Krea2ControlApply" in r.json():
                print("Verified depth adapter on local port 8189", flush=True)
                return
        except requests.ConnectionError:
            pass
        time.sleep(2)
    raise RuntimeError("Check depth service")


if __name__ == "__main__":
    if sys.argv[1:] == ["serve"]:
        serve()
    elif sys.argv[1:] == ["check"]:
        check()
    elif sys.argv[1:] == ["models"]:
        models()
    else:
        idle(worker.url)
        worker.url = DEPTH
        for n in sys.argv[1:]:
            g = json.loads(Path(n + ".json").read_bytes())
            if (
                not n.startswith("dt")
                or g["apply"]["class_type"] != "Krea2ControlApply"
            ):
                raise ValueError("Check depth job")
            worker.run(n)
