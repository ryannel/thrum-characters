"""One bounded Canadian RunPod rental for the two Orla renders. No automatic retries."""
import argparse
from datetime import datetime, timezone, timedelta
import ipaddress
import json
from pathlib import Path
import secrets
import subprocess as sp
import time
import requests

from h3 import HERE, PORTRAIT, digest, write

ROOT = HERE.parents[1]
CACHE = ROOT / ".cache/body83/h3"
API = "https://api.runpod.io/v2/"
IMAGE = "runpod/pytorch:1.2.0-cu1281-torch291-ubuntu2404"
PLANS = {
    "a100": ("NVIDIA A100 80GB PCIe", ["CA-MTL-3"], 2.09, 70),
    "h200": ("NVIDIA H200", ["CA-MTL-4", "CA-MTL-3"], 5.29, 30),
    "h100": ("NVIDIA H100 80GB HBM3", ["CA-MTL-1"], 4.39, 36),
}
CODE = ["h3.py", "h3_setup.py", "h3-models.json"]


def api(method, path, body=None):
    token = next(line.split("=", 1)[1].strip().strip(chr(34)+chr(39))
                 for line in (ROOT / ".env").read_text().splitlines() if line.startswith("RUNPOD_API_KEY="))
    response = requests.request(method, API + path, headers={"Authorization": "Bearer " + token},
                                json=body, timeout=(15, 80), allow_redirects=False)
    if response.status_code == 404 and method == "GET" and path.startswith("pods/"):
        return None
    if not response.ok:
        raise RuntimeError(f"RunPod {method} {path} {response.status_code}: "
                           + response.text.replace(token, "[redacted]")[:240])
    return response.json() if response.content else {}


def create(tier):
    gpu, allowed, limit, minutes = PLANS[tier]
    price = next(v for v in api("GET", "catalog/gpus")["gpus"] if v["id"] == gpu)["price"]["secure"]
    if not 0 < price <= limit or (price + 160*.1/720)*minutes/60 > 3:
        raise ValueError(f"Requote {price}")
    key = CACHE / "ssh"
    if not key.exists():
        sp.run(["ssh-keygen", "-q", "-t", "ed25519", "-f", key, "-N", "", "-C", "orla-h3"], check=True)
    name = "orla-h3-" + secrets.token_hex(5)
    expiry = datetime.now(timezone.utc) + timedelta(minutes=minutes)
    spec = dict(name=name, image=IMAGE, disk=160, ports=["22/tcp"], cloud="SECURE",
                dataCenterIds=allowed, gpu=dict(id=gpu, count=1), stopAt=expiry.isoformat(timespec="seconds"),
                env={"PUBLIC_KEY": key.with_suffix(".pub").read_text().strip()})
    with (CACHE / "requested.json").open("x") as f:
        json.dump(dict(tier=tier, name=name, stopAt=spec["stopAt"]), f)
    print("Creating", name, price, spec["stopAt"], flush=True)
    data = api("POST", "pods", spec)
    write(CACHE / "pod.json", dict(id=data["id"], name=name, tier=tier, stopAt=spec["stopAt"]))
    print("Pod created", data["id"])


def pod():
    return json.loads((CACHE / "pod.json").read_bytes())


def status():
    plan = pod()
    data = api("GET", "pods/" + plan["id"])
    if not data or data["name"] != plan["name"]:
        raise RuntimeError("Pod is missing or changed")
    summary = {k: data.get(k) for k in ("name", "status", "dataCenterId", "cost", "createdAt", "stopAt")}
    print(summary, flush=True)
    gpu, regions, rate, _ = PLANS[plan["tier"]]
    if (data["dataCenterId"] not in regions or data["gpu"]["id"] != gpu
            or data["gpu"]["count"] != 1 or data["cloud"] != "SECURE"
            or not data.get("stopAt") or not 0 < float(data["cost"]) <= rate + .03
            or datetime.fromisoformat(data["stopAt"]) > datetime.fromisoformat(plan["stopAt"])):
        raise ValueError("Check actual placement, GPU, price and stop time before use")
    write(CACHE / "billing.json", summary)
    return (data.get("ssh") or {}).get("direct")


def terminate(folder=CACHE):
    p = json.loads((folder / "pod.json").read_bytes())
    path = "pods/" + p["id"]
    details = api("GET", path)
    if details is not None:
        if details["name"] != p["name"]:
            raise ValueError("Changed pod")
        api("DELETE", path)
    for _ in range(20):
        if api("GET", path) is None:
            write(folder / "deleted.json", dict(id=p["id"], verified=datetime.now(timezone.utc).isoformat()))
            print("Confirmed deleted")
            return
        time.sleep(3)
    raise RuntimeError("Termination pending. Check exact Pod ID.")


def transport(endpoint, folder=CACHE):
    if not endpoint:
        raise RuntimeError("Waiting for direct SSH")
    host = "root@" + str(ipaddress.ip_address(endpoint["host"]))
    port = str(int(endpoint["port"]))
    auth = ["-i", str(folder / "ssh"), "-o", "IdentitiesOnly=yes", "-o", "BatchMode=yes",
            "-o", "ConnectTimeout=12", "-o", "StrictHostKeyChecking=accept-new",
            "-o", "UserKnownHostsFile=" + str(folder / "hosts")]
    ssh = ["ssh", *auth, "-p", port, host]
    scp = ["scp", "-q", *auth, "-P", port]
    return ssh, scp, host


def connect(action):
    ssh, scp, host = transport(status())
    base = "/root/orla"
    def run(command):
        sp.run(ssh + ["cd " + base + " && " + command], check=True)

    def send(files, dest):
        sp.run(scp + files + [host + ":" + base + "/" + dest], check=True)

    if action == "setup":
        sp.run(ssh + ["mkdir -p " + base + " && nvidia-smi --query-gpu=name,memory.total --format=csv"], check=True)
        send([HERE / name for name in CODE], "")
        run("python -m venv --system-site-packages --without-pip env && "
            "(nohup env/bin/python -u h3_setup.py >setup.log 2>&1 </dev/null &)")
    elif action == "logs":
        run("for f in setup.log setup2.log comfy.log worker.log; do if test -f $f; then tail -c 1200 $f | tr '\\r' '\\n' | tail -10; fi; done")
    elif action == "render":
        run("grep -qx READY setup*.log && curl -fsS http://127.0.0.1:8188/system_stats >/dev/null")
        if (digest(CACHE / "portrait.png") != PORTRAIT or
                digest(CACHE / "body.png") != "59e8b457526833eeddd3e45c1ac42b4336f6a8a01542d41b8d2f33e926a2c293"):
            raise ValueError("Changed guide files")
        send([CACHE / "body.png", CACHE / "portrait.png"], "ComfyUI/input/")
        send([HERE / "h3.py"], "")
        run("(nohup env/bin/python -u h3.py worker >worker.log 2>&1 </dev/null &)")
    elif action in ("fetch", "fetch-a", "fetch-b"):
        variants = {"fetch-a": ["description"], "fetch-b": ["portrait"]}
        for variant in variants.get(action, ["description", "portrait"]):
            dest = CACHE / variant
            dest.mkdir(exist_ok=True)
            files = [host + ":" + base + "/" + variant + "/" + name
                     for name in ["receipt.json", "graph.json", "image.png"]]
            sp.run(scp + files + [dest], check=True)
            receipt = json.loads((dest / "receipt.json").read_bytes())
            if digest(dest / "image.png") != receipt["sha256"] or digest(dest / "graph.json") != receipt["graph"]:
                raise ValueError("Transfer mismatch")
            print(variant, receipt["seconds"], receipt["sha256"], flush=True)
        sp.run(scp + [host + ":" + base + "/versions.txt", CACHE], check=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=["create", "status", "setup", "logs", "render",
                                        "fetch-a", "fetch-b", "fetch", "terminate"])
    cli.add_argument("--gpu", choices=PLANS, default="a100")
    args = cli.parse_args()
    if args.action == "create":
        create(args.gpu)
    elif args.action == "terminate":
        terminate()
    elif args.action == "status":
        print("SSH assigned", bool(status()))
    else:
        connect(args.action)
