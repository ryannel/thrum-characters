"""Time-limited accelerator. No paid actions during planning or offline replay.

Only this study's generated inputs. All services are loopback-only except SSH.
Record submission before sending it. Never resubmit or reopen a lease on failure.
"""

import argparse
import os
import secrets
import time
from datetime import datetime, timezone, timedelta
import subprocess as sp
from cache100 import (
    HERE,
    LEASE,
    read,
    write,
    digest,
    valid,
    models,
    folder,
    photo,
    pin,
    verify,
)
from h3_pod import api, transport, terminate, IMAGE
from h3_session import catalog, price_at
from PIL import Image

REMOTE = "/root/cast100"
DEVICES = {
    "a40": ("NVIDIA A40", "CA-MTL-1", 0.59, 112),
    "a100": ("NVIDIA A100 80GB PCIe", "CA-MTL-3", 2.09, 80),
    "h100": ("NVIDIA H100 80GB HBM3", "CA-MTL-1", 4.39, 55),
}


def now():
    return datetime.now(timezone.utc)


def create(d, device):
    gpu, dc, rate, minutes = DEVICES[device]
    if d.exists():
        raise FileExistsError(d)
    if any(
        (f / "requested.json").exists()
        and not (f / "deleted.json").exists()
        and not (f / "refused.json").exists()
        for f in LEASE.iterdir()
    ):
        raise ValueError("Check prior lease")
    price = price_at(*catalog(), gpu, dc, rate)
    if price is None:
        raise ValueError("Requote")
    d.mkdir(mode=0o700, parents=True, exist_ok=False)
    sp.run(
        [
            "ssh-keygen",
            "-q",
            "-t",
            "ed25519",
            "-f",
            str(d / "ssh"),
            "-N",
            "",
            "-C",
            "cast100",
        ],
        check=True,
    )
    t = now().replace(microsecond=0)
    req = dict(
        name="cast100-" + secrets.token_hex(6),
        device=device,
        site=dc,
        rate=price,
        requested=t.isoformat(),
        stopAt=(t + timedelta(minutes=minutes)).isoformat(),
    )
    spec = dict(
        name=req["name"],
        image=IMAGE,
        disk=160,
        ports=["22/tcp"],
        cloud="SECURE",
        dataCenterIds=[dc],
        gpu=dict(id=gpu, count=1),
        stopAt=req["stopAt"],
        env=dict(PUBLIC_KEY=(d / "ssh.pub").read_text().strip()),
    )
    write(d / "requested.json", req)
    try:
        out = api("POST", "pods", spec)
    except RuntimeError as err:
        if (
            str(err).startswith("RunPod POST pods 400:")
            and "no longer any instances" in str(err)
            and not matching(req)
        ):
            write(d / "refused.json", dict(verified=now().isoformat(), reason="stock"))
        raise
    register(d, req, out["id"])


def matching(req):
    return [p for p in api("GET", "pods")["pods"] if p["name"] == req["name"]]


def register(d, req, ident):
    write(d / "pod.json", dict(req, id=ident))
    try:
        status(d)
    except Exception:
        terminate(d)
        raise


def status(d, quiet=False):
    rec = read(d / "pod.json")
    p = api("GET", "pods/" + rec["id"])
    gpu, dc, rate, m = DEVICES[rec["device"]]
    if (
        not p
        or p["name"] != rec["name"]
        or p["id"] != rec["id"]
        or p["dataCenterId"] != dc
        or p["cloud"] != "SECURE"
        or p["gpu"]["id"] != gpu
        or p["gpu"]["count"] != 1
        or not 0 < float(p["cost"]) <= rate + 0.03
        or not p.get("stopAt")
        or datetime.fromisoformat(p["stopAt"]) > datetime.fromisoformat(rec["stopAt"])
    ):
        raise ValueError("Check lease, price and provider timer")
    row = {k: p[k] for k in ("createdAt", "stopAt", "cost", "status", "dataCenterId")}
    row.update(at=now().isoformat(), device=rec["device"])
    write(d / "checks" / (str(time.time_ns()) + ".json"), row)
    ep = (p.get("ssh") or {}).get("direct")
    if not quiet:
        print(row, "ssh", bool(ep), flush=True)
    return ep if p["status"] == "RUNNING" else None


def connect(d, wait=0):
    deadline = time.monotonic() + wait
    while True:
        endpoint = status(d, quiet=True)
        if endpoint:
            conn = transport(endpoint, d)
            if not wait or sp.run(conn[0] + ["true"]).returncode == 0:
                return conn
        if time.monotonic() >= deadline:
            raise RuntimeError("Not ready")
        time.sleep(6)


def setup(d):
    ssh, scp, h = connect(d, 240)
    files = [HERE / "worker.py", write(d / "models.json", models())]
    sp.run(ssh + ["mkdir -p " + REMOTE], check=True)
    sp.run(scp + list(map(str, files)) + [h + ":" + REMOTE + "/"], check=True)
    sp.run(
        ssh
        + [
            "cd "
            + REMOTE
            + " && python -m venv --system-site-packages --without-pip env && (nohup env/bin/python -u worker.py setup > boot.log 2>&1 < /dev/null & )"
        ],
        check=True,
    )
    print("booting", flush=True)


def get(conn, d, k):
    ssh, scp, h = conn
    path = folder(k)
    if read(path / "sent.json")["lease"] != d.name:
        raise ValueError("Mismatched lease")
    stage = path / "partial"
    stage.mkdir(exist_ok=True)
    files = ["digest", "history.json", "image.png"]
    sp.run(
        scp
        + [h + ":" + REMOTE + "/" + k + "/" + n for n in files]
        + [str(stage) + "/"],
        check=True,
    )
    history = read(stage / "history.json")
    plan = read(path / "plan.json")
    if (
        digest(stage / "image.png") != (stage / "digest").read_text()
        or not history["status"]["completed"]
        or history["prompt"][2] != read(pin(k))
        or digest(pin(k)) != plan["sha"]
    ):
        raise ValueError("Unexpected history or checksum")
    with Image.open(stage / "image.png") as im:
        if im.format != "PNG" or list(im.size) != plan["size"]:
            raise ValueError("Wrong render")
        im.load()
    for f in files:
        dest = path / f
        if not dest.exists():
            (stage / f).rename(dest)
        elif digest(dest) != digest(stage / f):
            raise ValueError("No replacement")
    events = history["status"]["messages"]
    hits = [n for tag, row in events if tag == "execution_cached" for n in row["nodes"]]
    if "sampler" in hits or "decode" in hits:
        raise ValueError("Cached sample")
    seconds = (events[-1][1]["timestamp"] - events[0][1]["timestamp"]) * 0.001
    out = dict(
        sha=digest(photo(k)),
        graph=digest(pin(k)),
        history=digest(path / "history.json"),
        size=plan["size"],
        seconds=round(seconds, 3),
        job=history["prompt"][1],
        lease=d.name,
    )
    write(path / "receipt.json", out)
    verify(k)
    print(k, plan["size"], round(seconds, 2), out["sha"][:10], flush=True)


def run(conn, d, k):
    ssh, scp, h = conn
    path = folder(k)
    plan = read(path / "plan.json")
    remaining = (
        datetime.fromisoformat(read(d / "pod.json")["stopAt"]) - now()
    ).total_seconds()
    if remaining < (600 if plan["model"] == "h3" else 180):
        raise RuntimeError("Close lease")
    if read(d / "models.json") != models() or digest(pin(k)) != plan["sha"]:
        raise ValueError("Check model pins")
    if (path / "sent.json").exists() or photo(k).exists():
        raise FileExistsError(k)
    for name, value in plan["inputs"].items():
        if verify(name)["sha"] != value:
            raise ValueError(name)
        if read(folder(name) / "receipt.json").get("lease") != d.name:
            if read(folder(name) / "plan.json").get("model") not in (
                "guide",
                "krea",
                "h3",
            ):
                raise ValueError("Study sources only")
            sp.run(ssh + [f"cd {REMOTE} && mkdir -p {name}"], check=True)
            test = sp.run(ssh + [f"test -f {REMOTE}/{name}/image.png"])
            if test.returncode == 1:
                sp.run(
                    scp + [str(photo(name)), h + ":" + REMOTE + "/" + name + "/"],
                    check=True,
                )
            elif test.returncode:
                raise RuntimeError("Check source")
    sp.run(ssh + ["cd " + REMOTE + " && mkdir " + k], check=True)
    sp.run(
        scp + [str(pin(k)), str(path / "plan.json"), h + ":" + REMOTE + "/" + k + "/"],
        check=True,
    )
    write(path / "sent.json", dict(lease=d.name, at=now().isoformat(), sha=plan["sha"]))
    sp.run(ssh + [f"cd {REMOTE} && env/bin/python -u worker.py {k}"], check=True)
    get(conn, d, k)


def main(a):
    d = LEASE / valid(a.label)
    if a.action == "status":
        status(d)
    elif a.action == "close":
        if not read(d / "pod.json")["name"].startswith("cast100-"):
            raise ValueError("Check owner")
        terminate(d)
    elif a.action == "recover":
        req = read(d / "requested.json")
        [p] = matching(req)
        register(d, req, p["id"])
    elif a.action == "launch":
        create(d, a.device)
        setup(d)
    elif a.action == "setup":
        setup(d)
    elif a.action == "log":
        ssh, scp, h = connect(d)
        sp.run(
            ssh
            + [
                f"cd {REMOTE} && stat -c '%s %y %n' ComfyUI/models/*/*part 2>/dev/null; df -h /root; tail -8 boot.log; tail -9 warm.log 2>/dev/null; true && nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv"
            ],
            check=True,
        )
    elif a.action == "early":
        ssh, scp, h = connect(d)
        sp.run(scp + [str(HERE / "worker.py"), h + ":" + REMOTE + "/"], check=True)
        sp.run(
            ssh
            + [
                f"cd {REMOTE} && (nohup env/bin/python -u worker.py early > warm.log 2>&1 < /dev/null & )"
            ],
            check=True,
        )
    elif a.action == "resume":
        ssh, scp, h = connect(d)
        cmd = (
            f"cd {REMOTE} && python -m venv --system-site-packages --without-pip env && "
            "while pgrep -f '^python -u worker.py setup$' >/dev/null; do sleep 2; done && "
            "grep -q 'externally-managed-environment' boot.log && "
            "mv boot.log first.log && (nohup env/bin/python -u worker.py setup > boot.log 2>&1 < /dev/null & )"
        )
        sp.run(ssh + [cmd], check=True)
    elif a.action == "freeze":
        ssh, scp, h = connect(d)
        sp.run(scp + [h + ":" + REMOTE + "/versions.txt", str(d) + "/"], check=True)
    elif a.action in ("get", "render"):
        conn = connect(d)
        if a.action == "render":
            sp.run(
                conn[0]
                + [
                    "for i in {1..120}; do if curl -fsS -o /dev/null http://127.0.0.1:8188/system_stats 2>/dev/null; then exit 0; fi; sleep 3; done; exit 1"
                ],
                check=True,
            )
        for k in a.names:
            (run if a.action == "render" else get)(conn, d, valid(k))


if __name__ == "__main__":
    if os.environ.get("THRUM_OFFLINE") == "1":
        raise SystemExit("Offline. Invoke replay instead.")
    cli = argparse.ArgumentParser()
    cli.add_argument("label")
    cli.add_argument(
        "action",
        choices=(
            "launch",
            "status",
            "close",
            "recover",
            "setup",
            "log",
            "freeze",
            "resume",
            "early",
            "render",
            "get",
        ),
    )
    cli.add_argument("names", nargs="*")
    cli.add_argument("--device", choices=DEVICES, default="a40")
    main(cli.parse_args())
