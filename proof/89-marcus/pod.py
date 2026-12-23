"""An explicitly requested MARCUS rental. No network activity on import or replay."""

import os, sys, json, subprocess as sp, time, secrets, signal, shutil, re
from pathlib import Path
from datetime import datetime, timezone, timedelta
from deps import CACHE, ROOT, CODE, sha

sys.path.insert(0, str(ROOT / "proof/83-body"))
from h3_pod import api, transport, terminate, IMAGE

HERE = Path(__file__).resolve().parent
PEOPLE = "mara ivar orla arun ren sanaa lev".split()
GPUS = {
    "h100": ("NVIDIA H100 PCIe", 2.89),
    "nvl": ("NVIDIA H100 NVL", 3.19),
    "a100": ("NVIDIA A100-SXM4-80GB", 2.19),
    "h200": ("NVIDIA H200 NVL", 3.79),
}
REQUIRED = ["filled.png", "albedo.png", "normal.png", "rsd.png"]
MINUTES = 44
WORK = "/root/material"


def utc():
    return datetime.now(timezone.utc)


def write(p, obj):
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    tmp.replace(p)


def read(p):
    return json.loads(p.read_bytes())


def check(n):
    folder = CACHE / n
    data = read(folder / "metrics.json")
    if sha(folder / "masked.png") != data["masked"]:
        raise ValueError(n + " input")
    receipt = folder / "ready.json"
    if not receipt.exists():
        return False
    saved = read(receipt)
    if saved["source"] != data["masked"] or saved["worker"] != sha(HERE / "worker.py"):
        raise ValueError(n + " mismatch")
    for key in REQUIRED:
        if sha(folder / key) != saved["hashes"][key]:
            raise ValueError(n + " " + key)
    return True


def close(folder):
    req = read(folder / "requested.json")
    if not re.fullmatch("thrum-uv-[a-f0-9]{12}", req["name"]):
        raise ValueError("Unrecognized rental")
    if not (folder / "pod.json").exists():
        # A timed-out POST could have succeeded. Find only that unique name.
        pods = api("GET", "pods")["pods"]
        matches = [p for p in pods if p["name"] == req["name"]]
        if not matches:
            print("No pod matched request", flush=True)
            return
        if len(matches) != 1:
            raise RuntimeError("Unexpected duplicate pod name")
        write(folder / "pod.json", dict(req, id=matches[0]["id"]))
    if read(folder / "pod.json")["name"] != req["name"]:
        raise ValueError("Mismatched rental")
    for retry in range(3):
        try:
            terminate(folder)
            break
        except Exception:
            if retry == 2:
                raise
            time.sleep(3)
    if (folder / "billing.json").exists():
        bill = read(folder / "billing.json")
        seconds = (utc() - datetime.fromisoformat(bill["createdAt"])).total_seconds()
        report = {
            "elapsed": round(seconds, 2),
            "estimatedUSD": round(float(bill["cost"]) * seconds / 3600, 4),
        }
        write(folder / "estimate.json", report)
        print(report, flush=True)


def rent(tier, pending):
    gpu, limit = GPUS[tier]
    price = next(
        g["price"]["secure"]
        for g in api("GET", "catalog/gpus")["gpus"]
        if g["id"] == gpu
    )
    if not 0 < price <= limit:
        raise ValueError("Requote " + str(price))
    name = "thrum-uv-" + secrets.token_hex(6)
    folder = CACHE / "leases" / name
    folder.mkdir(mode=0o700, parents=True)
    key = folder / "ssh"
    sp.run(
        ["ssh-keygen", "-q", "-t", "ed25519", "-f", key, "-N", "", "-C", "thrum-uv"],
        check=True,
    )
    # Package only the approved upstream Python modules, directly from the pinned commit.
    sp.run(
        [
            "git",
            "-C",
            str(CACHE / "upstream"),
            "archive",
            "--format=tar.gz",
            "--output=" + str(folder / "code.tgz"),
            CODE,
            "longcat_image/__init__.py",
            "longcat_image/models",
        ],
        check=True,
    )
    shutil.copyfile(HERE / "worker.py", folder / "worker.py")
    expiry = utc() + timedelta(minutes=MINUTES)
    req = dict(
        name=name,
        gpu=gpu,
        price=price,
        stopAt=expiry.isoformat(timespec="seconds"),
        start=utc().isoformat(),
    )
    spec = dict(
        name=name,
        image=IMAGE,
        disk=90,
        ports=["22/tcp"],
        cloud="SECURE",
        gpu=dict(id=gpu, count=1),
        stopAt=req["stopAt"],
        env={"PUBLIC_KEY": key.with_suffix(".pub").read_text().strip()},
    )
    write(folder / "requested.json", req)
    print("Requesting", name, gpu, price, req["stopAt"], flush=True)
    try:
        p = api("POST", "pods", spec)
        write(folder / "pod.json", dict(req, id=p["id"]))
        status = None
        for attempt in range(74):
            p = api("GET", "pods/" + p["id"])
            if not p or p["name"] != name:
                raise RuntimeError("Rental unavailable")
            bill = {
                k: p.get(k)
                for k in (
                    "name",
                    "status",
                    "createdAt",
                    "stopAt",
                    "cost",
                    "dataCenterId",
                )
            }
            write(folder / "billing.json", bill)
            if (
                p["cloud"] != "SECURE"
                or p["gpu"]["count"] != 1
                or p["gpu"]["id"] != gpu
                or not p.get("stopAt")
                or datetime.fromisoformat(p["stopAt"]) > expiry
                or not 0 < float(p["cost"]) <= limit + 0.03
            ):
                raise ValueError("Unexpected rental")
            if bill["status"] != status:
                status = bill["status"]
                print("Rental", status, bill["dataCenterId"], flush=True)
            endpoint = (p.get("ssh") or {}).get("direct")
            if endpoint:
                ssh, scp, host = transport(endpoint, folder)
                if (
                    sp.run(
                        ssh + ["mkdir -p " + WORK],
                        stdout=sp.DEVNULL,
                        stderr=sp.DEVNULL,
                        timeout=22,
                    ).returncode
                    == 0
                ):
                    break
            time.sleep(5)
        else:
            raise TimeoutError("No SSH in startup window")
        remote(folder, pending, ssh, scp, host, expiry)
    finally:
        close(folder)


def remote(folder, pending, ssh, scp, host, expiry):
    def execute(command):
        return sp.check_output(
            ssh + ["cd " + WORK + " && " + command],
            timeout=55,
            stderr=sp.DEVNULL,
            text=True,
        ).strip()

    def send(source, dest):
        sp.run(
            scp + [str(source), host + ":" + WORK + "/" + dest], timeout=75, check=True
        )

    def get(paths, dest):
        sp.run(
            scp + [host + ":" + WORK + "/" + s for s in paths] + [str(dest)],
            timeout=120,
            check=True,
        )

    for k in ("worker.py", "code.tgz"):
        send(folder / k, k)
    ids = [str(i) for i in pending]
    print(
        "SSH ready",
        execute("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader"),
        flush=True,
    )
    execute("tar xzf code.tgz && mkdir -p " + " ".join(ids))
    for i in pending:
        src = CACHE / PEOPLE[i]
        send(src / "masked.png", str(i) + "/masked.png")
        if (src / "fill-receipt.json").exists():
            rec = read(src / "fill-receipt.json")
            if (
                rec["source"] != sha(src / "masked.png")
                or rec["worker"] != sha(folder / "worker.py")
                or rec["filled"] != sha(src / "filled.png")
            ):
                raise ValueError("Stale partial")
            send(src / "filled.png", str(i) + "/filled.png")
    script = (
        """set -euo pipefail
trap 'echo finished > exit' EXIT
python -u worker.py provision > fetch.log 2>&1 &
weights=$!
python -m pip install -q --no-cache-dir diffusers==0.35.2 transformers==4.57.1 accelerate==1.11.0 peft==0.18.0 huggingface_hub==0.36.0 safetensors einops sentencepiece pillow
python -m pip freeze > versions.txt
wait "$weights"
echo Running
python -u worker.py run """
        + " ".join(ids)
        + "\n"
    )
    (folder / "batch.sh").write_text(script)
    send(folder / "batch.sh", "batch.sh")
    execute("(nohup bash batch.sh >progress.log 2>&1 </dev/null &)")
    seen = ""
    collected = set()
    while utc() < expiry - timedelta(seconds=60):
        try:
            summary = execute(
                "ls -1 */ready.json */filled.png exit 2>/dev/null || true"
            )
            log = execute(
                'tail -n 1 fetch.log 2>/dev/null; tail -c 460 progress.log | tr "\\r" "\\n" | tail -4'
            )
        except (sp.CalledProcessError, sp.TimeoutExpired):
            time.sleep(4)
            continue
        if log != seen:
            seen = log
            print(re.sub(r"https?://\S+", "[download]", log), flush=True)
        for i in pending:
            n = PEOPLE[i]
            target = CACHE / n
            if i in collected:
                continue
            if (
                f"{i}/filled.png" in summary
                and not (target / "fill-receipt.json").exists()
            ):
                get([f"{i}/filled.png"], target)
                write(
                    target / "fill-receipt.json",
                    dict(
                        source=sha(target / "masked.png"),
                        worker=sha(folder / "worker.py"),
                        filled=sha(target / "filled.png"),
                    ),
                )
            if f"{i}/ready.json" in summary:
                tmp = folder / str(i)
                tmp.mkdir(exist_ok=True)
                get([f"{i}/" + k for k in REQUIRED[1:] + ["ready.json"]], tmp)
                receipt = read(tmp / "ready.json")
                for k in REQUIRED[1:]:
                    if sha(tmp / k) != receipt["hashes"][k]:
                        raise ValueError("Damaged " + k)
                    (tmp / k).replace(target / k)
                (tmp / "ready.json").replace(target / "ready.json")
                if not check(n):
                    raise RuntimeError("Cache " + n)
                collected.add(i)
                print("Cached", n, receipt["seconds"], flush=True)
        if "exit" in summary.splitlines() or len(collected) == len(pending):
            for file in ("progress.log", "fetch.log", "versions.txt", "hashes.json"):
                if execute("test -f " + file + " && echo yes || true"):
                    get([file], folder)
            if len(collected) != len(pending):
                raise RuntimeError("Worker stopped before completing the batch")
            return
        time.sleep(6)
    raise TimeoutError("Reached shutdown reserve")


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] == "verify":
        for name in PEOPLE:
            print(name, check(name))
    elif os.getenv("THRUM_OFFLINE") == "1":
        raise RuntimeError("Offline")
    elif len(sys.argv) == 3 and sys.argv[1] == "close":
        if not re.fullmatch("thrum-uv-[a-f0-9]{12}", sys.argv[2]):
            raise ValueError("Lease")
        close(CACHE / "leases" / sys.argv[2])
    elif len(sys.argv) == 3 and sys.argv[1] == "rent":

        def shutdown(*_):
            raise KeyboardInterrupt

        signal.signal(signal.SIGTERM, shutdown)
        pending = [i for i, n in enumerate(PEOPLE) if not check(n)]
        if pending:
            rent(sys.argv[2], pending)
    else:
        raise ValueError("Use verify, close NAME or rent TIER")
