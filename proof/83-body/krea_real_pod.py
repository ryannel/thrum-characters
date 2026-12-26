"""Private vanilla Turbo and H3 trials in one time-limited Canadian GPU block."""

from datetime import datetime
import os
from pathlib import Path
import re
import subprocess as sp
import sys
import time
from zipfile import ZipFile, ZipInfo

from PIL import Image
import h3_session as session
from krea_fit import ROOT as FIT, HERE, account as previous
from krea_spend import BUDGET, DISK, ledger
from krea_tint import read, digest, exact, encode
import krea_pod as pod

ROOT = FIT.parent / "quality"
LEASE = ROOT / "lease"
INPUT = ROOT / "inputs"
CAP = 136
MAX = 115
RATE = 0.59
BF = "krea2_turbo_bf16.safetensors"
SEAL = {
    "krea.json": "8f0712504c40e49f02bc4e893ad59286b262ffe4191cdaf875b191cf542980d3",
    "krea-fit.json": "5e32553f9b18598c2a998501794c4d35e58ca5235dac626884846e53bf12cc06",
    "h3-models.json": "4a407dfa15648b379c9d8f89e852dc31d2c50fc5739028c3ddf78283c3dfdf3d",
    "h3-turn-models.json": "9bfc2d9e66a23e07bd9c2deb46f6299d682fe25103e2368d1098a219d8b654a7",
    "krea_worker.py": "a3aa6818004739e4433f7296fbcab94a12ec5810ba17698d03f992dae9c679e3",
}


def models():
    for name, sha in SEAL.items():
        if digest(HERE / name) != sha:
            raise ValueError("Check original " + name)
    stock = read(HERE / "krea.json")
    keys = (
        "diffusion_models/krea2_turbo_fp8_scaled.safetensors",
        "text_encoders/qwen3vl_4b_bf16.safetensors",
        "vae/wan_2.1_vae.safetensors",
        "vae/qwen_image_vae.safetensors",
        "loras/depth-control-lora.safetensors",
        "custom_nodes/depth/nodes.py",
        "custom_nodes/depth/__init__.py",
    )
    pins = {k: stock[k] for k in keys}
    pins["diffusion_models/" + BF] = [
        stock[keys[0]][0].replace(Path(keys[0]).name, BF),
        "78bbf8f4165eda19cea3cb06c78089221932a39e2eed8af9da741f942c47ffb3",
    ]
    h3 = read(HERE / "h3-models.json")
    for key, spec in h3["files"].items():
        pins[key] = [
            f"https://huggingface.co/{h3['repo']}/resolve/{h3['revision']}/{key}",
            spec["sha256"],
        ]
    ext = read(HERE / "h3-turn-models.json")["sampler"]
    for key, sha in ext["files"].items():
        pins["custom_nodes/h3_realism/" + key] = [
            f"https://raw.githubusercontent.com/{ext['repo']}/{ext['revision']}/{key}",
            sha,
        ]
    return pins


def account(closed=False):
    old = previous(closed=True)["estimatedUSD"]
    if old != read(HERE / "krea-fit.json")["totals"]["estimatedUSD"]:
        raise ValueError("Check prior charges")
    if (LEASE / "pod.json").exists():
        data = ledger(ROOT, require_closed=closed)
        (row,) = data["leases"]
        if row["started"] < read(HERE / "krea-fit.json")["worker"]["through"]:
            raise ValueError("Check dates")
        used = data["estimatedUSD"]
        ceiling = data["throughCurrentStopsUSD"]
    elif closed or (LEASE / "requested.json").exists():
        raise ValueError("Check placement")
    else:
        used = 0.0
        ceiling = (RATE + DISK) * MAX / 60
    if old + ceiling > BUDGET - 0.30:
        raise ValueError("Check cost")
    return dict(
        estimatedUSD=round(old + used, 5),
        throughStopUSD=round(old + ceiling, 5),
        budgetUSD=BUDGET,
    )


def configure():
    session.ROOT = LEASE
    session.MAX_MINUTES = MAX
    session.GPU, session.DC, session.LIMIT = "NVIDIA A40", "CA-MTL-1", RATE
    pod.HOME = ROOT
    pod.LEASE = LEASE
    pod.CAMERA = True


def fetched(name):
    return all(
        (ROOT / (name + "." + ext)).is_file() for ext in ("png", "sha", "history")
    )


def audit(name):
    plan = read(ROOT / (name + ".plan"))
    g = read(ROOT / (name + ".json"))
    h = read(ROOT / (name + ".history"))
    image = ROOT / (name + ".png")
    events = h["status"]["messages"]
    hits = [n for k, v in events if k == "execution_cached" for n in v["nodes"]]
    if (
        digest(image) != image.with_suffix(".sha").read_text()
        or digest(image.with_suffix(".json")) != plan["graph"]
        or image.with_suffix(".sent").read_text() != plan["graph"]
        or h["prompt"][2] != g
        or not h["status"]["completed"]
        or "sampler" in hits
        or "decode" in hits
        or any(digest(INPUT / k) != v for k, v in plan["inputs"].items())
    ):
        raise ValueError("Check sample " + name)
    with Image.open(image) as im:
        im.load()
        if im.format != "PNG" or list(im.size) != plan["size"]:
            raise ValueError("Wrong size " + name + " " + str(im.size))
    return dict(
        **plan,
        request=h["prompt"][1],
        photo=digest(image),
        history=digest(image.with_suffix(".history")),
        seconds=round(
            (events[-1][1]["timestamp"] - events[0][1]["timestamp"]) / 1000, 3
        ),
        cached=hits,
        samplerCached=False,
    )


def backup(name):
    row = audit(name)
    dest = ROOT / "backups"
    dest.mkdir(exist_ok=True)
    file = dest / (name + ".zip")
    paths = {
        name + "." + ext: ROOT / (name + "." + ext)
        for ext in ("json", "png", "history", "sha", "sent", "plan", "txt")
    }
    paths.update({"inputs/" + n: INPUT / n for n in row["inputs"]})
    if not file.exists():
        with ZipFile(file, "x") as z:
            for n, path in paths.items():
                z.writestr(ZipInfo(n), path.read_bytes())
    with ZipFile(file) as z:
        if set(paths) != set(z.namelist()) or any(
            z.read(n) != p.read_bytes() for n, p in paths.items()
        ):
            raise ValueError("Check second copy " + name)
    exact(ROOT / (name + ".receipt"), encode(dict(**row, archive=digest(file))), True)
    print("Verified", name, row["size"], row["seconds"], flush=True)


def check_return():
    names = {f.stem for f in ROOT.glob("*.sent")}
    if not names or len(names) > CAP:
        raise ValueError("Check order count")
    ids = set()
    for n in sorted(names):
        p = ROOT / (n + ".receipt")
        d = read(p)
        if (
            d["photo"] != digest(ROOT / (n + ".png"))
            or d["archive"] != digest(ROOT / "backups" / (n + ".zip"))
            or d["request"] in ids
        ):
            raise ValueError("Check backup " + n)
        ids.add(d["request"])
    print(len(names), "separate samples and backups verified", flush=True)


def setup():
    cfg = LEASE / "krea.json"
    exact(cfg, encode(models()), True)
    endpoint = session.verify(active=True)
    for _ in range(30):
        if endpoint:
            break
        time.sleep(8)
        endpoint = session.verify(active=True)
    ssh, scp, host = session.transport(endpoint, LEASE)
    sp.run(scp + [HERE / "krea_worker.py", cfg, host + ":./"], check=True)
    sp.run(
        ssh + ["python -m venv --system-site-packages --without-pip env"], check=True
    )
    sp.run(
        ssh
        + ["nohup env/bin/python -u krea_worker.py setup >setup.log 2>&1 </dev/null &"],
        check=True,
    )


def fetch(names, wait=True):
    for name in names:
        if not (ROOT / (name + ".sent")).is_file():
            raise ValueError("Unsubmitted job")
        if not fetched(name):
            pod.main("fetch", name)
        backup(name)


def collect(tag):
    from krea_real import plan

    rows = plan(tag, write=False)
    names = list(rows)
    if not names or len(names) > 20:
        raise ValueError("Check batch")
    pod.check_batch(ROOT, names, CAP)
    if (LEASE / "krea.json").read_bytes() != encode(models()):
        raise ValueError("Check models")
    inputs = {k for r in rows.values() for k in r["inputs"]}
    endpoint = session.verify(active=True)
    ssh, scp, host = session.transport(endpoint, LEASE)
    bill = read(LEASE / "billing.json")
    remaining = (datetime.fromisoformat(bill["stopAt"]) - session.now()).total_seconds()
    if remaining < sum(r["reserve"] for r in rows.values()) + 130:
        raise ValueError("Review time left before submitting")
    sp.run(
        ssh
        + [
            "for i in $(seq 1 36); do if curl -fs http://127.0.0.1:8188/system_stats >/dev/null; then exit 0; fi; sleep 4; done; tail -c 720 setup.log|strings; exit 1"
        ],
        check=True,
    )
    if inputs:
        sp.run(
            scp + [INPUT / n for n in sorted(inputs)] + [host + ":ComfyUI/input/"],
            check=True,
        )
    sp.run(scp + [ROOT / (n + ".json") for n in names] + [host + ":./"], check=True)
    for n in names:
        with (ROOT / (n + ".sent")).open("x") as sent:
            sent.write(rows[n]["graph"])
    sp.run(
        ssh
        + [
            "nohup env/bin/python -u krea_worker.py "
            + " ".join(names)
            + " >"
            + names[0]
            + ".run 2>&1 </dev/null &"
        ],
        check=True,
    )
    print("Submitted", names, flush=True)
    fetch(names)


def main(action, *names):
    if any(not re.fullmatch("[a-z][a-z0-9_]{0,34}", n) for n in names):
        raise ValueError("Check names")
    if action in ("budget", "closed", "verify"):
        if action == "verify":
            check_return()
        print(account(closed=action == "closed"))
        return
    if os.getenv("THRUM_OFFLINE") == "1":
        raise RuntimeError("Offline")
    configure()
    if (LEASE / "deleted.json").exists():
        raise ValueError("Closed")
    if action == "recover":
        return session.recover()
    if action == "terminate":
        check_return()
        session.terminate(LEASE)
        print(account(closed=True))
        return
    if action == "quote":
        print(account())
        return session.quote()
    if action == "create":
        from krea_real import plan

        if names or (LEASE / "requested.json").exists():
            raise ValueError("One request only")
        models()
        print(account(), flush=True)
        plan("portrait", write=False)
        session.create(max_rate=RATE)
        return setup()
    if action == "status":
        session.verify()
        return print(account())
    if action == "setup":
        return setup()
    if action == "nodes":
        ssh = session.transport(session.verify(), LEASE)[0]
        sp.run(
            ssh
            + [
                "grep -E 'res_2s|er_sde|res_multistep|bong_tangent' ComfyUI/comfy/samplers.py | cut -c1-245; grep -E '^def sample_(res_2s|er_sde|res_multistep)' ComfyUI/comfy/k_diffusion/sampling.py | cut -c1-125; tail -c 544 setup.log|strings; find ComfyUI/models -name '*.part' -printf '%f %s bytes\\n'"
            ],
            check=True,
        )
        return
    if action == "log":
        ssh = session.transport(session.verify(), LEASE)[0]
        sp.run(
            ssh
            + [
                "tail -c 880 setup.log | strings; find ComfyUI/models -name '*.part' -printf '%f %s bytes\\n'; for f in $(ls -t *.run 2>/dev/null | head -2); do tail -c 275 $f | strings; done; df -h .|tail -1"
            ],
            check=True,
        )
        return print(account())
    if action == "collect" and len(names) == 1:
        print(account(), flush=True)
        return collect(names[0])
    if action == "fetch":
        return fetch(names)
    raise ValueError(action)


if __name__ == "__main__":
    main(*sys.argv[1:])
