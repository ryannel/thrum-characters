"""One private H3 study on one Canadian pod. No credentials in the worker.
A server-side lease survives a controller failure. Polling cannot extend it.
"""
import argparse
from datetime import datetime, timezone, timedelta
import fcntl
import json
from pathlib import Path
import re
import secrets
import shlex
import subprocess as sp
import tempfile
import time

from h3 import digest, HERE, PORTRAIT, write
from h3_pod import api, CACHE, IMAGE, transport, terminate
from pod_spend import estimate, display

ROOT = CACHE.parent / "turn"
GPU, DC = "NVIDIA A40", "CA-MTL-1"
DISK, LIMIT, HOURS = 180, .59, 2
MAX_MINUTES = 225   # $2.31 at $0.615/h, leaving room for stop lag and the original $0.44 job
REMOTE = "/root/orla"
BODY = "59e8b457526833eeddd3e45c1ac42b4336f6a8a01542d41b8d2f33e926a2c293"
CODE = ["h3.py", "h3_setup.py", "h3-models.json", "h3-turn-models.json", "h3-photo.txt",
        "h3_turn.py", "h3_block.py", "h3_fields.py", "h3_panels.py", "h3_colour.py"]
FORM_INPUTS={"cast16":"form","blank16":"blank","pale16":"pale"}


def uses_form(name):
    return name in FORM_INPUTS or name.startswith(("guided_", "crop_", "compact_"))


def now():
    return datetime.now(timezone.utc).replace(microsecond=0)


def read(path):
    return json.loads(path.read_bytes())


def lease(start, current):
    return min(current + timedelta(hours=HOURS), start + timedelta(minutes=MAX_MINUTES))


def quote():
    gpu = next(g for g in api("GET", "catalog/gpus")["gpus"] if g["id"] == GPU)
    dc = next(c for c in api("GET", "catalog/datacenters?include=GPU_AVAILABILITY")["dataCenters"]
              if c["id"] == DC)
    rate = float(gpu["price"]["secure"])
    disk = float(dc["podDiskPrice"]["containerDiskPerGbMonth"])
    stock = [g["availability"] for g in dc.get("gpuAvailability", []) if g["id"] == GPU]
    print(GPU, DC, stock, "USD/h", round(rate + disk * DISK / 720, 4), flush=True)
    if not gpu["secure"] or not 0 < rate <= LIMIT or not 0 <= disk <= .1 or stock not in (
            ["LOW"], ["MEDIUM"], ["HIGH"]):
        raise RuntimeError("Requote or check regional availability before creating")
    return rate


def create():
    ROOT.mkdir(mode=0o700, parents=True, exist_ok=True)
    if (ROOT / "requested.json").exists():
        raise FileExistsError("One request only. Use recover for a lost response.")
    price = quote()
    key = ROOT / "ssh"
    if not key.exists():
        sp.run(["ssh-keygen", "-q", "-t", "ed25519", "-f", key, "-N", "", "-C", "orla-turn"], check=True)
    start = now()
    req = dict(name="orla-turn-" + secrets.token_hex(6), requested=start.isoformat(),
               rate=price, stopAt=lease(start, start).isoformat())
    spec = dict(name=req["name"], image=IMAGE, disk=DISK, ports=["22/tcp"], cloud="SECURE",
                dataCenterIds=[DC], gpu=dict(id=GPU, count=1), stopAt=req["stopAt"],
                env={"PUBLIC_KEY": key.with_suffix(".pub").read_text().strip()})
    with (ROOT / "requested.json").open("x") as f:
        json.dump(req, f)
    print(req, flush=True)
    response = api("POST", "pods", spec)
    register(req, response["id"])


def register(req, ident):
    with (ROOT / "pod.json").open("x") as f:
        json.dump(dict(req, id=ident), f)
    try:
        verify()
    except Exception:
        terminate(ROOT)
        raise


def recover():
    req = read(ROOT / "requested.json")
    matches = [p for p in api("GET", "pods")["pods"] if p["name"] == req["name"]]
    if len(matches) != 1:
        raise RuntimeError(f"Found {len(matches)} matches for {req['name']}. No new request.")
    register(req, matches[0]["id"])


def verify(active=False, renew=False):
    # Concurrent transfers and jobs can observe opposite sides of a renewal.
    # Serialise the GET/PATCH/readback so a late GET cannot shorten the ledger.
    with (ROOT / "billing.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _verify(active,renew)


def _verify(active=False, renew=False):
    p = read(ROOT / "pod.json")
    path = "pods/" + p["id"]
    data = api("GET", path)
    start = datetime.fromisoformat(p["requested"])
    if not data or data.get("id") != p["id"] or data["name"] != p["name"]:
        raise RuntimeError("Pod missing or changed")
    if (data["dataCenterId"] != DC or data["gpu"]["id"] != GPU or data["gpu"]["count"] != 1
            or data["cloud"] != "SECURE" or not 0 < float(data["cost"]) <= LIMIT + .03
            or data.get("locked") or not data.get("stopAt")):
        raise ValueError("Invalid placement, price, lock or missing shutdown")
    stop = datetime.fromisoformat(data["stopAt"])
    target = lease(start, now())
    if stop > target:
        raise ValueError("Provider timer exceeds the session ceiling")
    if active and (renew or target - stop >= timedelta(minutes=10)) and target > stop:
        if data.get("status") != "RUNNING":
            raise RuntimeError("Cannot renew an inactive pod")
        api("PATCH", path, {"stopAt": target.isoformat()})
        verified = _verify()
        if datetime.fromisoformat(read(ROOT / "billing.json")["stopAt"]) != target:
            raise RuntimeError("Server did not confirm the requested expiry")
        return verified
    if active and stop - now() < timedelta(minutes=8):
        raise RuntimeError("Session exhausted. Retrieve results and terminate.")
    summary = {k: data.get(k) for k in ("name", "status", "dataCenterId", "cost", "createdAt", "stopAt")}
    direct = (data.get("ssh") or {}).get("direct")
    summary.update(checked=now().isoformat(), direct=bool(direct))
    if not (ROOT / "billing.json").exists() or read(ROOT / "billing.json")["stopAt"] != data["stopAt"]:
        with (ROOT / "leases.jsonl").open("a") as out:
            out.write(json.dumps(summary) + "\n")
    tmp = ROOT / "billing.tmp"
    write(tmp, summary)
    tmp.replace(ROOT / "billing.json")
    print(summary, flush=True)
    return direct


def validate(name):
    if not re.fullmatch(r"[a-z][a-z0-9_]{0,40}", name):
        raise ValueError(name)
    return name


def connect(action, items, after=None):
    for name in items:
        validate(name)
    endpoint = verify(active=action in {"setup", "submit", "geometry", "weights", "renew","form"},
                      renew=action == "renew")
    if action == "renew":
        return
    if action == "setup":
        # A fresh RUNNING pod can still be unpacking its image without an SSH mapping.
        for _ in range(24):
            if endpoint:
                break
            time.sleep(10)
            endpoint = verify()
    ssh, scp, host = transport(endpoint, ROOT)

    def call(command):
        sp.run(ssh + ["cd " + REMOTE + " && " + command], check=True)

    def send(src, dest=""):
        sp.run(scp + list(src) + [host + ":" + REMOTE + "/" + dest], check=True)

    def launch(command, log):
        call("(nohup env/bin/python -u " + command + " >" + log + ".log 2>&1 </dev/null &)")

    if action == "setup":
        sp.run(ssh + ["mkdir -p " + REMOTE + " && nvidia-smi --query-gpu=name,memory.total --format=csv"], check=True)
        send([HERE / name for name in CODE])
        call("python -m venv --system-site-packages --without-pip env")
        launch("h3_setup.py turn", "setup")
    elif action == "progress":
        call("df -h .; du -h weights/*/* ComfyUI/models/{text_encoders,diffusion_models}/*; "
             "ps -eo etime,pcpu,pmem,state,comm | grep -E 'python|curl' | tail -15")
    elif action == "logs":
        call("nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv; df -h . | tail -1; "
             "for f in " + (" ".join(f"{n}.log" for n in items) or "*.log") +
             "; do test -f $f || continue; echo ==== $f; tail -c 1500 $f | tr '\\r' '\\n' | tail -10; done")
    elif action == "upload":
        call("grep -qx READY setup.log && curl -fsS http://127.0.0.1:8188/system_stats >/dev/null")
        if digest(CACHE / "portrait.png") != PORTRAIT or digest(CACHE / "body.png") != BODY:
            raise ValueError("Changed original guides")
        send([CACHE / "portrait.png", CACHE / "body.png"], "ComfyUI/input/")
    elif action == "weights":
        launch("h3_setup.py fields", action)
    elif action == "form":
        from form_source import ROOT as form
        source = form / "source.npz"
        if digest(source) != "d9edbf48fd003d902db2244a320b7dfb0542121cb23dc79f877f2d3561fcc9b9":
            raise ValueError("Check signed front and profile and public HM08 input")
        if items == ["prepare"]:
            send([source])
        elif items:
            raise ValueError("Use form prepare once, then form")
        send([HERE/"form_fit.py"])
        call("env/bin/python form_fit.py")
        sp.run(scp + [host + ":" + REMOTE + "/" + f for f in ("cage.json", "cage.npz")] + [form], check=True)
        out = read(form / "cage.json")
        if (digest(form/"cage.npz") != out["cage"] or out["source"] != digest(source)
                or out["script"] != digest(HERE / "form_fit.py")):
            raise ValueError("Check geometry receipt")
    elif action=="panels":
        if not items:
            raise ValueError("Name each captured sheet")
        send([HERE/"h3_panels.py"])
        call("env/bin/python h3_panels.py "+shlex.join(items))
        children=[job+"_"+k for job in items for k in read(ROOT/job/"receipt.json")["study"]["layout"]]
        for job in children:
            validate(job)
            dest=ROOT/job
            dest.mkdir(exist_ok=True)
            files=["image.png","receipt.json","graph.json"]
            sp.run(scp+[host+":"+REMOTE+"/"+job+"/"+f for f in files]+[dest],check=True)
            manifest=read(dest/"receipt.json")
            if digest(dest/"image.png")!=manifest["sha256"] or digest(dest/"graph.json")!=manifest["graph"]:
                raise ValueError("Check panel")
            print("Panel",job,flush=True)
    elif action in {"submit", "geometry"}:
        if not items:
            raise ValueError("Explicit variant list required")
        # Snapshot dependencies before waiting. A controller edit while queued
        # must not leave the remote worker with a partial revision.
        modules={name:(HERE/name).read_bytes() for name in CODE if name.endswith(".py")}
        if after:
            validate(after)
            # Only a successfully finished job can release this explicit dependency.
            call("timeout 720 sh -c 'until grep -qsx FINISHED " + after +
                 ".log; do grep -qs Traceback " + after + ".log && exit 1; sleep 4; done; sleep 1'")
            if verify(active=True) != endpoint:
                raise RuntimeError("Endpoint changed during wait")
        guides = [name for name in items if uses_form(name)]
        if action=="submit" and "direct4" in items:
            import sys
            from h3 import DESIGN
            sys.path.insert(0,str(HERE.parent/"82-references"))
            import designs
            asset,raw=designs.approved("orla")
            if asset["sha256"]!=DESIGN:
                raise ValueError("Check signed original")
            target=ROOT/"inputs"/"signed.png"
            target.parent.mkdir(exist_ok=True)
            target.write_bytes(raw)
            send([target],"ComfyUI/input/")
        if action == "submit" and guides:
            form = ROOT / "form"
            proof = read(form/"summary.json")
            if digest(form/"cage.npz") != proof["inputs"]["cage"]:
                raise ValueError("Restore the fitted dummy")
            paths=[]
            for name in guides:
                camera="front" if name in FORM_INPUTS else name.split("_")[-1]
                variant=FORM_INPUTS.get(name if name in FORM_INPUTS else name.split("_")[1],"form")
                path=form/f"{camera}_{variant}.png"
                if variant!="form":
                    from form_guides import compose, Image, np
                    if not np.array_equal(compose(camera,variant),np.asarray(Image.open(path))):
                        raise ValueError("Unexpected dummy material")
                elif digest(path) != proof["form"]["views"][camera]["guide"]:
                    raise ValueError("Wrong pose guide")
                paths.append(path)
            send(paths, "ComfyUI/input/")
        with tempfile.TemporaryDirectory() as tmp:
            for name,data in modules.items():
                (Path(tmp)/name).write_bytes(data)
            send([Path(tmp)/name for name in modules])
        worker = "h3_turn.py" if action == "submit" else "h3_fields.py"
        launch(shlex.join([worker, *items]), action + "_" + items[0])
    elif action=="inputs":
        # Retrieve only derived guide files explicitly named by pinned graphs.
        allowed={"shoulders_down.png","face_crop.png","cast16_guide.png","cast16_face.png","cast16_small.png","direct4_small.png"}
        pins=read(HERE/"h3-turns.json")["files"]
        refs={}
        for job in pins:
            path=ROOT/job/"receipt.json"
            if digest(path)!=pins[job]["receipt.json"]:
                raise ValueError("Check pinned receipt")
            for f,sha in read(path)["inputs"].items():
                if f in allowed and refs.setdefault(f,sha)!=sha:
                    raise ValueError("Conflicting input hashes")
        for job in items:
            path=ROOT/job/"receipt.json"
            if digest(ROOT/job/"image.png")!=read(path)["sha256"]:
                raise ValueError("Retrieve the original before its guides")
            for f,sha in read(path)["inputs"].items():
                if f in allowed and refs.setdefault(f,sha)!=sha:
                    raise ValueError("Conflicting input hashes")
        dest=ROOT/"inputs"
        dest.mkdir(exist_ok=True)
        need=[]
        for f,sha in refs.items():
            path=dest/f
            if not path.exists():
                need.append(host+":"+REMOTE+"/ComfyUI/input/"+f)
            elif digest(path)!=sha:
                raise ValueError("Restore the private guide")
        if need:
            sp.run(scp+need+[dest],check=True)
        if any(digest(dest/f)!=sha for f,sha in refs.items()):
            raise ValueError("Incorrect derived guide")
        print("Verified",sorted(refs))
    elif action in {"fetch", "maps", "preview", "inspect", "collect"}:
        for name in items:
            dest = ROOT / name
            dest.mkdir(exist_ok=True)
            take = {"preview": ["preview.png", "face.png"], "fetch": ["receipt.json", "graph.json", "image.png"],
                    "maps": ["fields.json", "fields.npz"], "inspect": ["guide.png"],
                    "collect": ["receipt.json", "graph.json", "image.png", "preview.png", "face.png"]}[action]
            if action in ("collect","maps"):
                if action == "collect" and (uses_form(name) or name.startswith("block_")):
                    take.append("guide.png")
                # Wait only for this exact submission. A timeout never queues work.
                ready = take[0] if action == "maps" else take[-1]
                call("timeout 720 sh -c 'until test -s " + name + "/" + ready +
                     "; do sleep 3; done; sleep 1'")
            paths = [host + ":" + REMOTE + "/" + name + "/" + file for file in take]
            sp.run(scp + paths + [dest], check=True)
            if action in {"fetch","collect"}:
                receipt = read(dest / "receipt.json")
                if (digest(dest / "image.png") != receipt["sha256"]
                        or digest(dest / "graph.json") != receipt["graph"] or receipt["variant"] != name):
                    raise ValueError(name)
                print(name, receipt["seconds"], receipt["sha256"], flush=True)
            if action == "maps":
                rec = read(dest / "fields.json")
                if rec["sha256"] != digest(dest / "fields.npz") or rec["image"] != digest(dest / "image.png"):
                    raise ValueError("Map transfer or source mismatch")
        if action in {"fetch", "collect"} and not (ROOT / "versions.txt").exists():
            sp.run(scp + [host + ":" + REMOTE + "/versions.txt", ROOT], check=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=["quote", "create", "recover", "status", "renew", "setup", "weights",
                                        "upload", "submit", "geometry", "logs", "progress", "fetch",
                                        "maps", "preview", "inspect", "collect", "inputs", "panels", "form", "terminate"])
    cli.add_argument("items", nargs="*")
    cli.add_argument("--after", help="Require FINISHED in the named pod log before a planned batch")
    args = cli.parse_args()
    if args.action == "terminate":
        terminate(ROOT)
    elif args.action in {"create", "recover", "quote", "status"}:
        dict(create=create, recover=recover, quote=quote, status=verify)[args.action]()
    else:
        connect(args.action, args.items, args.after)
    if args.action in {"status", "renew", "terminate", "recover", "create"}:
        display(estimate())
