"""One private H3 study on one Canadian pod. No credentials in the worker.
A server-side lease survives a controller failure. Polling cannot extend it.
"""
import argparse
from datetime import datetime, timezone, timedelta
import fcntl
import hashlib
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
from pod_spend import CAP, ORBIT_CAP, FRONT_CAP, MONTHLY, CAPTURES, estimate, display

ROOT = CACHE.parent / "turn"
ORBIT = CACHE.parent / "orbit"
FRONT = CACHE.parent / "front-fields"
NATIVE = CACHE.parent / "front-native"
RESPONSE = CACHE.parent / "front-response"
URGT = CACHE.parent / "front-urgt"
MOSAIC = CACHE.parent / "front-mosaic"
SOURCE_STUDY = CACHE.parent / "front-source"
PLAIN_STUDY = CACHE.parent / "front-plain"
RIG_STUDY = CACHE.parent / "front-rig"
TAKES={name:CACHE.parent/("front-"+name) for name in CAPTURES}
ISOLATED=(SOURCE_STUDY,PLAIN_STUDY,RIG_STUDY,*TAKES.values())
MEASUREMENTS = (FRONT, NATIVE, RESPONSE, *ISOLATED, URGT, MOSAIC)
ART = CACHE.parent / "turn"
GPU, DC = "NVIDIA A40", "CA-MTL-1"
DISK, LIMIT, HOURS = 180, .59, 2
MANUAL_MINUTES = None  # Only inside a confirmed Studio placement.
MAX_MINUTES = 235   # includes the requested matched rear comparison
RESERVE = .14       # leave more than 13 minutes of stop/transfer contingency at $0.615/h
REMOTE = "/root/orla"
BODY = "59e8b457526833eeddd3e45c1ac42b4336f6a8a01542d41b8d2f33e926a2c293"
CODE = ["h3.py", "h3_setup.py", "h3-models.json", "h3-turn-models.json", "h3-photo.txt",
        "h3_turn.py", "h3_brief.py", "h3_orbit.py", "h3_block.py", "h3_fields.py", "h3_panels.py", "h3_colour.py", "h3_probe.py"]
FORM_INPUTS={"cast16":"form","blank16":"blank","pale16":"pale"}
SCULPT_MODULES = {
    "": ["base.py", "native_build.py", "raster.py", "raster.cpp"],
    "depth/": ["rays.py", "camera.py", "fusion.py", "evaluate.py"],
    "sculpt/": ["fit.py", "surface.py", "evidence.py", "store.py", "checks.py", "hull.py", "calibrate.py", "job.py"],
}


def uses_form(name):
    return name in FORM_INPUTS or name.startswith(("guided_", "crop_", "compact_"))


def now():
    return datetime.now(timezone.utc).replace(microsecond=0)


def read(path):
    return json.loads(path.read_bytes())


def lease(start, current):
    if ROOT == TAKES.get("drive"):
        if MANUAL_MINUTES is not None:
            return current + timedelta(minutes=MANUAL_MINUTES)
        # Use the same price and remaining-allocation limits quoted in Studio.
        return min(current + timedelta(hours=HOURS), start + timedelta(minutes=drive_limit(FRONT_CAP,LIMIT)))
    if ROOT == URGT and GPU == "NVIDIA H100 80GB HBM3":
        # A two-hour reservation would exceed the balance. End after 20 minutes
        # even if a controller requests renewal, with room for transfer cleanup.
        return start + timedelta(minutes=20)
    limit = 140 if ROOT in MEASUREMENTS else 630 if ROOT==ORBIT else MAX_MINUTES
    return min(current + timedelta(hours=HOURS), start + timedelta(minutes=limit))


def drive_limit(allowance, max_rate):
    """Whole minutes at the quoted ceiling, including disk and readback tolerance."""
    return min(140,int(60*(allowance-RESERVE)/(max_rate+.03+DISK*MONTHLY/720)))


def remaining_deadline(start, cost):
    """Keep earlier session charges and storage inside the same permission."""
    if ROOT == TAKES.get("drive") and MANUAL_MINUTES is not None:
        return lease(start, now())
    if ROOT == ORBIT or ROOT in MEASUREMENTS:
        allowance = FRONT_CAP if ROOT in MEASUREMENTS else ORBIT_CAP
        seconds = int(3600 * (allowance - RESERVE) / (float(cost) + DISK * MONTHLY / 720))
        return start + timedelta(seconds=seconds)
    earlier = ROOT.parent / "h3"
    prior = .45
    if (earlier / "requested.json").is_file():
        if not (earlier / "deleted.json").is_file():
            raise RuntimeError("Resolve the earlier rental before extending")
        # A first readback can precede this pod's own local billing receipt.
        from pod_spend import at
        b, d = read(earlier / "billing.json"), read(earlier / "deleted.json")
        if d["id"] != read(earlier / "pod.json")["id"]:
            raise ValueError("Check prior rental")
        hours = (at(d["verified"]) - at(b["createdAt"])).total_seconds() / 3600
        prior = max(prior, hours * (float(b["cost"]) + 160 * MONTHLY / 720))
    seconds = int(3600 * (CAP - prior - RESERVE) / (float(cost) + DISK * MONTHLY / 720))
    return start + timedelta(seconds=seconds)


def price_at(gpus,sites,gpu_id,dc_id,limit):
    gpu = next((g for g in gpus if g["id"] == gpu_id),None)
    dc = next((c for c in sites if c["id"] == dc_id),None)
    if not gpu or not dc or not gpu.get("secure"):
        return None
    rate = float(gpu["price"]["secure"])
    disk = float(dc["podDiskPrice"]["containerDiskPerGbMonth"])
    stock = [g["availability"] for g in dc.get("gpuAvailability", []) if g["id"] == gpu_id]
    if not 0 < rate <= limit or not 0 <= disk <= MONTHLY or stock not in (
            ["LOW"], ["MEDIUM"], ["HIGH"]):
        return None
    print(gpu_id, dc_id, stock, "USD/h", round(rate + disk * DISK / 720, 4), flush=True)
    return rate


def catalog():
    return (api("GET", "catalog/gpus")["gpus"],
            api("GET", "catalog/datacenters?include=GPU_AVAILABILITY")["dataCenters"])


def quote():
    rate=price_at(*catalog(),GPU,DC,LIMIT)
    if rate is None:
        raise RuntimeError("Requote or check regional availability before creating")
    return rate


def create(*, max_rate=LIMIT):
    ROOT.mkdir(mode=0o700, parents=True, exist_ok=True)
    if (ROOT / "requested.json").exists():
        raise FileExistsError("One request only. Use recover for a lost response.")
    manual = ROOT == TAKES.get("drive") and MANUAL_MINUTES is not None
    if manual:
        if type(MANUAL_MINUTES) is not int or not 15 <= MANUAL_MINUTES <= 120:
            raise ValueError("Choose a stop between 15 and 120 minutes")
    elif ROOT in MEASUREMENTS:
        prior=estimate()
        if (not prior["verifiedClosed"] or prior["capUSD"]!=CAP+ORBIT_CAP
                or prior["remainingUSD"]<FRONT_CAP):
            raise RuntimeError("Verify the turn receipts and remaining overall budget first")
    elif ROOT == ORBIT:
        prior=estimate()
        if not prior["verifiedClosed"] or prior["estimateUSD"]>CAP:
            raise RuntimeError("Check prior charges and closure")
    price = quote()
    if price > max_rate:
        raise RuntimeError("New price exceeds the accepted quote. Check the latest price.")
    key = ROOT / "ssh"
    if not key.exists():
        sp.run(["ssh-keygen", "-q", "-t", "ed25519", "-f", key, "-N", "", "-C", "orla-turn"], check=True)
    start = now()
    prefix={ORBIT: "orla-orbit-", FRONT: "orla-front-", NATIVE: "orla-native-",
            RESPONSE: "orla-response-", SOURCE_STUDY: "orla-source-",
            PLAIN_STUDY: "orla-plain-", RIG_STUDY: "orla-rig-", URGT: "orla-urgt-", MOSAIC: "orla-mosaic-",
            **{folder:"orla-"+name+"-" for name,folder in TAKES.items()}}.get(ROOT, "orla-turn-")
    req = dict(name=prefix + secrets.token_hex(6), requested=start.isoformat(),
               rate=price, stopAt=lease(start, start).isoformat())
    if ROOT == URGT or ROOT == TAKES.get("drive"):
        req["gpu"] = GPU
        req["site"] = DC
    if ROOT==ORBIT:
        req["allocationUSD"]=ORBIT_CAP
    if manual:
        req["manualMinutes"] = MANUAL_MINUTES
    elif ROOT in MEASUREMENTS:
        req["allocationUSD"]=FRONT_CAP
    if lease(start,start)>remaining_deadline(start,price):
        raise RuntimeError("Insufficient funds for the initial lease")
    spec = dict(name=req["name"], image=IMAGE, disk=DISK, ports=["22/tcp"], cloud="SECURE",
                dataCenterIds=[DC], gpu=dict(id=GPU, count=1), stopAt=req["stopAt"],
                env={"PUBLIC_KEY": key.with_suffix(".pub").read_text().strip()})
    with (ROOT / "requested.json").open("x") as f:
        json.dump(req, f)
    print(req, flush=True)
    try:
        response = api("POST", "pods", spec)
    except RuntimeError as err:
        # A low-stock quote can expire between GET and POST. Only a
        # definite refusal followed by an empty lookup frees this slot.
        if str(err).startswith("RunPod POST pods 400: "):
            reject_capacity(req,json.loads(str(err).split(": ",1)[1]))
        raise
    register(req, response["id"])


def register(req, ident):
    with (ROOT / "pod.json").open("x") as f:
        json.dump(dict(req, id=ident), f)
    try:
        verify()
    except Exception:
        terminate(ROOT)
        raise


def reject_capacity(req,error):
    """Archive one known 400 response. No retry or inference is triggered."""
    expected="There are no longer any instances available with the requested specifications. Please refresh and try again."
    if not isinstance(error,dict) or error.get("status")!=400 or error.get("detail")!=expected:
        raise ValueError("Unrecognised capacity rejection. Retain the original request.")
    name=req["name"]
    path=ROOT/"requested.json"
    if (re.fullmatch(r"orla-[a-z]+-[a-f0-9]{12}",name) is None or
            read(path)!=req or any((ROOT/file).exists() for file in ("pod.json","billing.json","deleted.json"))):
        raise ValueError("Request changed or already has a rental receipt")
    if any(p["name"]==name for p in api("GET","pods")["pods"]):
        raise RuntimeError("Resolve the matching rental before retrying")
    archive=ROOT/"refused"/name
    archive.mkdir(mode=0o700,parents=True,exist_ok=False)
    write(archive/"reply.json",dict(status=400,detail=expected,matched=0,checked=now().isoformat()))
    path.rename(archive/path.name)
    print("Capacity refused and no matching pod. Request retained under",archive)


def recover():
    req = read(ROOT / "requested.json")
    matches = [p for p in api("GET", "pods")["pods"] if p["name"] == req["name"]]
    if len(matches) != 1:
        raise RuntimeError(f"Found {len(matches)} matches for {req['name']}. No new request.")
    register(req, matches[0]["id"])


def verify(active=False, renew=False, *, fit=False, single=None):
    # Concurrent transfers and jobs can observe opposite sides of a renewal.
    # Serialise the GET/PATCH/readback so a late GET cannot shorten the ledger.
    with (ROOT / "billing.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _verify(active,renew,fit=fit,single=single)


def _verify(active=False, renew=False, *, fit=False, single=None):
    p = read(ROOT / "pod.json")
    if ROOT==ORBIT and p.get("allocationUSD")!=ORBIT_CAP:
        raise ValueError("Check study allocation")
    if ROOT == TAKES.get("drive") and MANUAL_MINUTES is not None:
        if p.get("manualMinutes") != MANUAL_MINUTES:
            raise ValueError("Check Studio rental duration")
    elif ROOT in MEASUREMENTS and p.get("allocationUSD")!=FRONT_CAP:
        raise ValueError("Check front allocation")
    path = "pods/" + p["id"]
    data = api("GET", path)
    start = datetime.fromisoformat(p["requested"])
    if not data or data.get("id") != p["id"] or data["name"] != p["name"]:
        raise RuntimeError("Pod missing or changed")
    notebook = ROOT == TAKES.get("drive")
    ceiling = LIMIT if notebook else LIMIT + .03
    if (data["dataCenterId"] != DC or data["gpu"]["id"] != GPU or data["gpu"]["count"] != 1
            or data["cloud"] != "SECURE" or not 0 < float(data["cost"]) <= ceiling
            or data.get("locked") or not data.get("stopAt")):
        raise ValueError("Invalid placement, price, lock or missing shutdown")
    stop = datetime.fromisoformat(data["stopAt"])
    target = lease(start, now())
    if stop > target:
        raise ValueError("Provider timer exceeds the session ceiling")
    if active:
        target = min(target, remaining_deadline(start, data["cost"]))
        if stop > target:
            raise RuntimeError("Cost ceiling reached. Retrieve results and terminate.")
    # Studio quotes a specific expiry. A normal render or map request there
    # must leave it untouched, even during a long notebook session.
    auto = not notebook and target - stop >= timedelta(minutes=10)
    if active and (renew or auto) and target > stop:
        if data.get("status") != "RUNNING":
            raise RuntimeError("Cannot renew an inactive pod")
        api("PATCH", path, {"stopAt": target.isoformat()})
        verified = _verify(active=active,fit=fit,single=single)
        if datetime.fromisoformat(read(ROOT / "billing.json")["stopAt"]) != target:
            raise RuntimeError("Server did not confirm the requested expiry")
        return verified
    # Separate the measured duration of one LCM frame (261–286 s) or a
    # single map set from longer queues. Retain time to transfer and close.
    # Neither a short job nor a CPU fit can move the budget deadline.
    minimum={"submit":400,"geometry":180}.get(single,240 if fit else 480)
    if active and stop - now() < timedelta(seconds=minimum):
        raise RuntimeError("Session exhausted. Retrieve results and terminate.")
    summary = {k: data.get(k) for k in ("name", "status", "dataCenterId", "cost", "createdAt", "stopAt")}
    direct = (data.get("ssh") or {}).get("direct")
    # Keep subsecond precision here. The first status can arrive in the
    # same second as a fractional provider createdAt. Lease stops use now()
    # rounded down to match the server's timer granularity.
    summary.update(checked=datetime.now(timezone.utc).isoformat(), direct=bool(direct))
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


def wait_budget(action, items):
    """Controller-only wait. A timeout does not retry, renew or cancel a GPU job."""
    return 1200 if ROOT==ORBIT and action in {"submit","geometry","collect","maps","regions","tiles"} else 720


def install_return(dest, take, action, name, received):
    """Validate in staging. A receipt becomes visible only after its complete data."""
    for file in take:
        value = received / file
        if not value.is_file() or value.stat().st_size == 0:
            raise ValueError(f"{name}: incomplete {file}")
        old = dest / file
        if old.exists() and digest(old) != digest(value):
            raise ValueError(f"{name}: refusing to replace {file}")
    if action in {"fetch", "collect"}:
        receipt = read(received / "receipt.json")
        if (digest(received / "image.png") != receipt["sha256"]
                or digest(received / "graph.json") != receipt["graph"] or receipt["variant"] != name):
            raise ValueError(name)
    if action == "maps":
        rec = read(received / "fields.json")
        if rec["sha256"] != digest(received / "fields.npz") or rec["image"] != digest(dest / "image.png"):
            raise ValueError("Map transfer or source mismatch")
    if action == "tiles":
        from h3_sensors import plan,check
        job = plan(ART,[name],read(HERE/"h3-turns.json")["files"])[name]
        check(received,job)
    if action == "controls":
        rec = read(received / "probe.json")
        if (rec["sha256"] != digest(received / "probe.npz") or rec["image"] != digest(dest / "image.png")
                or rec["fields"] != digest(dest / "fields.npz")):
            raise ValueError("Check probe source and measurements")
    for file in sorted(take, key=lambda x: x in {"receipt.json", "fields.json", "probe.json", "tiles.json"}):
        # Staging lives under dest on the same filesystem. Never clobber another fetch.
        try:
            (dest / file).hardlink_to(received / file)
        except FileExistsError:
            if digest(dest / file) != digest(received / file):
                raise ValueError(f"{name}: conflicting transfer of {file}")
    if action in {"fetch", "collect"}:
        print(name, receipt["seconds"], receipt["sha256"], flush=True)
    if action == "controls":
        print("Verified", name, rec["seconds"])


def connect(action, items, after=None):
    if ROOT in ISOLATED:
        if action!="renew" or items or after:
            raise ValueError("Use the pinned single-call source controller")
        verify(active=True,renew=True)
        return
    for name in items:
        validate(name)
    if ROOT==NATIVE:
        from h3_front_native import remote
        if action in ("complete","progress","fetch"):
            from h3_native_padding import remote
        cuts={"regions","tiles","probelog"}
        if action in cuts:
            from h3_native_windows import remote
        phases={"relative","ranges","rangelog"}
        if action in phases:
            from h3_native_phases import remote
        controls={"probe","inspect","controls"}
        if action in controls:
            from h3_window_phases import remote
        if items or after or action not in {"setup","logs","geometry","maps","renew","complete","progress","fetch"}|cuts|phases|controls:
            raise ValueError("Only the covered front and its sensor controls are authorised")
        endpoint=verify(active=action in {"setup","geometry","complete","regions","relative","probe","renew"},renew=action=="renew")
        if action=="setup":
            for _ in range(24):
                if endpoint:
                    break
                time.sleep(10)
                endpoint=verify(active=True)
        if action!="renew":
            remote(action, ROOT, endpoint)
        return
    if action=="complete":
        raise ValueError("Metadata recovery is specific to the native worker")
    probes={"probeinstall","probeverify","probelog","probeinput","probereturn"}
    if ROOT!=FRONT and action in {"correct4k","maps4k","relative","rangelog","ranges"}|probes:
        raise ValueError("Use the dedicated front worker")
    if ROOT in (FRONT, RESPONSE):
        if not (items or after) and action in probes:
            from h3_front_clean import remote
            remote(action,ROOT,verify(active=action in {"probeinstall","probeverify","probeinput"}))
            return
        if not (items or after) and action in {"relative","rangelog","ranges"}:
            from h3_front_large import remote
            remote(action,ROOT,verify(active=action=="relative"))
            return
        if not (items or after) and action in {"correct4k","progress","maps4k"}:
            from h3_front_memory import remote
            remote(action,ROOT,verify(active=action=="correct4k"))
            return
        if items or after or action not in {"setup","geometry","logs","maps","renew"}:
            raise ValueError("This worker accepts just the registered front")
        endpoint = verify(active=action in {"setup","geometry","renew"}, renew=action=="renew")
        if action == "setup":
            for _ in range(24):
                if endpoint:
                    break
                time.sleep(10)
                endpoint = verify(active=True)
        if action != "renew":
            if ROOT == RESPONSE:
                from h3_front_response import remote
            else:
                from h3_front_sensor import remote
            remote(action, ROOT, endpoint)
        return
    if action in ("regions","tiles"):
        if (ROOT!=ORBIT or not 1<=len(items)<=5 or len(set(items))!=len(items) or
                any(n not in ("blend48","capture48_right","capture48_rear4") and
                    not n.startswith(("shot_orla_","capture48_clean_")) for n in items)):
            raise ValueError("Choose only existing Orla photographs on the turn pod")
    single=action if (len(items)==1 and items[0].startswith(("capture48_", "shot_"))
                      and action in {"submit","geometry"}) else None
    if ROOT==ORBIT:
        if action in ("submit","geometry") and (len(items)>2 or len(set(items))!=len(items)):
            raise ValueError("This worker estimates up to two distinct jobs per batch")
        if action in ("upload","form","panels","inputs","probe","controls"):
            raise ValueError("Use anchors for this rental. No original portrait or other inputs.")
        if action in ("submit","geometry","fetch","maps","collect","preview") and not all(
                name.startswith(("capture48_clean_","shot_orla_")) or
                (action in ("geometry","maps") and name=="capture48_rear4") for name in items):
            raise ValueError("Outside this turn")
    endpoint = verify(active=action in {"setup", "submit", "geometry", "regions", "weights", "renew","form","solver","sculpt","probe"},
                      renew=action == "renew", fit=action == "sculpt",single=single)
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
    elif action == "anchors":
        if ROOT!=ORBIT or items:
            raise ValueError("Use only with --orbit")
        # Send only the selected covered photographs. A minimal receipt is
        # enough for the map worker. The original source guides stay local.
        from h3_publish import checked
        pins=read(HERE/"h3-turns.json")["files"]
        for name,view in (("blend48","front"),("capture48_rear4","rear"),("capture48_right","right")):
            r=checked(name,pins[name])
            if r["study"]["view"]!=view:
                raise ValueError("Changed anchor")
            call("mkdir -p "+name)
            send([ART/name/"image.png"], name+"/")
            with tempfile.TemporaryDirectory() as tmp:
                info=Path(tmp)/"receipt.json"
                write(info,{k:r[k] for k in ("variant","sha256","study","seed","inputs","extensions")})
                send([info],name+"/")
                call("echo '"+r["sha256"]+"  "+name+"/image.png' | sha256sum -c - && "
                     "echo '"+digest(info)+"  "+name+"/receipt.json' | sha256sum -c -")
    elif action == "upload":
        call("grep -qx READY setup.log && curl -fsS http://127.0.0.1:8188/system_stats >/dev/null")
        if digest(CACHE / "portrait.png") != PORTRAIT or digest(CACHE / "body.png") != BODY:
            raise ValueError("Changed original guides")
        send([CACHE / "portrait.png", CACHE / "body.png"], "ComfyUI/input/")
    elif action == "weights":
        launch("h3_setup.py fields", action)
    elif action == "solver":
        if items:
            raise ValueError("No inputs needed to stage the solver")
        # Isolate these wheels from the live ComfyUI environment.
        call("command -v c++ && mkdir -p pipeline/depth pipeline/sculpt .cache && "
             "env/bin/python -m pip install --target sculpt_tools --only-binary=:all: --no-deps -q "
             "opencv-python-headless==5.1.0.95 scikit-image==0.26.0 lazy-loader==0.6 "
             "imageio==2.38.2 tifffile==2026.12.12")
        for folder,files in SCULPT_MODULES.items():
            send([HERE.parents[1]/"pipeline"/folder/f for f in files], "pipeline/"+folder)
        call("PYTHONPATH=sculpt_tools:pipeline env/bin/python -c 'from sculpt import job; "
             "print(job.cv2.__version__,job.skimage.__version__)'")
    elif action in {"sculpt","surface"}:
        from h3_archive import restore
        book=read(HERE/"h3-turns.json")
        study,=items
        spec=book["fits"][study]
        if action=="sculpt":
            # Only the named inputs already present on the worker may enter.
            group=spec["group"]
            selection=book["groups"][group]
            minimal=dict(groups={group:selection},fits={study:spec},
                         files={k:book["files"][k] for k in selection["jobs"]})
            for name,pins in minimal["files"].items():
                validate(name)
                for f in ("image.png","receipt.json","fields.npz","fields.json"):
                    if digest(ROOT/name/f)!=pins[f]:
                        raise ValueError("Unverified source "+name)
            send([HERE.parents[1]/"pipeline/sculpt/job.py"],"pipeline/sculpt/")
            with tempfile.TemporaryDirectory() as tmp:
                deck=Path(tmp)/"h3-turns.json"
                write(deck,minimal)
                send([HERE/"h3_body.py",HERE/"h3_archive.py",HERE/"h3_colour.py",deck])
            cmd="env/bin/python h3_body.py "+study
            call("export PYTHONPATH=sculpt_tools:pipeline OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 THRUM_OFFLINE=1; "
                 +cmd+" --plan > "+study+".plan && "+cmd+" > "+study+".run && env/bin/python h3_archive.py "+study)
        dest=ROOT/(study+".zip")
        sp.run(scp+[host+":"+REMOTE+"/"+study+".zip",dest],check=True)
        home=ROOT.parents[1]/"sculpt81"
        print(restore(study,dest,book,home))
        sp.run(["node",HERE.parent/"81-sculpt/validate.mjs",home/(study+".jsonl"),home],check=True)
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
    elif action in {"submit", "geometry", "probe", "regions"}:
        if not items:
            raise ValueError("Explicit variant list required")
        # Snapshot dependencies before waiting. A controller edit while queued
        # must not leave the remote worker with a partial revision.
        modules={name:(HERE/name).read_bytes() for name in CODE if name.endswith(".py")}
        extra={}
        if action=="regions":
            from h3_sensors import plan
            jobs=plan(ART,items,read(HERE/"h3-turns.json")["files"])
            if any((ART/item/"tiles.json").exists() for item in items):
                raise ValueError("Reuse existing crop predictions")
            modules={"h3_sensors.py":(HERE/"h3_sensors.py").read_bytes(),
                     "regions_"+items[0]+".json":json.dumps(jobs).encode()}
        if action=="submit" and any(n.startswith("shot_") for n in items):
            if ROOT!=ORBIT:
                raise ValueError("Only on the separate turn worker")
            from h3_orbit import attempt
            from h3_turn import ANCHOR, ANCHOR_SHA
            modules["orbit.json"]=(HERE/"orla-orbit.json").read_bytes()
            cast=json.loads(modules["orbit.json"])
            if cast["id"]!="orla" or cast["front"]!={"job":ANCHOR,"sha256":ANCHOR_SHA}:
                raise ValueError("Outside this turn")
            for name in items:
                if not name.startswith("shot_"):
                    continue
                row=attempt(cast,name)
                for filename,sha in row["inputs"].items():
                    if filename==ANCHOR+".png" and sha==ANCHOR_SHA:
                        continue
                    if (any(name in cast.get(k,[]) for k in ("between","fromProfile")) and filename in
                            ("capture48_rear4.png","capture48_right.png","shot_orla_left_pivot.png")
                            and sha==read(HERE/"h3-turns.json")["files"][Path(filename).stem]["image.png"]):
                        # The left candidate was generated here. No new pixel transfers.
                        continue
                    if (filename=="capture48_rear4.png" and name in cast.get("fromRear",[])
                            and sha==read(HERE/"h3-turns.json")["files"]["capture48_rear4"]["image.png"]):
                        # Already on this pod. No other guide or upload.
                        continue
                    if filename!=name+"_rays.png":
                        raise ValueError("Unexpected additional guide")
                    extra[filename]=(ART/"inputs"/filename).read_bytes()
                    if hashlib.sha256(extra[filename]).hexdigest()!=sha:
                        raise ValueError("Regenerate the pinned projection")
        if after:
            validate(after)
            # Only a successfully finished job can release this explicit dependency.
            marker="READY" if after=="setup" else "FINISHED"
            call(f"timeout {wait_budget(action,items)} sh -c 'until grep -qsx " + marker + " " + after +
                 ".log; do grep -qs Traceback " + after + ".log && exit 1; sleep 4; done; sleep 1'")
            if after=="setup" and action=="geometry":
                call("timeout 720 sh -c 'until grep -qsx \"FIELDS READY\" weights.log; "
                     "do grep -qs Traceback weights.log && exit 1; sleep 4; done'")
            if verify(active=True,single=single) != endpoint:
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
            for name,data in extra.items():
                (Path(tmp)/name).write_bytes(data)
            if extra:
                send([Path(tmp)/name for name in extra], "ComfyUI/input/")
            for name,data in modules.items():
                (Path(tmp)/name).write_bytes(data)
            send([Path(tmp)/name for name in modules])
        if action=="regions":
            launch(shlex.join(["h3_sensors.py","--worker","regions_"+items[0]+".json"]),action+"_"+items[0])
        else:
            worker={"submit":["h3_turn.py"],"geometry":["h3_fields.py"],"probe":["h3_probe.py","--measure"]}[action]
            launch(shlex.join([*worker, *items]), action + "_" + items[0])
    elif action=="inputs":
        # Retrieve only derived guide files explicitly named by pinned graphs.
        allowed={"shoulders_down.png","face_crop.png","cast16_guide.png","cast16_face.png","cast16_small.png","direct4_small.png","athlete.png"}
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
    elif action in {"fetch", "maps", "preview", "inspect", "collect", "controls", "tiles"}:
        for name in items:
            dest = ART / name if ROOT==ORBIT else ROOT / name
            dest.mkdir(exist_ok=True)
            take = {"preview": ["preview.png", "face.png"], "fetch": ["receipt.json", "graph.json", "image.png"],
                    "controls":["probe.json","probe.npz"],"tiles":["tiles.json","tiles.npz"],
                    "maps": ["fields.json", "fields.npz"], "inspect": ["guide.png"],
                    "collect": ["receipt.json", "graph.json", "image.png", "preview.png", "face.png"]}[action]
            if action in ("collect","maps","controls","tiles"):
                if action == "collect" and (uses_form(name) or name.startswith("block_")
                        or name.startswith("shot_") and name in read(HERE/"orla-orbit.json").get("projections",{})):
                    take.append("guide.png")
                # Wait only for this exact submission. A timeout never queues work.
                ready = take[0] if action != "collect" else take[-1]
                call(f"timeout {wait_budget(action,items)} sh -c 'until test -s " + name + "/" + ready +
                     "; do sleep 3; done; sleep 1'")
            paths = [host + ":" + REMOTE + "/" + name + "/" + file for file in take]
            with tempfile.TemporaryDirectory(dir=dest) as tmp:
                sp.run(scp + paths + [tmp], check=True)
                install_return(dest, take, action, name, Path(tmp))
        if action in {"fetch", "collect"} and not (ROOT / "versions.txt").exists():
            sp.run(scp + [host + ":" + REMOTE + "/versions.txt", ROOT], check=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=["quote", "create", "recover", "status", "renew", "setup", "weights",
                                        "upload", "anchors", "submit", "geometry", "logs", "progress", "fetch",
                                        "maps", "correct4k", "maps4k", "relative", "rangelog", "ranges", "complete",
                                        "probeinstall", "probeverify", "probelog", "probeinput", "probereturn",
                                        "preview", "inspect", "collect", "inputs", "panels", "form", "solver",
                                        "sculpt", "surface", "probe", "controls", "regions", "tiles", "terminate"])
    cli.add_argument("items", nargs="*")
    job=cli.add_mutually_exclusive_group()
    job.add_argument("--orbit",action="store_true",help="Use the separate Orla turnaround rental")
    job.add_argument("--front",action="store_true",help="Front fields only, within the Orla budget")
    job.add_argument("--native",action="store_true",help="One-photo model comparisons inside the Orla budget")
    job.add_argument("--response",action="store_true",help="Same-photo sampling and colour sensitivity inside the Orla budget")
    job.add_argument("--source",action="store_true",help="Placement and shutdown for the separate source comparison")
    job.add_argument("--plain",action="store_true",help="Placement and shutdown for the last wording control")
    job.add_argument("--rig",action="store_true",help="Placement and shutdown for the signed-sheet and rig comparison")
    job.add_argument("--take",choices=TAKES,help="Placement and shutdown for a signed-design front")
    cli.add_argument("--after", help="Require FINISHED in the named pod log before a planned batch")
    args = cli.parse_args()
    if args.orbit:
        ROOT=ORBIT
    if args.front:
        ROOT=FRONT
    if args.native:
        ROOT=NATIVE
    if args.response:
        ROOT=RESPONSE
    if args.source:
        ROOT=SOURCE_STUDY
    if args.plain:
        ROOT=PLAIN_STUDY
    if args.rig:
        ROOT=RIG_STUDY
    if args.take:
        ROOT=TAKES[args.take]
    if args.action == "terminate":
        terminate(ROOT)
    elif args.action in {"create", "recover", "quote", "status"}:
        dict(create=create, recover=recover, quote=quote, status=verify)[args.action]()
    else:
        connect(args.action, args.items, args.after)
    if args.action in {"status", "renew", "terminate", "recover", "create"}:
        display(estimate())
