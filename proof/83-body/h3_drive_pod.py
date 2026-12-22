"""One local notebook rental at a time, using the existing Thrum provider controller."""
from contextlib import contextmanager
from datetime import datetime
import math
import os
from pathlib import Path
import re
import secrets
import subprocess as sp
import tempfile
import time

import h3_session as control
import h3_active
import h3_pod
import h3_drive_plan as d
import pod_spend

START = "Rent A40"
OFFERS = {
    "A40": ("NVIDIA A40","CA-MTL-1",.59),
    "A100": ("NVIDIA A100 80GB PCIe","CA-MTL-3",2.09),
}
REMOTE = control.REMOTE
ONLINE = {"offers", "rent", "quote", "start", "status", "renew", "install", "recover", "delete",
          "render", "measure", "collect", "progress", "interrupt", "dismiss"}


def current():
    pending = [p.parent for p in (d.HOME / "pods").glob("*/requested.json")
               if not (p.parent / "deleted.json").is_file()]
    if len(pending) > 1:
        raise RuntimeError("Check multiple unresolved notebook rentals in RunPod")
    if not pending:
        return None
    path = pending[0]
    if (path.is_symlink() or path.parent.is_symlink() or not re.fullmatch("[a-f0-9]{16}", path.name)
            or not re.fullmatch("orla-drive-[a-f0-9]{12}", d.read(path / "requested.json")["name"])):
        raise ValueError("Check the original rental receipts")
    if (path / "pod.json").exists():
        p = d.read(path / "pod.json")
        if (p["name"] != d.read(path / "requested.json")["name"] or not re.fullmatch("[a-zA-Z0-9-]+", p["id"])):
            raise ValueError("Mismatched pod receipts")
    return path


def pending(session):
    file = session / "pending.json"
    if not file.exists():
        return None
    task = d.read(file)
    if task["phase"] not in ("render", "measure") or not d.JOB.fullmatch(task["job"]):
        raise ValueError("Invalid pending task")
    return task


def snapshot(*, live=False):
    session = current()
    result = dict(name=None, state="Closed", active=None, session=None, setup="Idle",
                  cap=control.FRONT_CAP, eligible=False)
    if session:
        req = d.read(session / "requested.json")
        result.update(name=req["name"], state="Recover", session=session.name, active=pending(session),
                      cap=req.get("allocationUSD",control.FRONT_CAP),gpu=req.get("gpu","NVIDIA A40"),
                      site=req.get("site","CA-MTL-1"),manualMinutes=req.get("manualMinutes"))
        if (session / "pod.json").exists():
            result.update(state="Verify", pod=d.read(session / "pod.json")["id"])
        if (session / "billing.json").is_file():
            last = d.read(session / "billing.json")
            result.update(state=last["status"], ssh=last["direct"], checked=last["checked"],
                          stopAt=last["stopAt"], setup="Waiting for SSH" if not last["direct"] else "Not installed")
        if (session / "worker.json").is_file():
            worker = d.read(session / "worker.json")
            result.update(setup=worker["state"], started=worker.get("started"))
    try:
        result["ledger"] = h3_active.snapshot(base=d.HOME.parent, live=live)
        prior=pod_spend.estimate(d.HOME.parent)
        result["eligible"] = not session and not result["ledger"].get("open")
        if not session:
            result["cap"]=allowance(prior)
    except (ValueError, KeyError) as err:
        result["ledger"] = dict(error=str(err))
    return result


@contextmanager
def registered(session):
    offer = d.read(session/"accepted.json")
    validate_offer(offer)
    if (session/"requested.json").exists():
        req=d.read(session/"requested.json")
        if (req.get("gpu")!=offer["gpu"] or req.get("site")!=offer["site"] or
                req.get("manualMinutes")!=offer.get("manualMinutes") or
                req.get("allocationUSD")!=offer.get("cap") or not 0<req["rate"]<=offer["rate"]):
            raise ValueError("Check accepted pod, rate and budget")
    previous = control.ROOT, control.TAKES, control.MEASUREMENTS
    settings=control.GPU,control.DC,control.LIMIT,control.FRONT_CAP
    old_minutes = control.MANUAL_MINUTES
    control.MANUAL_MINUTES = offer.get("manualMinutes")
    control.ROOT = session
    control.GPU,control.DC,control.LIMIT,control.FRONT_CAP=offer["gpu"],offer["site"],offer["rate"],offer.get("cap",control.FRONT_CAP)
    control.TAKES = {**control.TAKES, "drive": session}
    control.MEASUREMENTS = (*control.MEASUREMENTS, session)
    try:
        yield
    finally:
        control.MANUAL_MINUTES = old_minutes
        control.ROOT, control.TAKES, control.MEASUREMENTS = previous
        control.GPU,control.DC,control.LIMIT,control.FRONT_CAP=settings


def allowance(prior):
    # Round down. Reopening the notebook after a short session must not require
    # the whole original sublimit to still be available.
    return max(0,min(pod_spend.FRONT_CAP, math.floor(100*prior["remainingUSD"])/100))


def gpu_label(gpu):
    name = gpu.removeprefix("NVIDIA ").removeprefix("GeForce ")
    if name.startswith("RTX "):
        return " ".join(name.split()[:3 if name.startswith("RTX PRO ") else 2])
    return name.split()[0].split("-")[0]


def validate_offer(offer):
    if "manualMinutes" in offer:
        minutes = offer["manualMinutes"]
        if (type(minutes) is not int or minutes != offer["minutes"] or not 15 <= minutes <= 120
                or not offer["gpu"].startswith("NVIDIA ") or not re.fullmatch(r"[A-Z0-9-]+", offer["site"])
                or not 0 < offer["rate"] < math.inf or "cap" in offer
                or offer["confirm"] != "Rent " + gpu_label(offer["gpu"])
                or offer["hourly"] != offer["rate"] + control.DISK * pod_spend.MONTHLY / 720):
            raise ValueError("Check GPU, price and timed stop")
        return
    label=offer.get("label")
    if label not in OFFERS:
        raise ValueError("Refresh the quote")
    gpu,site,limit=OFFERS[label]
    rate=offer["rate"]
    if (offer["gpu"]!=gpu or offer["site"]!=site or offer["confirm"]!="Rent "+label
            or not 0<rate<=limit or offer["hourly"]!=rate+control.DISK*pod_spend.MONTHLY/720
            or not 0<offer["cap"]<=pod_spend.FRONT_CAP
            or offer["minutes"]!=min(120,control.drive_limit(offer["cap"],rate))
            or offer["minutes"]<15):
        raise ValueError("Check the selected GPU, price and timed stop")


def best_offer(prior):
    # All quotes are GETs. Choose once, then require consent to that exact
    # machine and price. A capacity rejection never tries another machine.
    gpus,sites=control.catalog()
    options=[]
    cap=allowance(prior)
    for label,(gpu,site,limit) in OFFERS.items():
        rate=control.price_at(gpus,sites,gpu,site,limit)
        if rate is None:
            continue
        minutes=min(120,control.drive_limit(cap,rate))
        if minutes<15:
            continue
        options.append(dict(label=label,gpu=gpu,site=site,rate=rate,minutes=minutes,
                            hourly=rate+control.DISK*pod_spend.MONTHLY/720,
                            confirm="Rent "+label,cap=cap))
    if not options:
        raise ValueError("No supported Montréal GPU fits the current budget and stock. Try Get live quote again later. No charge.")
    return min(options,key=lambda o:o["hourly"])


def eligible(prior):
    return (prior["verifiedClosed"] and prior["capUSD"] == pod_spend.CAP + pod_spend.ORBIT_CAP
            and control.drive_limit(allowance(prior),OFFERS["A40"][2])>=15)


def balance():
    prior = pod_spend.estimate(d.HOME.parent)
    if not eligible(prior):
        raise ValueError("Restore the closed Orla ledger and check the remaining allocation before renting")
    return prior


def manual(action, minutes, ticket, confirm):
    """Interactive rentals have their own receipts. A quote never reserves stock."""
    from h3_locations import offers
    if current():
        raise ValueError("Use the existing Studio pod or end that rental first.")
    if type(minutes) is not int or not 15 <= minutes <= 120:
        raise ValueError("Choose an automatic stop between 15 and 120 minutes.")
    file = d.HOME / "manual-offers.json"
    if action == "offers":
        choices = []
        for row in offers(*control.catalog(), minimum=24):
            if row["diskGBMonthUSD"] > pod_spend.MONTHLY:
                continue
            gpu = row["gpu"]
            rate = row["gpuUSD"]
            label = gpu_label(gpu)
            choices.append(dict(gpu=gpu, site=row["site"], label=label, stock=row["stock"],
                                vram=row["vramGB"], rate=rate, hourly=rate + control.DISK * pod_spend.MONTHLY/720,
                                minutes=minutes, manualMinutes=minutes, confirm="Rent " + label,
                                code=secrets.token_hex(16), time=control.now().isoformat()))
        choices.sort(key=lambda o:(o["vram"]<48,o["hourly"]))
        d.put(file, d.encode(choices), replace=True)
        if not choices:
            raise ValueError("No Secure NVIDIA GPUs with 24 GB or more and supported disk pricing are available. Refresh stock later.")
        return dict(offers=choices)
    choices = d.read(file) if file.is_file() else []
    selected = next((o for o in choices if o["code"] == ticket), None)
    if not selected or not 0 <= (control.now()-datetime.fromisoformat(selected["time"])).total_seconds() < 300:
        raise ValueError("Refresh GPU availability and check the new price.")
    validate_offer(selected)
    if confirm != selected["confirm"] or selected["minutes"] != minutes:
        raise ValueError("Confirm the chosen machine and stop time.")
    # Recheck hardware, location, stock and price before consuming the ticket.
    if not any(r["gpu"] == selected["gpu"] and r["site"] == selected["site"]
               and r["gpuUSD"] == selected["rate"] and r["diskGBMonthUSD"] <= pod_spend.MONTHLY
               for r in offers(*control.catalog(), minimum=24)):
        raise ValueError("Stock or price changed. Refresh the GPU list and choose again. No pod rented.")
    session = d.HOME / "pods" / secrets.token_hex(8)
    d.put(session/"accepted.json", d.encode(selected))
    file.rename(session/"quotes.json")
    with registered(session):
        control.create(max_rate=selected["rate"])
    return dict(message="Rental verified. Check startup to connect to your GPU.")


def placement(action, ticket, confirm):
    if current():
        raise ValueError("Reconnect to your existing pod")
    prior = balance()
    file = d.HOME / "quote.json"
    if action == "quote":
        item = dict(best_offer(prior),code=secrets.token_hex(8), time=control.now().isoformat(),
                    spent=prior["estimateUSD"])
        d.put(file, d.encode(item), replace=True)
        return dict(quote=item, message="Quote valid for five minutes. No pod rented.")
    if not file.is_file():
        raise ValueError("Get a new quote first")
    quote = d.read(file)
    validate_offer(quote)
    if confirm != quote["confirm"] or quote["cap"]!=allowance(prior):
        raise ValueError("Check the budget and type "+quote["confirm"])
    age = (control.now() - datetime.fromisoformat(quote["time"])).total_seconds()
    if not 0 <= age < 300 or ticket != quote["code"] or quote["spent"] != prior["estimateUSD"]:
        raise ValueError("Refresh the quote and inspect the new price")
    session = d.HOME / "pods" / secrets.token_hex(8)
    session.mkdir(mode=0o700, parents=True)
    file.rename(session / "accepted.json")
    with registered(session):
        control.create(max_rate=quote["rate"])
    return dict(message="Rental verified. Check status until SSH is ready, then install the worker.")


class Connection:
    def __init__(self, endpoint, path):
        self.ssh, self.scp, self.host = h3_pod.transport(endpoint, path)

    def call(self, cmd, *, root=False):
        result = sp.run([*self.ssh, ("" if root else "cd " + REMOTE + " && ") + cmd],
                        check=True, capture_output=True, timeout=70)
        return result.stdout.decode("utf-8", errors="replace").strip()

    def send(self, paths, dest=""):
        sp.run([*self.scp, *paths, self.host + ":" + REMOTE + "/" + dest],
               check=True, capture_output=True, timeout=300)

    def receive(self, name, files, local):
        sp.run([*self.scp, *[self.host + ":" + REMOTE + "/" + name + "/" + f for f in files], local],
               check=True, capture_output=True, timeout=300)


def guard(hashes):
    if any(not re.fullmatch(r"[A-Za-z0-9_./-]+", k) or ".." in k or not re.fullmatch("[0-9a-f]{64}", v)
           for k, v in hashes.items()):
        raise ValueError("Unsafe worker manifest")
    return " && ".join(f'test "$(sha256sum {k} | cut -c1-64)" = {v}' for k, v in hashes.items())


def install(link, session):
    worker = session / "worker.json"
    if worker.exists():
        raise ValueError("Setup already requested. Check progress.")
    paths = [d.h3.HERE / k for k in d.WORKER]
    files = {p.name: d.h3.digest(p) for p in paths}
    link.call("mkdir -p " + REMOTE, root=True)
    link.call("test ! -f setup.log && test $(df -Pk . | tail -1 | awk '{print $4}') -gt 66560000")
    link.send(paths)
    d.put(worker, d.encode(dict(state="Installing", files=files, started=control.now().isoformat())))
    link.call(guard(files) + " && test ! -f setup.log && python -m venv --system-site-packages --without-pip env && "
              "touch setup.started && (nohup env/bin/python -u h3_setup.py turn >setup.log 2>&1 </dev/null &)")
    return "Installing ComfyUI and verified base weights. No images sent."


def progress(link, session):
    task = pending(session)
    if not task and not (session / "worker.json").is_file():
        return "SSH ready. Install the worker first."
    log = task["job"] + "-" + task["phase"] + ".log" if task else "setup.log"
    marker = "DRIVE_FINISHED" if task else "READY"
    if task and "offsetWorker" in task:
        marker = "OFFSETS_FINISHED"
    # Show only coarse progress, never an arbitrary remote log or an environment variable.
    ready = ("echo Ready" if task else
             "echo Ready $(($(stat -c %Y setup.log) - $(stat -c %Y setup.started)))")
    if not task:
        working = ("if grep -qs 'Downloading' setup.log; then "
                   "echo Working $(grep -cE '^Verified (diffusion_models|text_encoders|vae)/' setup.log); "
                   "else echo Working preparing; fi")
    elif task["phase"] == "render":
        working = f"if test -f {task['job']}/prompt_id; then echo Working queued; else echo Working preparing; fi"
    elif "offsetWorker" in task:
        working = (f"if grep -qsx DRIVE_FINISHED {log}; then echo Working offsets; "
                   f"elif grep -qs 'Loaded pose' {log}; then echo Working pose; else echo Working preparing; fi")
    else:
        working = (f"if grep -qs 'Loaded pointmap' {log}; then echo Working pointmap; "
                   f"elif grep -qs 'Loaded normal' {log}; then echo Working normal; "
                   f"elif grep -qs 'Loaded pose' {log}; then echo Working pose; else echo Working preparing; fi")
    answer = link.call(f"if grep -qsx {marker} {log}; then {ready}; "
                       f"elif grep -qsE 'Traceback|^ERROR|^Killed' {log}; then echo Failed; "
                       f"elif test -f {log}; then {working}; else echo Unknown; fi")
    status, _, elapsed = answer.partition(" ")
    if status not in ("Ready", "Working", "Failed", "Unknown"):
        raise ValueError("Unexpected worker response")
    if not task:
        path = session / "worker.json"
        metadata = dict(d.read(path), state=status)
        if status == "Ready" and re.fullmatch(r"[0-9]{1,5}", elapsed):
            metadata["setupSeconds"] = int(elapsed)
        d.put(path, d.encode(metadata), replace=True)
    if status == "Ready":
        return "Ready to collect." if task else "Ready to render."
    if status in ("Failed", "Unknown"):
        return status + " · Check the pod log in " + REMOTE + "/" + log + ". No retries."
    if not task and elapsed in ("0", "1", "2", "3"):
        if elapsed == "3":
            return "All three model files verified. Finishing installation and starting ComfyUI."
        return "Installing H3 · " + elapsed + " of 3 model files verified."
    if elapsed == "preparing":
        return "Preparing the worker and checking dependencies."
    if elapsed == "queued":
        return "ComfyUI accepted the graph and is processing the photograph."
    if elapsed == "offsets":
        return "Standard maps complete. Measuring four depth offsets, extra windows and wider checks."
    if elapsed in ("pose", "normal", "pointmap"):
        return "Measuring " + {"pose":"the pose", "normal":"surface normals", "pointmap":"relative depth"}[elapsed] + "."
    return "In progress · " + (task["phase"] if task else "installing base weights")


def check_task(session, phase, job, inspected, confirm):
    """Reject stale or repeated clicks before any lease renewal or transfer."""
    if pending(session):
        raise ValueError("Collect the previous task first")
    plan = d.signed_plan(job)
    setup = d.read(session / "worker.json")
    if setup["state"] != "Ready":
        raise ValueError("Check setup first")
    if plan["files"] != setup["files"]:
        raise ValueError("The installed worker differs from the preview")
    path = d.folder(job)
    receipt = path / (phase + ".json")
    if receipt.exists() or (path / ("fields.json" if phase == "measure" else "receipt.json")).exists():
        raise ValueError("Already requested. Check progress or review the saved result.")
    if phase == "measure" and plan["study"]["view"] == "image":
        raise ValueError("Use a full body capture for maps")
    if phase == "render":
        if confirm != plan["graph"]:
            raise ValueError("Confirm the exact preview before sending these pictures")
        if plan != d.prepare(**plan["options"]):
            raise ValueError("The camera, references or prompt changed. Prepare again.")
    else:
        d.verified(job)
        if inspected != d.h3.digest(path / "image.png") or confirm != inspected:
            raise ValueError("Review this exact photograph before requesting its maps")
    return plan


def start_task(link, session, phase, plan, detail=False, offsets=False):
    if progress(link, session) != "Ready to render.":
        raise ValueError("Check setup first")
    job = plan["job"]
    path = d.folder(job)
    receipt = path / (phase + ".json")
    log = job + "-" + phase + ".log"
    link.call(guard(plan["files"]) + " && grep -qx READY setup.log && test ! -e " + log)
    started = time.monotonic()
    link.send([path / "plan.json"], job + ".json")
    hashes = {job + ".json": d.h3.digest(path / "plan.json")}
    if offsets:
        extra = d.offset_worker()
        link.send([d.h3.HERE / k for k in extra])
        hashes.update(extra)
    if phase == "render":
        link.call("test ! -e " + job)
        if plan["study"]["guides"]:
            link.send([path / "inputs" / k for k in plan["study"]["guides"]], "ComfyUI/input/")
        hashes.update({"ComfyUI/input/" + k: v for k, v in plan["inputs"].items()})
    else:
        # A previous pod may have shut down between colour and geometry.
        if d.read(path / "render.json")["session"] != session.name:
            link.call("mkdir -p " + job)
            link.send([path / k for k in ("receipt.json", "image.png")], job + "/")
        hashes.update({job + "/" + k: d.h3.digest(path / k) for k in ("receipt.json", "image.png")})
    link.call(guard(hashes))
    transfer = round(time.monotonic() - started, 3)
    # Re-check the live provider clock after large transfers. Mark before the only launch.
    control.verify(active=True, single="submit" if phase == "render" else None if offsets else "geometry")
    task = dict(job=job, phase=phase, session=session.name, when=control.now().isoformat(),
                detail=phase == "measure" and detail is True, uploadSeconds=transfer)
    if offsets:
        task["offsetWorker"] = extra
    d.put(receipt, d.encode(task))
    d.put(session / "pending.json", d.encode(task))
    step = "detail" if task["detail"] else phase
    command = f"h3_drive_offsets.py {job}" if offsets else f"h3_drive_worker.py {job} {step}"
    link.call(f"test ! -e {log} && (nohup env/bin/python -u {command} "
              f">{log} 2>&1 </dev/null &)")
    return "Submitted once. Use Check progress, then Collect."


def collect(link, session):
    task = pending(session)
    if not task:
        raise ValueError("Nothing pending. Review the saved results.")
    name = task["job"]
    path = d.folder(name)
    if d.read(path / (task["phase"] + ".json")) != task:
        raise ValueError("Mismatched pending receipts")
    maps = task["phase"] == "measure"
    windows = d.SAMPLES if "offsetWorker" in task else d.TILES
    files = (windows + d.MAPS if task.get("detail") else d.MAPS) if maps else d.RENDER
    if progress(link, session) != "Ready to collect.":
        raise ValueError("No complete return yet. Check progress.")
    with tempfile.TemporaryDirectory(dir=path) as temp:
        dest = Path(temp)
        started = time.monotonic()
        link.receive(name, files, dest)
        received = time.monotonic()
        if maps:
            for f in d.RENDER:
                (dest / f).hardlink_to(path / f)
        d.verified(name, maps=maps, received=dest)
        control.install_return(path, files, "maps" if maps else "fetch", name, dest)
    d.verified(name, maps=maps)
    # This local sidecar never enters the model graph or viewer manifest.
    times = dict(upload=task["uploadSeconds"], download=round(received-started, 3),
                 validation=round(time.monotonic()-received, 3))
    worker = d.read(session / "worker.json")
    if "setupSeconds" in worker:
        times["setup"] = worker["setupSeconds"]
    if maps:
        times.update(d.read(path / "fields.json")["seconds"])
        if "offsetWorker" in task:
            results = d.read(path / "samples.json")["items"]
            times["samples"] = round(sum(v["seconds"] for v in results.values()), 3)
        elif task["detail"]:
            times["windows"] = round(sum(d.read(path / "tiles.json")["seconds"].values()), 3)
    else:
        times["render"] = d.read(path / "receipt.json")["seconds"]
    d.put(path / (task["phase"] + "-timing.json"), d.encode(times), replace=True)
    (session / "pending.json").rename(session / (name + "-" + task["phase"] + ".done"))
    return "Maps verified and saved." if maps else "Photo and ComfyScript graph verified and saved."


def interrupt(link, session, confirm):
    task = pending(session)
    if not task or task["phase"] != "render" or confirm != task["job"]:
        raise ValueError("Select the active render first")
    # Only interrupt the exact running Comfy job. Never clear a shared queue.
    name = task["job"]
    link.call(f"""env/bin/python - <<'PY'
from pathlib import Path
import requests
pid = Path('{name}/prompt_id').read_text().strip()
url = 'http://127.0.0.1:8188'
jobs = requests.get(url+'/queue', timeout=10).json()['queue_running']
if len(jobs)!=1 or jobs[0][1]!=pid:
    raise RuntimeError('No matching active take')
requests.post(url+'/interrupt', json={{'prompt_id':pid}}, timeout=10).raise_for_status()
PY""")
    return "Interrupt sent. Check progress before discarding a partial return."


def dismiss(link, session, confirm):
    task = pending(session)
    if (not task or confirm != task["job"] or not progress(link, session).startswith("Failed ·")
            or d.read(d.folder(task["job"]) / (task["phase"] + ".json")) != task):
        raise ValueError("Only a confirmed failed task can be dismissed. Collect any finished work.")
    (session / "pending.json").rename(session / (task["job"] + "-" + task["phase"] + ".failed"))
    return "Failed attempt retained. Prepare a different take or delete the pod."


def run(action, *, minutes=120, session=None, ticket="", confirm="", job=None, inspected=None, discard=False, detail=False, offsets=False):
    if os.getenv("THRUM_OFFLINE") or action not in ONLINE:
        raise ValueError("Online pod actions are disabled")
    if type(offsets) is not bool or offsets and (action != "measure" or detail is not True):
        raise ValueError("Choose extra windows to include the four depth offsets")
    if action in ("offers", "rent"):
        return manual(action, minutes, ticket, confirm)
    if action in ("quote", "start"):
        return placement(action, ticket, confirm)
    path = current()
    if not path or path.name != session:
        raise ValueError("Refresh the local receipts before using this pod")
    if action in ("progress", "collect") and job is not None and (pending(path) or {}).get("job") != job:
        raise ValueError("The active job changed. Refresh saved takes before continuing.")
    if action == "delete":
        # A missing quote or retired GPU must never strand a paid rental.
        # current() already checked the immutable request and provider receipt.
        if (not (path / "pod.json").exists() or confirm != d.read(path / "pod.json")["name"]
                or ((path / "pending.json").exists() and discard is not True)):
            raise ValueError("Confirm the pod name and collect pending work or acknowledge its loss")
        h3_pod.terminate(path)
        return dict(message="Deletion verified. Saved photos and selections remain on this Mac.")
    with registered(path):
        if action == "recover":
            if (path / "pod.json").exists():
                raise ValueError("Use Check status for the registered pod")
            control.recover()
            return dict(message="Reconnected by exact request name.")
        if action in ("render", "measure"):
            plan = check_task(path, action, job, inspected, confirm)
            if action == "measure" and detail and plan["study"]["size"] != list(d.h3.SIZE):
                raise ValueError("Extra head, hand and foot windows require a Detail capture")
            if offsets and plan["study"]["view"] != "front":
                raise ValueError("Use four offsets only on the Detail front")
        if action == "install" and (path / "worker.json").exists():
            raise ValueError("Setup already requested. Check progress.")
        active = action in ("renew", "install", "render", "measure")
        endpoint = control.verify(active=active, renew=action == "renew",
                                  single=None if offsets else {"render": "submit", "measure": "geometry"}.get(action))
        if action in ("status", "renew"):
            return dict(message="Updated provider clock and spend.")
        link = Connection(endpoint, path)
        if action == "install":
            note = install(link, path)
        elif action in ("render", "measure"):
            note = start_task(link, path, action, plan, detail, offsets)
        elif action == "progress":
            note = progress(link, path)
        elif action == "interrupt":
            note = interrupt(link, path, confirm)
        elif action == "dismiss":
            note = dismiss(link, path, confirm)
        else:
            job = pending(path)["job"] if pending(path) else None
            note = collect(link, path)
        return dict(message=note, job=job)
