"""Bounded same-photo measurement session. No image generator or second input."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess as sp
import tempfile
import time

import h3_session as control
from h3_pod import transport, terminate
from h3_tile_plan import PHOTO, FIELDS, MODELS, SIZE, windows, offsets
from h3_tile_worker import sha, read, verify, schedule, TASKS
from pod_spend import estimate

POD = control.MOSAIC
BASE = control.ART/"feather48"
DEST = BASE/"mosaic"
CODE = ("h3_tile_plan.py","h3_tile_worker.py")
HERE = control.HERE
REMOTE = "/root/orla"


def plan():
    import numpy as np
    from h3_sensors import boxes
    from h3_capture_samples import SLOTS
    if (BASE.is_symlink() or (BASE/"image.png").is_symlink() or sha(BASE/"image.png")!=PHOTO or
            read(BASE/"receipt.json")["sha256"]!=PHOTO or read(HERE/"feather-evidence.json")["photo"]!=PHOTO or
            sha(BASE/"fields.npz")!=FIELDS or sha(HERE/"h3-turn-models.json")!=MODELS):
        raise ValueError("Restore the one covered Revised photograph")
    with np.load(BASE/"fields.npz",allow_pickle=False) as data:
        pose = data["pose"]
    crops = boxes(SIZE,pose)
    base = {name:crops[key] for name,key in zip(("head","hand0","hand1","foot0","foot1"),SLOTS,strict=True)}
    models = read(HERE/"h3-turn-models.json")
    return dict(image=PHOTO,fields=FIELDS,retries=0,sourceModels=MODELS,
                models={k:models[k] for k in TASKS},code={k:sha(HERE/k) for k in CODE},windows=windows(pose,base))


def describe(spec):
    runs = {t:sum(len(offsets(t,row)) for _,row,_ in schedule(spec,t)) for t in TASKS}
    print(len(spec["windows"]),"windows",runs,"on",spec["image"],"0 retries")
    if runs!={"normal":50,"pointmap":192}:
        raise ValueError("Re-estimate changed schedule")


def remote(action,task=None):
    endpoint = control.verify(active=action in ("setup","run"))
    if action=="setup":
        for _ in range(20):
            if endpoint:
                break
            time.sleep(6)
            endpoint = control.verify(active=True)
    ssh,scp,host = transport(endpoint,POD)

    def call(command):
        sp.run([*ssh,"cd "+REMOTE+" && "+command],check=True,timeout=120)
    def send(files):
        sp.run([*scp,*files,host+":"+REMOTE+"/"],check=True,timeout=300)
    def guard(k,v):
        return f'test "$(sha256sum {k} | cut -c1-64)" = {v}'
    if action=="logs":
        call("nvidia-smi --query-gpu=name,utilization.gpu,memory.used --format=csv; "
             "du -sh weights/* 2>/dev/null; tail -c 460 setup.log; "
             "if test -f run.log; then tail -c 680 run.log; fi")
        return
    spec = plan()
    describe(spec)
    if action=="setup":
        sp.run([*ssh,"mkdir -p "+REMOTE],check=True,timeout=90)
        call("test ! -e setup.log && test $(df -Pk . | tail -1 | awk '{print $4}') -gt 55000000")
        with tempfile.TemporaryDirectory() as tmp:
            models = Path(tmp)/"models.json"
            control.write(models,spec["models"])
            send([*(HERE/f for f in CODE),models])
            checks = dict(spec["code"],**{"models.json":sha(models)})
            call(" && ".join(guard(k,h) for k,h in checks.items())+
                 " && test ! -e setup.log && python -m venv --system-site-packages --without-pip env && "
                 "(set -C && : >setup.log && (nohup env/bin/python -u h3_tile_worker.py setup >>setup.log 2>&1 </dev/null &))")
    elif action=="run":
        if DEST.exists() or (POD/"plan.json").exists():
            raise FileExistsError("Use the existing measurements or inspect the current lease")
        status = control.read(POD/"billing.json")
        if (control.datetime.fromisoformat(status["stopAt"])-control.now()).total_seconds()<3000:
            raise RuntimeError("Reserve time for the single queue and retrieval")
        call("grep -qx READY setup.log && test ! -e run.log")
        with (POD/"plan.json").open("x") as f:
            json.dump(spec,f,sort_keys=True,indent=2)
        send([BASE/"image.png",POD/"plan.json"])
        call(guard("image.png",PHOTO)+" && "+guard("plan.json",sha(POD/"plan.json"))+
             " && test ! -e run.log && (set -C && : >run.log && (nohup env HF_HUB_OFFLINE=1 "
             "env/bin/python -u h3_tile_worker.py run >>run.log 2>&1 </dev/null &))")
    elif action=="fetch":
        if task not in TASKS or read(POD/"plan.json")!=spec:
            raise ValueError("Check submitted observation")
        call("grep -qx 'VERIFIED "+task+"' run.log")
        DEST.mkdir(exist_ok=True)
        if (DEST/task).exists():
            raise FileExistsError("Use the saved result")
        with tempfile.TemporaryDirectory(dir=DEST) as tmp:
            sp.run([*scp,"-r",host+":"+REMOTE+"/"+task,tmp],check=True,timeout=1800)
            home = Path(tmp)/task
            result = verify(home,spec,task)
            home.rename(DEST/task)
            print("Verified",task,len(result["items"]))
    else:
        raise ValueError("Unknown action")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("plan","quote","create","recover","status","renew","setup","logs","run","fetch","check","terminate"))
    cli.add_argument("task",nargs="?",choices=TASKS)
    args = cli.parse_args()
    action,task = args.action,args.task
    if task and action not in ("fetch","check") or action=="fetch" and not task:
        cli.error("Use a named task for fetch or optionally for check")
    if action in ("plan","check"):
        spec = plan()
        describe(spec)
        if action=="check":
            for t in (task,) if task else TASKS:
                rec = verify(DEST/t,spec,t)
                print("Verified",t,len(rec["items"]),sha(DEST/t/"measurements.json"))
        return
    if os.getenv("THRUM_OFFLINE"):
        raise ValueError("Use plan or check offline")
    control.ROOT = POD
    POD.mkdir(mode=0o700,parents=True,exist_ok=True)
    key = "read" if action=="logs" else "transfer-"+task if action=="fetch" else "control"
    with (POD/(key+".lock")).open("a") as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if action=="create":
            describe(plan())
            if DEST.exists():
                raise FileExistsError("Check the existing measurement return")
            control.create(max_rate=control.LIMIT)
        elif action=="quote":
            control.quote()
        elif action=="recover":
            control.recover()
        elif action=="terminate":
            terminate(POD)
        elif action in ("status","renew"):
            control.verify(active=action=="renew",renew=action=="renew")
        else:
            remote(action,task)
        data = estimate()
        print(data["estimateUSD"],"USD estimated of",data["capUSD"],"· through stops",data["throughStopsUSD"])


if __name__=="__main__":
    main()
