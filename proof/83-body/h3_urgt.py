"""Bounded one-photo RunPod comparison. The only image is the covered Orla control."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess as sp
import tempfile

import h3_session as control
from h3_pod import transport, terminate
import h3_urgt_setup as setup
from h3_urgt_setup import sha, HERE
from pod_spend import estimate, display

SOURCE = control.CACHE.parent / "realism/feather48/image.png"
IMAGE = "cab98380570fc4e2b96a481164346e77a50deb68ae6db98db2aec7c31c751e45"
HOME = control.CACHE.parent / "geometry"
POD = control.URGT
JOBS = ("standard", "dense", "repeat")
SCRIPT = "h3_urgt_worker.py"
BOOT = "h3_urgt_setup.py"
REMOTE = "/root/orla"
RUNTIME = ("torch==2.16.0","torchvision==0.29.2","triton==3.9.0")


def plan(job):
    if (SOURCE.is_symlink() or sha(SOURCE) != IMAGE or control.read(SOURCE.parent/"receipt.json")["sha256"] != IMAGE
            or control.read(HERE/"feather-evidence.json")["photo"] != IMAGE or job not in JOBS):
        raise ValueError("Restore the covered Revised front")
    return dict(job=job, sha256=IMAGE, size=[5632,8448], models={k:v[1] for k,v in setup.LOCK.items()},
                revision=setup.REVISION, setup=sha(HERE/BOOT), code=sha(HERE/SCRIPT),
                outputs=["depth.npy","normal.npy"], retries=0)


def verify(path, recipe):
    from h3_urgt_worker import verify as check
    installed = {v.lower().replace("_","-") for v in (path/"versions.txt").read_text().splitlines()}
    if not installed.issuperset(v.lower().replace("_","-") for v in (*setup.PIP,*RUNTIME)):
        raise ValueError("Check the GPU inference environment")
    return check(path, recipe)


def remote(action, name):
    task = "setup" if name is None else name
    endpoint = control.verify(active=action in ("setup", "run"), single="geometry" if action=="run" else "submit")
    if action == "setup":
        from time import sleep
        for _ in range(12):
            if endpoint:
                break
            sleep(6)
            endpoint = control.verify(active=True, single="submit")
    ssh, scp, host = transport(endpoint, POD)
    def call(command, **kw):
        return sp.run(ssh + ["cd " + REMOTE + " && " + command], check=True, timeout=100, **kw)
    def send(inputs):
        sp.run(scp + list(inputs) + [host + ":" + REMOTE + "/"], check=True, timeout=180)
    def guard(k, v):
        return f'test "$(sha256sum {k} | cut -c1-64)" = {v}'
    if action == "setup":
        sp.run(ssh + ["mkdir -p " + REMOTE], check=True, timeout=70)
        call("df -h . && test $(df -Pk . | tail -1 | awk '{print $4}') -gt 30000000 && test ! -f setup.log")
        with tempfile.TemporaryDirectory() as tmp:
            versions=Path(tmp)/"urgt-runtime.txt"
            versions.write_text("\n".join(RUNTIME)+"\n")
            send([HERE/BOOT,versions])
            lock=guard(versions.name,sha(versions))
        call(guard(BOOT, sha(HERE/BOOT)) + " && " + lock + " && test ! -e setup.log && "
             "python -m venv --system-site-packages --without-pip env && "
             "(nohup env PIP_CONSTRAINT=/root/orla/urgt-runtime.txt env/bin/python -u h3_urgt_setup.py "
             ">setup.log 2>&1 </dev/null &)")
    elif action == "logs":
        call("nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv && "
             "du -sh *.pth* *.npy */*.npy 2>/dev/null || true; "
             "stat --format='%n %s %y' *.part 2>/dev/null || true; "
             "ps -o comm,stat,etimes -C curl -C python -C pip || true; "
             "tail -c 1790 " + task + ".log | tail -19")
    elif action == "run":
        recipe = plan(name)
        call("grep -qx READY setup.log && test ! -e " + name + ".log && test ! -d " + name +
             " && " + guard(BOOT, recipe["setup"]))
        if name == "standard" and call("if test -f image.png; then echo present; fi", capture_output=True).stdout.strip()!=b"present":
            send([SOURCE])
        call(guard("image.png", IMAGE))
        path = POD / (name + ".json")
        if path.exists():
            raise ValueError("Already requested. Check receipt and progress")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            version = name + "_worker.py"
            (root/version).write_bytes((HERE/SCRIPT).read_bytes())
            control.write(root/path.name, recipe)
            send([root/version, root/path.name])
            call(guard(version, recipe["code"]) + " && " + guard(path.name,sha(root/path.name)))
            control.verify(active=True, single="geometry")
            with path.open("x") as f:
                json.dump(recipe, f, sort_keys=True, indent=2)
            call("test ! -e " + name + ".log && (nohup env HF_HUB_OFFLINE=1 TORCH_FORCE_WEIGHTS_ONLY_LOAD=1 "
                 "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True env/bin/python -u " + version + " " + name +
                 " >" + name + ".log 2>&1 </dev/null &)")
    elif action == "priors":
        priors = control.read(HOME/"standard/receipt.json")["priors"]
        if set(priors)!={"depth_prior.npy","normal_prior.npy"}:
            raise ValueError("Check prior names")
        dest = HOME/"priors"
        dest.mkdir(mode=0o700,parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dest) as tmp:
            sp.run(scp + [host + ":" + REMOTE + "/" + key for key in priors] + [tmp],check=True,timeout=240)
            for key,expected in priors.items():
                if sha(Path(tmp)/key)!=expected:
                    raise ValueError("Changed prior " + key)
                if not (dest/key).exists():
                    (dest/key).hardlink_to(Path(tmp)/key)
                if sha(dest/key)!=expected:
                    raise ValueError("Wrong saved prior " + key)
        print("Verified both saved priors")
    elif action == "fetch":
        recipe = control.read(POD / (name + ".json"))
        if recipe!=plan(name):
            raise ValueError("Check the registered image, worker and requested outputs")
        call("grep -qx FINISHED " + name + ".log && grep -Fq 'All keys matched successfully' " + name + ".log")
        dest = HOME / name
        dest.mkdir(parents=True, mode=0o700, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dest) as tmp:
            path = Path(tmp)
            names = ["receipt.json", *recipe["outputs"]]
            logs = [name+".log"] + (["standard.log"] if name=="repeat" else [])
            sp.run(scp + [host + ":" + REMOTE + "/" + name + "/" + file for file in names] +
                   [host + ":" + REMOTE + "/" + file for file in ("versions.txt","setup.json",*logs)] +
                   [tmp], check=True, timeout=720)
            verify(path, recipe)
            for file in [*recipe["outputs"], "versions.txt", "setup.json", *logs, "receipt.json"]:
                if (dest/file).exists():
                    if sha(dest/file) != sha(path/file):
                        raise ValueError("Check existing " + file)
                else:
                    (dest/file).hardlink_to(path/file)
        print("Verified", name, sha(dest/"receipt.json"))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("plan","quote","create","recover","status","renew","setup","logs","run","fetch","priors","check","terminate"))
    cli.add_argument("job", nargs="?", choices=JOBS)
    cli.add_argument("--h100", action="store_true", help="Montréal H100 under a shorter 20 min stop")
    args = cli.parse_args()
    action, job = args.action, args.job
    if action == "plan":
        print(plan(job or "standard"))
        return
    if action == "check":
        print(verify(HOME/(job or "standard"), plan(job or "standard")))
        return
    if os.getenv("THRUM_OFFLINE"):
        raise ValueError("Offline. Use plan or check")
    control.ROOT = POD
    requested = POD / "requested.json"
    if requested.exists():
        control.GPU = control.read(requested)["gpu"]
    elif args.h100:
        control.GPU = "NVIDIA H100 80GB HBM3"
    if control.GPU == "NVIDIA H100 80GB HBM3":
        control.LIMIT = 4.39
    elif control.GPU != "NVIDIA A40":
        raise ValueError("Check URGT GPU")
    POD.mkdir(mode=0o700, parents=True, exist_ok=True)
    # A verified fetch may take longer than the next inference. Keep mutations
    # serialized while allowing read-only inspection and one fetch per job.
    file = f"{action}-{job or 'setup'}.lock" if action in ("logs","fetch") else "controller.lock"
    with (POD/file).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if action == "create":
            control.create(max_rate=control.LIMIT)
        elif action in ("quote","recover"):
            getattr(control,action)()
        elif action == "terminate":
            terminate(POD)
        elif action == "status":
            control.verify()
        elif action == "renew":
            control.verify(active=True,renew=True)
        else:
            if action in ("run","fetch") and not job:
                raise ValueError("Specify an exact run")
            remote(action,job)
        data = estimate()
        if data["pods"] and data["pods"][-1]["session"] == POD.name:
            print("This session", data["pods"][-1]["estimate"], "USD through check")
        print(data["estimateUSD"], "USD total of", data["capUSD"], "· through stops", data["throughStopsUSD"])


if __name__ == "__main__":
    main()
