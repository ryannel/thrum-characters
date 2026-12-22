"""Run one map study on a verified existing front. No rendering, image upload or rental."""
import argparse
import os
from pathlib import Path
import subprocess as sp
import tempfile

import h3_session as control
from h3 import digest, HERE
from h3_source_lease import TAKES as COLD, verify
from h3_warm import TAKES as WARM, verified
from h3_pod import transport
from h3_field_return import verify_return, PACKAGES

TAKES = {**COLD, **WARM}
CODE = {
    "h3_fields.py":"5a946f09ccd17d49248b5e6e3303b075cee2d58dd703c88fe9ced6e824a2537f",
    "h3_colour.py":"ea7b2f17634a02bb557b1e4ee5b26142b1d4e51b39407ae4ddd82a2900014879",
}


def plan(name):
    job = TAKES[name]
    if name in WARM:
        _, files, _ = verified(name)
    else:
        files = verify(job)["files"]
    home = job.HOME / job.NAME
    receipt = job.check(home)
    if (receipt["study"]["view"] != "front" or receipt["variant"] != job.NAME
            or not set(PACKAGES).issubset((home / "versions.txt").read_text().splitlines())
            or any(digest(HERE / f) != sha for f, sha in CODE.items())):
        raise ValueError("Check front, worker scripts and predictor versions")
    pins = {k:files[k] for k in ("h3.py", "h3-turn-models.json", "h3-models.json", "h3_setup.py")}
    pins.update({**CODE, job.NAME+"/image.png":receipt["sha256"],
                 job.NAME+"/receipt.json":digest(home/"receipt.json"),
                 "versions.txt":digest(home/"versions.txt")})
    return job, receipt, pins, home/"observations"


def run(action, name, inspected=None):
    job, record, pins, dest = plan(name)
    if action == "plan":
        print(job.NAME, record["sha256"], "1 pose, 3 normals, 3 pointmaps, 0 renders, 0 retries")
        return
    if action == "check":
        print("Checked", verify_return(record, dest))
        return
    if os.getenv("THRUM_OFFLINE") or action not in ("submit", "logs", "fetch"):
        raise ValueError("Use plan or check offline")
    if action == "submit" and inspected != record["sha256"]:
        raise ValueError("Supply the inspected covered photograph digest")
    if action != "logs" and dest.exists():
        raise FileExistsError("Use the existing maps")
    control.ROOT = control.TAKES["studio" if name in WARM else name]
    log, runlog = (name+"-maps.log",name+".log") if name in WARM else ("maps.log","run.log")
    endpoint = control.verify(active=action=="submit")
    ssh, scp, host = transport(endpoint, control.ROOT)

    def call(command):
        sp.run([*ssh,"cd "+str(job.REMOTE)+" && "+command],check=True)

    if action == "logs":
        call("tail -c 900 "+log)
    elif action == "submit":
        ready = ("grep -qx FINISHED "+runlog+" && test ! -e "+log+" && test ! -e "+
                 job.NAME+"/fields.json && test ! -e "+job.NAME+"/fields.npz")
        call(ready)
        if name not in WARM:
            sp.run([*scp,*[HERE/f for f in CODE],host+":"+str(job.REMOTE)+"/"],check=True)
        guard = " && ".join(f'test "$(sha256sum {k} | cut -c1-64)" = {v}' for k,v in pins.items())
        call(ready+" && "+guard+" && (set -C && : >"+log+" && "
             "(nohup sh -c 'env/bin/python -u h3_setup.py fields && "
             "env/bin/python -u h3_fields.py "+job.NAME+"' >>"+log+" 2>&1 </dev/null &))")
    else:
        call("grep -qx FINISHED "+log)
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            child = Path(tmp)/"observations"
            child.mkdir()
            paths = [host+":"+str(job.REMOTE/job.NAME/file) for file in ("fields.json", "fields.npz")]
            sp.run([*scp,*paths,str(child)],check=True)
            result = verify_return(record, child)
            child.rename(dest)
            print("Verified", result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("plan", "submit", "logs", "fetch", "check"))
    cli.add_argument("--take",choices=TAKES,required=True)
    cli.add_argument("--inspected",help="SHA-256 of the visually inspected covered exposure")
    args = cli.parse_args()
    run(args.action, args.take, args.inspected)
