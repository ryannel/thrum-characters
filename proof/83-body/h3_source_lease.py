"""Single-call studies, each bound to its own Canadian lease.

The first reused the measurement upload. The two wording tests use fresh
workers and only the identical original. The independent camera study
uses the signed sheet and one posed drawing, with no prior generations.
"""
import argparse
import os
from pathlib import Path
import subprocess as sp
import tempfile
import time

import h3_session as control
from h3 import digest, HERE
from h3_pod import transport
import h3_realism as first
import h3_realism_subtle as subtle
import h3_realism_plain as plain
import h3_rig_front as rig
from h3_framed import TAKES as FRAMED
from h3_exposure import TAKES as EXPOSURES
from h3_focus import TAKES as FOCUSED
from h3_studio_sent import TAKES as PHRASES
from h3_panel import TAKES as PANELS

THREE={**FOCUSED,**PHRASES,**PANELS}
TAKES={**FRAMED,**EXPOSURES,**THREE}

FILES=("h3.py","h3-models.json","h3-turn-models.json","h3_setup.py","h3_realism.py")
RETURN=("receipt.json","graph.json","image.png","face.png","preview.png")
LOCKS={"h3_setup.py":"dab15e674ac6be5c3bbbf58b23944b9f5258d7dcf37315ae56a0ca24926c4d2e",
       "h3_studio.py":"afc0572015e1abbafb5476a89b9f0f43405d58d065cff4fb79084c838647912e",
       "h3_panel.py":"ed50ade5343d717f59abe653e4b94a6f635bec5f36e3f2b614210414cec882cb",
       "orla-panel.json":"32454dd773500d75007a491c0830535055693b863ba141a941c64d9be49c2831",
       "h3_focus.py":"0a64e308fe422c9598141432f26521ae9dbd1c5f4743d2ccb906bfe64b3d4894",
       "h3_exposure.py":"3fc6ab77e7899cbea3617172298e588aada485495c8991552fd2410832ccd5f2",
       "h3_framed.py":"36e7c55454fd9412de19c5095cb565ef71e5b93a14866856ed631aba5ce32225",
       "h3_rig_front.py":"45f1ba900c91fc450ee654b9312d1ddfe97ae9eec1956669f2bd64d04baa310d",
       "h3_realism.py":"dbda551318514339776ad17ae7a3d51f140b47072dc451fd45b43d8b5af9c609",
       "h3_realism_subtle.py":"7a46a77a70be165534201417cae7430944a42d63c6665fcaad558782fcc501c0",
       "h3_realism_plain.py":"91a27cd6bec4607785fff871c559136a344f67c29f25e4e3f5207158abac2c97"}
WORKERS={first:(control.RESPONSE,FILES),
         subtle:(control.SOURCE_STUDY,(*FILES,"h3_realism_subtle.py")),
         plain:(control.PLAIN_STUDY,(*FILES,"h3_realism_subtle.py","h3_realism_plain.py")),
         rig:(control.RIG_STUDY,(*FILES,"h3_rig_front.py")),
         **{worker:(control.TAKES[name],(*FILES,"h3_framed.py")) for name,worker in FRAMED.items()},
         **{worker:(control.TAKES[name],(*FILES,"h3_framed.py","h3_exposure.py"))
            for name,worker in EXPOSURES.items()},
         **{worker:(control.TAKES[name],(*FILES,"h3_framed.py","h3_exposure.py","h3_focus.py"))
            for name,worker in FOCUSED.items()},
         **{worker:(control.TAKES[name],(*FILES,"h3_framed.py","h3_exposure.py","h3_focus.py","h3_studio.py"))
            for name,worker in PHRASES.items()},
         **{worker:(control.TAKES[name],(*FILES,"h3_framed.py","h3_exposure.py","h3_focus.py",
                                         "orla-panel.json","h3_panel.py"))
            for name,worker in PANELS.items()}}
SIGNED=(rig,*TAKES.values())


def worker_file(k):
    # Keep a byte-identical archive while the user edits a working draft.
    return HERE/("h3_studio_sent.py" if k=="h3_studio.py" else k)


def verify(job):
    if job not in WORKERS:
        raise ValueError("Unknown source job")
    receipt=job.plan()
    receipt["files"]["h3_setup.py"]=digest(HERE/"h3_setup.py")
    files=WORKERS[job][1]
    source=rig.h3.DESIGN if job in SIGNED else first.SOURCE
    if (receipt["job"]!=job.NAME or receipt["graph"]!=job.GRAPH or
            receipt["calls"]!=1 or receipt["retries"]!=0 or
            receipt["study"]["anchor"]!=source or receipt["study"]["guides"]!=list(job.GUIDES)
            or job in SIGNED and receipt.get("inputs")!=job.INPUTS
            or set(receipt["files"])!=set(files)
            or any(receipt["files"][k]!=LOCKS.get(k,first.LOCKS.get(k)) or
                   digest(worker_file(k))!=receipt["files"][k] for k in files)):
        raise ValueError("Check planned source graph")
    return receipt


def run(action,job):
    original=job is first
    if (action not in ("setup","logs","submit","fetch") or os.getenv("THRUM_OFFLINE")
            or job not in WORKERS or control.ROOT!=WORKERS[job][0]):
        raise ValueError("Use the designated source lease")
    root,worker_files=WORKERS[job]
    output=job.HOME/job.NAME
    if action!="logs":
        receipt=verify(job)
        if output.exists():
            raise FileExistsError("Verify the existing study instead")
    active=action in ("setup","submit")
    endpoint=control.verify(active=active)
    if action=="setup":
        for _ in range(24):
            if endpoint:
                break
            time.sleep(10)
            endpoint=control.verify(active=True)
    ssh,scp,host=transport(endpoint,root)
    def call(command):
        sp.run([*ssh,"cd "+str(job.REMOTE)+" && "+command],check=True)
    def photo(path):
        return f'test "$(sha256sum {path} | cut -c1-64)" = {first.SOURCE}'
    if active:
        files=list(receipt["files"])
        guard=" && ".join(f'test "$(sha256sum {k} | cut -c1-64)" = {v}' for k,v in receipt["files"].items())
    if action=="setup":
        sp.run([*ssh,"mkdir -p "+str(job.REMOTE)],check=True)
        call("df -h . && test $(df -Pk . | tail -1 | awk '{print $4}') -gt 66560000 && "
             "test ! -f setup.log && test ! -f run.log"+
             (" && "+photo("/root/response/image.png") if original else ""))
        with tempfile.TemporaryDirectory() as tmp:
            for f in files:
                (Path(tmp)/f).write_bytes(worker_file(f).read_bytes())
            sp.run([*scp,*[Path(tmp)/f for f in files],host+":"+str(job.REMOTE)+"/"],check=True)
        call(guard+" && test ! -f setup.log && python -m venv --system-site-packages --without-pip env && "
             "(nohup env/bin/python -u h3_setup.py turn >setup.log 2>&1 </dev/null &)")
    elif action=="logs":
        call("df -h . | tail -1; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv; "
             "du -sh ComfyUI/models/* 2>/dev/null | grep -E 'diffusion_models|text_encoders|/vae$'; "
             "for f in setup.log comfy.log run.log; do if test -f $f; then "
             "echo ==== $f; tail -c 720 $f | tr '\\r' '\\n' | tail -10; fi; done")
    elif action=="submit":
        before=guard+" && grep -qx READY setup.log && test ! -e run.log && test ! -e "+job.NAME
        target="ComfyUI/input/blend48.png"
        pins=photo(target)
        if job in SIGNED:
            call(before+" && test -d ComfyUI/input")
            targets=job.inputs()
            if ([k.name for k in targets]!=list(job.GUIDES)
                    or {k.name:digest(k) for k in targets}!=job.INPUTS
                    or len(targets)!=(3 if job in THREE.values() else 2)):
                raise ValueError("Check rig and signed reference")
            sp.run([*scp,*targets,host+":"+str(job.REMOTE/"ComfyUI/input")+"/"],check=True)
            pins=" && ".join(f'test "$(sha256sum ComfyUI/input/{k} | cut -c1-64)" = {v}'
                             for k,v in job.INPUTS.items())
        elif original:
            call(before+" && grep -qx FINISHED /root/response/run.log && "
                 +photo("/root/response/image.png")+" && cp -n /root/response/image.png "+target)
        else:
            call(before+" && test -d ComfyUI/input")
            sp.run([*scp,first.ORIGINAL/"image.png",host+":"+str(job.REMOTE/target)],check=True)
        script=worker_files[-1]
        if job in TAKES.values():
            script+=" "+next(name for name,worker in TAKES.items() if worker==job)
        call(before+" && "+pins+
             " && (set -C && : >run.log && (nohup env/bin/python -u "+script+
             " --render >>run.log 2>&1 </dev/null &))")
    else:
        call("grep -qx FINISHED run.log")
        job.HOME.mkdir(mode=0o700,parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=job.HOME) as tmp:
            dst=Path(tmp)/job.NAME
            dst.mkdir()
            wanted=RETURN[:3] if job in SIGNED else RETURN
            paths=[host+":"+str(job.REMOTE/job.NAME/k) for k in wanted]
            sp.run([*scp,*paths,str(dst)],check=True)
            sp.run([*scp,host+":"+str(job.REMOTE/"versions.txt"),str(dst)],check=True)
            record=job.check(dst)
            dst.rename(output)
            print("Verified",job.NAME,record["seconds"],record["sha256"])


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("plan","setup","logs","submit","fetch"))
    variant=cli.add_mutually_exclusive_group()
    variant.add_argument("--subtle",action="store_true",help="Use the second, separated comparison")
    variant.add_argument("--plain",action="store_true",help="Test one sentence deletion")
    variant.add_argument("--rig",action="store_true",help="Signed design in a rigged pose")
    variant.add_argument("--take",choices=TAKES,help="Signed design first, then a sparse pose")
    args=cli.parse_args()
    job=TAKES[args.take] if args.take else rig if args.rig else plain if args.plain else subtle if args.subtle else first
    if args.action=="plan":
        print(verify(job))
    else:
        control.ROOT=WORKERS[job][0]
        run(args.action,job)
