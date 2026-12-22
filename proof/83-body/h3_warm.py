"""Submit a registered direct edit once on the associated active lease. Never start a pod."""
import argparse
import os
from pathlib import Path
import subprocess as sp
import tempfile
from h3_source_lease import TAKES as FIRST, verify, control, transport, digest, HERE
from h3_revision import DRAFT, frozen, preview
from h3_head_input import JOB as HEAD

CODE="8cb2a180fe1be10293a6f947334072d17a5b6ce7df2456e402f0d49b6a1b7c2d"
PINS={"feather":"9d227b79dc6d40ef0d6b48d182664b37ca57d9a60cba6b848c7600be78412c42"}
CONTROL=FIRST["studio"]
TAKES={key:frozen(HERE/("orla-"+key+".json")) for key in PINS}
TAKES["flush"]=HEAD
OWNERS={"feather":"studio","flush":"panel"}
HEAD_FILES={"h3_head_input.py":"5f38ccc5eaf53961155f02965ce281ef89abf6ecefe14ce27b17d582369272ba",
            "orla-flush.json":"460097f41e0ea8538dcc8d27e7ba274f86c0d18caa4c6ecc2cc287be61370fcd"}


def verified(key):
    job=TAKES[key]
    if job is HEAD:
        parent=FIRST[OWNERS[key]]
        base=verify(parent)
        spec=job.plan()
        if (spec["calls"]!=1 or spec["retries"]!=0 or job.NAME!=key+"48"
                or job.inputs()[:2]!=parent.inputs()[:2]
                or {**base["files"],**HEAD_FILES}!={**spec["files"],"h3_setup.py":base["files"]["h3_setup.py"]}):
            raise ValueError("Check body, pose, head and registered code")
        pins={**base["files"],**HEAD_FILES,**{"ComfyUI/input/"+k:v for k,v in job.INPUTS.items()}}
        return job,pins,HEAD_FILES
    base=verify(CONTROL)
    spec=job.plan()
    if (job.INPUTS!=CONTROL.INPUTS or job.NAME!=key+"48" or
            dict(job.specification(),prompt=CONTROL.PROMPT)!=CONTROL.specification() or
            spec["calls"]!=1 or spec["retries"]!=0 or
            any(base["files"].get(k)!=v for k,v in spec["files"].items())):
        raise ValueError("Check three inputs, model settings and one-call plan")
    extra={"h3_revision.py":CODE,"orla-"+key+".json":PINS[key]}
    if any(digest(HERE/k)!=v for k,v in extra.items()):
        raise ValueError("Changed revision")
    pins={**spec["files"],"h3_setup.py":base["files"]["h3_setup.py"],**extra}
    pins.update({"ComfyUI/input/"+k:v for k,v in job.INPUTS.items()})
    return job,pins,extra


def run(key,action,draft=DRAFT):
    if action not in ("plan","submit","logs","fetch"):
        raise ValueError("Unknown request")
    job,pins,extra=verified(key)
    output=job.HOME/job.NAME
    if action in ("plan","submit"):
        if job is not HEAD and preview(draft,key)!=control.read(HERE/("orla-"+key+".json")):
            raise ValueError("Draft changed. Compare with the frozen prompt before submission")
        if output.exists():
            raise FileExistsError("Already retrieved")
        if action=="plan":
            print(job.PROMPT)
            print(job.GRAPH,"1 image, no retries",job.INPUTS)
            return
    if os.getenv("THRUM_OFFLINE"):
        raise RuntimeError("Offline. Use plan or check.")
    control.ROOT=control.TAKES[OWNERS[key]]
    ssh,scp,host=transport(control.verify(active=action=="submit"),control.ROOT)
    def call(command):
        sp.run([*ssh,"cd "+str(job.REMOTE)+" && "+command],check=True)
    log=key+".log"
    if action=="logs":
        call("tail -c 460 comfy.log; tail -c 360 "+log)
    elif action=="submit":
        ready=("grep -qx FINISHED run.log && grep -qx FINISHED maps.log && test ! -e "+
               log+" && test ! -e "+job.NAME)
        call(ready)
        command="h3_revision.py "+key
        if job is HEAD:
            path=job.inputs()[2]
            command="h3_head_input.py"
            call("test ! -e ComfyUI/input/head.png || test \"$(sha256sum ComfyUI/input/head.png | cut -c1-64)\" = "+job.INPUTS["head.png"])
            sp.run([*scp,path,host+":"+str(job.REMOTE/"ComfyUI/input")+"/"],check=True)
        sp.run([*scp,*[HERE/f for f in extra],host+":"+str(job.REMOTE)+"/"],check=True)
        guard=" && ".join(f'test "$(sha256sum {k} | cut -c1-64)" = {v}' for k,v in pins.items())
        call(ready+" && "+guard+" && (set -C && : >"+log+
             " && (nohup env/bin/python -u "+command+" --render >>"+log+" 2>&1 </dev/null &))")
    else:
        call("grep -qx FINISHED "+log)
        with tempfile.TemporaryDirectory(dir=job.HOME) as tmp:
            dst=Path(tmp)/job.NAME
            dst.mkdir()
            paths=[host+":"+str(job.REMOTE/job.NAME/file) for file in ("receipt.json","graph.json","image.png")]
            sp.run([*scp,*paths,host+":"+str(job.REMOTE/"versions.txt"),str(dst)],check=True)
            record=job.check(dst)
            if output.exists():
                raise FileExistsError("Preserve the previous return")
            dst.rename(output)
            print("Verified",job.NAME,record["seconds"],record["sha256"])


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("key",choices=TAKES)
    cli.add_argument("action",choices=("plan","submit","logs","fetch"))
    cli.add_argument("--draft",type=Path,default=DRAFT)
    args=cli.parse_args()
    run(args.key,args.action,args.draft)
