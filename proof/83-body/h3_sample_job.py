"""One set of offset and detail measurements from an already verified pod image."""
import argparse
import os
from pathlib import Path
import subprocess as sp
import tempfile

import h3_capture_samples as samples
from h3_source_fields import plan, verify_return, control, transport, HERE


LOCKS = {
    "h3_capture_samples.py":"f68515c3846a93fe59bdce30f88a2ccc449b209b8bf3c1c7d07320a93fcee73e",
    "h3_sensors.py":"54b566c015719c8c810ddc63f516c83ebd86e6f43597f6adb31139b59c74529c",
    "h3_front_sensor.py":"a391e3ef96a4f2f4dcce26dd23f9a074ef7c1a7a769f617b5e73dde690da6051",
    "h3_front_native.py":"4c444cf33af1be1b8798322d4add91ccb5fd355cd9c59dbcc6c549decd13de1d",
    "h3_native_windows.py":"8b130c260e12c637638fd02c42ae8a5cfd4b9abe04188b0cfa8fe542a23e19dd",
}


def run(action, inspected=None):
    job, record, pins, fields = plan("panel")
    maps = verify_return(record,fields)
    image = record["sha256"]
    out = fields.parent/"samples"
    with tempfile.TemporaryDirectory(dir=fields.parent) as tmp:
        base = Path(tmp)
        for k in ("image.png","fields.json","fields.npz"):
            os.link((fields.parent if k=="image.png" else fields)/k,base/k)
        spec = samples.plan(base,image,maps)
    if spec["code"]!=LOCKS or len(spec["jobs"])!=21 or job.NAME!="panel48":
        raise ValueError("Check worker or plan")
    if action=="plan":
        print(job.NAME,image,maps,"12 normals, 9 point maps, 0 renders, 0 retries")
        return
    if action=="check":
        print("Verified",samples.verify(out,spec))
        return
    if os.getenv("THRUM_OFFLINE") or action not in ("submit","logs","fetch"):
        raise ValueError("Only plan or check offline")
    if action=="submit" and inspected!=maps:
        raise ValueError("Enter verified observation digest")
    if action!="logs" and out.exists():
        raise FileExistsError(out)
    control.ROOT = control.TAKES["panel"]
    endpoint = control.verify(active=action=="submit")
    ssh,scp,host = transport(endpoint,control.ROOT)

    def call(command):
        sp.run([*ssh,"cd "+str(job.REMOTE)+" && "+command],check=True)

    if action=="logs":
        call("tail -c 700 samples.log")
    elif action=="submit":
        ready = "grep -qx FINISHED maps.log && test ! -e samples.log && test ! -e panel48/samples"
        call(ready)
        sp.run([*scp,*[HERE/k for k in LOCKS],host+":"+str(job.REMOTE)+"/"],check=True)
        checks = {**pins,**LOCKS,"panel48/fields.npz":maps,
                  "panel48/fields.json":samples.digest(fields/"fields.json")}
        guard = " && ".join(f'test "$(sha256sum {k} | cut -c1-64)" = {v}' for k,v in checks.items())
        call(ready+" && "+guard+" && (set -C && : >samples.log && "
             "(nohup env HF_HUB_OFFLINE=1 env/bin/python -u h3_capture_samples.py panel48 "
             +image+" "+maps+" >>samples.log 2>&1 </dev/null &))")
    else:
        call("grep -qx FINISHED samples.log")
        with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
            child = Path(tmp)/"samples"
            child.mkdir()
            paths = [host+":"+str(job.REMOTE/job.NAME/"samples"/f) for f in ("samples.json","samples.npz")]
            sp.run([*scp,*paths,str(child)],check=True)
            result = samples.verify(child,spec)
            child.rename(out)
            print("Verified",result)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("plan","check","submit","logs","fetch"))
    cli.add_argument("--inspected")
    args=cli.parse_args()
    run(args.action,args.inspected)
