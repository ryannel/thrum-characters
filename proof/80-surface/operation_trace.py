"""Track a reported location *inside* the ordinary, unmodified surface fit.

This is a measurement-only hook. The tracer receives each surface when the
solver records an operation. It never writes to the model or the observations.
Compare the last row with the saved GLB to verify the replay.
"""

from argparse import ArgumentParser
import csv
from pathlib import Path
import os
import sys
import cv2
import numpy as np
from assessment import read, sha, name, require, CACHE_ROOT, ROOT
from surface_support import sensor
from track_patch import observe, normals, read_glb


def replay(record, tag, views, out, *, radius=.30, seed=137, snapshot=None):
    person = name(record["case"])
    root = CACHE_ROOT / "sheets" / person / f"{seed}-clean"
    os.environ["THRUM_MERGE_CACHE"] = str(root)
    os.environ["THRUM_MERGE_REPORT"] = str(root / "verified")
    from run_pair import CACHE, inputs
    from shape_check import plates, with_tone
    from clay.sculpt import reconstruct
    from material_sculpt import seed as build_support, apply
    from finish import close

    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    require(CACHE == root, "Stale cache")
    s = inputs(person)
    folder = root / name(tag) / "sculpt"
    stamp, card = (read(folder / f) for f in ("complete.json", "card.json"))
    require(record["export"] == card["key"] and record["file"] == sha(folder/"head.glb"),
            "Wrong export")
    require(record["calibration"] == sha(root/(stamp["calibration"]+"-calibration.json")),
            "Changed calibration")
    recipe = stamp["recipe"]
    spec = recipe["refinement"]
    span = s.fixture.span
    images = with_tone(s, plates(s, stamp["calibration"]))
    require(all(e.camera.record()==card['cameras'][e.name] for e in images),
            "Camera changes in replay")
    point = np.asarray(record["point"])
    seen = {k:sensor(root, person, card, k, folder) for k in views}
    step = 0
    writer = None

    def inspect(label, v, t):
        nonlocal writer, step
        n = normals(v, t)
        summary=[]
        for k, (cam, _, vd, vn, z, rgb, _) in seen.items():
            a = observe(v,t,n,cam,vd,vn,z,rgb,cam.project(point)[:2],round(span*cam.scale*radius))
            row=dict(case=person, export=card['key'], operation=step, label=label, view=k, vertices=len(v), **a)
            if writer is None:
                writer = csv.DictWriter(out,fieldnames=row.keys())
                writer.writeheader()
            writer.writerow(row)
            summary.append(f"{k} {a['above30']} {a['p95Angle']:.1f}")
        print("Observed",step,label,*summary,flush=True)
        out.flush()
        step+=1

    def enter(frame, event, arg):
        if event!="call" or frame.f_code not in (reconstruct.__code__,apply.__code__):
            return None
        index=0
        def step_trace(f,event,arg):
            nonlocal index
            info=f.f_locals
            entries=info.get('log',())
            if len(entries)>index:
                name=entries[-1]['step']
                if len(entries)==index+1 and name not in ("clearance","snapshot","retain","sleeve"):
                    inspect(name,info['v'],info['t'])
                index=len(entries)
            return step_trace
        return step_trace

    previous=sys.gettrace()
    try:
        sys.settrace(enter)
        v,t,exterior,log=build_support(ROOT/"sources"/person,s,images,recipe,spec)
        if snapshot:
            with snapshot.open("xb") as f:
                np.savez(f,v=v,t=t,exterior=exterior)
        v,t,_=apply(v,t,images,span,exterior,spec)
    finally:
        sys.settrace(previous)
    v,t,_=close(v,t,span,spec,[])
    inspect("before storage",v,t)
    x,y,_=read_glb(folder/"head.glb")
    inspect("stored",x,y)
    require(v.shape==x.shape and np.array_equal(t,y),"Different export topology")
    drift=np.max(np.linalg.norm(x-v,axis=1))
    print("Maximum storage drift",drift,flush=True)
    require(drift<1.e-5*span,"Different replay surface")


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("anchor",type=Path)
    p.add_argument("tag",type=name)
    p.add_argument("--views",nargs="+",required=True,type=name)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seed",type=int,default=137)
    p.add_argument("--snapshot",type=Path)
    p.add_argument("--radius",type=float,default=.3)
    a=p.parse_args()
    with a.out.open('w') as stream:
        replay(read(a.anchor),a.tag,a.views,stream,radius=a.radius,seed=a.seed,snapshot=a.snapshot)

