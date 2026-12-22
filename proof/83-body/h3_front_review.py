"""Publish single-camera trials in the shared viewer. No generator or network.

The reference masks and score cameras stay identical to the earlier ten-step
report. Copy only its step-one mesh into the new comparison. Never load a
later photograph, field array or fitted surface to reconstruct the front.
"""
import argparse
from pathlib import Path
import time

import numpy as np

from h3_first_sheet import TRIALS, sculpt, projection
from h3_front_observe import BASELINE, JOB, RUN, front, PIN as ORIGINAL
from h3_body import HEIGHT
from h3_sequence import frames_for, fingerprint
from h3_bends import bends
from h3_lock_audit import saved_normals
from h3_ordered import (key, encode, digest, Surface, checks, compare, Cache, HERE, HOME,
                        ROOT, read, read_build, read_mesh, witness, publish, atomic, audit)
import h3_review_quality as quality
from depth.rays import face_geometry

METHODS = dict(previous=("Previous", "First hollow from the ten-step study. Only this front entered its first fit."),
               **TRIALS)
ARCHIVE = read(quality.PIN)["report"]
PIN = HERE/"front-review.json"


def stored_model(path, model, support):
    actual, counts = Surface.reload(path)
    if not all(np.array_equal(a,b) for a,b in [(model.xyz,actual.xyz),(model.faces,actual.faces),
                 (model.prior,actual.prior),(support,counts)]):
        raise ValueError("Surface changed on export")
    if not np.array_equal(actual.axes().astype("f"),saved_normals(path,len(model.xyz))):
        raise ValueError("Shading is not derived from geometry")
    return actual


def export(out, method, photo, frame, old):
    view = photo.view
    path = out/"surface.glb"
    if method=="previous":
        source = HOME/"review"/old["glb"]
        if digest(source)!=source.stem:
            raise ValueError("Wrong baseline")
        model,support = Surface.reload(source)
        path.write_bytes(source.read_bytes())
        target = None
    else:
        target, model, support = sculpt(photo,method)
        # Keep a solver-independent test witness of the numeric heights.
        np.save(out/"field.npy",target.z,allow_pickle=False)
        model.export(path,support)
    actual = stored_model(path,model,support)
    topology = actual.topology()
    if (topology["components"]!=1 or not topology["boundaryEdges"] or topology["nonmanifoldEdges"]):
        raise ValueError("Need one open manifold")
    stable = None
    if target is not None:
        stable = projection(view,actual,target)
        if (face_geometry(actual.xyz,actual.faces)[0][:,2] <= 0).any():
            raise ValueError("Reversed triangle in a front chart")
    proof = witness(actual,[frame])
    if proof != witness(model,[frame]):
        raise ValueError("Reloaded rays changed")
    scores = checks.measure(actual,[view],quality.DEPTH[-1],quality.NORMAL[-1])
    if method=="previous" and scores[view.name]!=old["stats"]["views"][view.name]:
        raise ValueError("Original report no longer reproduces")
    stats = dict(topology=topology,views=scores,bends=bends(actual),
                 supplied=int((actual.prior>0).sum()),unsupported=int((support==0).sum()))
    stage = dict(view=view.name, after=compare(view,actual),
                 verified={k:dict(changed=0,filled=0) for k in proof},
                 support=int((view.foreground&~view.valid).sum()),triangles=len(actual.faces))
    return dict(stats=stats,diagnostic=dict(stage=stage,chart=stable,locks=proof,
                pixels={k:v["first"] for k,v in proof.items()}))


def verify_build(token, photo):
    """Review only the sealed GLB and the original. Never trust a cached score."""
    record = read_build(HOME, token)
    mesh = read_mesh(HOME,record)
    frame, = record["frames"]
    view = photo.view
    if (frame["job"]!=JOB or any(frame[k]!=x for k,x in view.record().items()) or
            record["inputs"]!={JOB:read(ORIGINAL)["photo"]["image.png"]}):
        raise ValueError("Different front")
    axes = saved_normals(HOME/"review"/record["glb"],len(mesh.xyz))
    if (not np.array_equal(mesh.axes().astype("f"),axes) or
            mesh.topology()!=record["stats"]["topology"] or bends(mesh)!=record["stats"]["bends"]):
        raise ValueError("Different triangles or shading")
    proof = audit.audit([token])
    if proof["retained"]!=record["diagnostic"]["locks"]:
        raise ValueError("Different first hits")
    return quality.gate(quality.prefix(token))


def code():
    files=["h3_first_sheet.py","h3_front_observe.py","h3_front_review.py","h3_bends.py",
           "h3_verify.py","h3_ordered.py","h3_lock_audit.py","h3_review_quality.py"]
    return key(dict(solver=fingerprint(),adapter={f:digest(HERE/f) for f in files},
                    masked=digest(ROOT/"pipeline/depth/integration/screened.py")))


def build(cache, method, photo, frame, old, signature):
    label,note = METHODS[method]
    args=dict(method=method,source=digest(ORIGINAL),code=signature,frame=frame)
    if method=="previous":
        args["original"]=BASELINE
    folder,trial = cache.stage("Hollow "+method,args,lambda out:export(out,method,photo,frame,old))
    glb = cache.blob(cache.read(folder/"surface.glb"),"glb")
    row=dict(schema=1,subject="orla-front",title="Orla · Front",task="3.1",
             stage="first-"+method+"-"+folder.name[:16],label=label,note=note,parent=None,
             settings=dict(factor=2,method=method),inputs={JOB:read(ORIGINAL)["photo"]["image.png"]},
             decision="Experimental front only. The original measurements control acceptance.",
             scale=f"{HEIGHT:g} m design height",rights="Private adult character study",
             absolute=False,units="m",span=HEIGHT,step=1/photo.view.camera.scale,
             calibration=key([frame]),registration=key([photo.view.record()]),solver=folder.name,
             check=key(trial),glb=glb,source="Predicted fields",frames=[frame],
             sequence=dict(profile=method,index=1,total=1,family=folder.name,
                           reference=old["sequence"]["reference"],control=[]),**trial)
    token=publish(cache,row)
    qa=quality.build(ARCHIVE,method,[token],[read_build(HOME,token)])
    measured=read_build(HOME,qa["quality"])
    scores=measured["steps"][token]["Front"]
    result=dict(label=label,build=token,quality=qa["quality"],note=note,
                outline=row["stats"]["views"]["Front"]["iou"],valid=scores["valid"],
                normal=scores["normal"],depth=scores["depth"],first=measured["first"],
                triangles=row["stats"]["topology"]["triangles"])
    print(method,token,round(row["stats"]["bends"]["metres"],3),
          *(round(scores[k][0]*100/scores["valid"],3) for k in ("depth","normal")),flush=True)
    return result


def generate(methods,choice):
    if (len(methods)!=len(set(methods)) or choice not in methods or "previous" not in methods):
        raise ValueError("Need a choice and the original comparison")
    cache=Cache(HOME,False)
    photo=front()
    frame=dict(frames_for(cache,[photo],HEIGHT)[0],used=True)
    old=read_build(HOME,BASELINE)
    if frame!=old["frames"][0] or photo.view.record()!=read(ORIGINAL)["view"]:
        raise ValueError("Changed original camera, masks or estimates")
    study=read_build(quality.REPORTS.parent,ARCHIVE)
    studies={k:study["studies"][k] for k in ("orbitSelected","orbitSelectedDetail")}
    signature=code()
    rows={name:build(cache,name,photo,frame,old,signature) for name in methods}
    package=dict(schema=1,subject="orla",studies=studies,
                 front=dict(archive=ARCHIVE,order=methods,choice=choice,methods=rows))
    name=Cache(quality.REPORTS.parent,False).blob(encode(package),"json")
    pin=dict(schema=1,report=Path(name).stem,run=choice,archive=ARCHIVE)
    atomic(RUN/"review.json",encode(pin))
    print("http://127.0.0.1:5204/sculpt/?walk="+pin["report"]+"&run="+choice)
    return pin


def verify(pin):
    photo=front()
    pack=read_build(quality.REPORTS.parent,pin["report"])["front"]
    if pack["choice"]!=pin["run"] or pack["archive"]!=ARCHIVE:
        raise ValueError("Unexpected report")
    for method in pack["order"]:
        item=pack["methods"][method]
        token=item["build"]
        verdict=verify_build(token,photo)
        q=quality.build(ARCHIVE,method,[token],[read_build(HOME,token)])
        if q["quality"]!=item["quality"] or verdict!=item["first"]:
            raise ValueError("Score or overlay changed")
        print(method,verdict,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    cli.add_argument("--methods",nargs="+",choices=list(METHODS),default=list(METHODS))
    cli.add_argument("--choice",choices=list(METHODS),default="balanced")
    opts=cli.parse_args()
    start=time.monotonic()
    if opts.check:
        verify(read(PIN))
    else:
        generate(opts.methods,opts.choice)
    print("Seconds", round(time.monotonic()-start,1))
