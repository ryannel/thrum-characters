"""Publish and audit a single-camera comparison on the original evidence.

Old controls retain their original report identities. Rebuilds never need a
provider. The separate detail report is computed from sealed GLBs only.
"""
import argparse
from pathlib import Path
import time

import numpy as np
from h3_front_observe import BASELINE, HERE, RUN, front, read, encode, atomic, digest
import h3_front_review as prior
import h3_front_transfer as transfer
import h3_phase_maps as phase
from h3_body import HOME, HEIGHT
from h3_ordered import (key, checks, compare, Cache, read_build, witness, publish)
from h3_bends import bends
from h3_transverse import detect
from depth.rays import face_geometry, digest as grid_key

PIN=HERE/"front-transfer.json"
quality=prior.quality
BANK=quality.REPORTS.parent


def code():
    files=["h3_front_transfer.py","h3_refine.py","h3_front_resolution.py",
           "h3_phase_audit.py","h3_window_audit.py","h3_native_audit.py",
           "h3_transverse.py","h3_transverse.cpp","h3_transfer_review.py"]
    return key(dict(original=prior.code(),adapter={f:digest(HERE/f) for f in files},
                    projector=digest(prior.ROOT/"pipeline/projector.cpp")))


def check_projection(view,mesh,target):
    hit,_,d=view.render(mesh.xyz,mesh.faces)
    if not np.array_equal(hit>=0,view.foreground):
        raise ValueError("Changed original silhouette")
    if target.shape!=hit.shape or not np.array_equal(d[view.foreground],target[view.foreground]):
        raise ValueError("Different fitted heights on reloaded rays")
    if (face_geometry(mesh.xyz,mesh.faces)[0][:,2] <= 0).any():
        raise ValueError("A triangle is folded or edge-on in the original camera")
    return dict(front=int(view.foreground.sum()),background=int((~view.foreground).sum()),
                valid=int(view.valid.sum()),inferred=int((view.foreground&~view.valid).sum()),
                fitted=grid_key(target[view.foreground]))


def export(out,method,photo,frame):
    v=photo.view
    model,target,support,detail=transfer.sculpt(photo,method)
    path=out/"surface.glb"
    np.save(out/"field.npy",target,allow_pickle=False)
    model.export(path,support)
    actual=prior.stored_model(path,model,support)
    topology=actual.topology()
    if topology["components"]!=1 or not topology["boundaryEdges"] or topology["nonmanifoldEdges"]:
        raise ValueError("Expected one open sheet")
    chart=check_projection(v,actual,target)
    proof=witness(actual,[frame])
    if proof!=witness(model,[frame]):
        raise ValueError("Changed first hits after reload")
    scores=checks.measure(actual,[v],quality.DEPTH[-1],quality.NORMAL[-1])
    stats=dict(topology=topology,views=scores,bends=bends(actual),
               supplied=int((actual.prior>0).sum()),unsupported=int((support==0).sum()))
    stage=dict(view=v.name,after=compare(v,actual),verified={k:dict(changed=0,filled=0) for k in proof},
               support=chart["inferred"],triangles=len(actual.faces))
    return dict(stats=stats,diagnostic=dict(stage=stage,chart=chart,locks=proof,detail=detail,
                pixels={k:v["first"] for k,v in proof.items()}))


def build(cache,method,photo,frame,old,signature):
    label,note=transfer.METHODS[method]
    args=dict(method=method,source=digest(prior.ORIGINAL),fields=digest(phase.AUDIT),
              code=signature,frame=frame)
    folder,trial=cache.stage("Front "+method,args,lambda out:export(out,method,photo,frame))
    glb=cache.blob(cache.read(folder/"surface.glb"),"glb")
    row=dict(schema=1,subject="orla-front",title="Orla · Front",task="3.1",
             stage="first-"+method+"-"+folder.name[:16],label=label,note=note,parent=None,
             settings=dict(factor=2,method=method),inputs={prior.JOB:phase.full.PHOTO},
             decision="Experimental front only. The original measurements control acceptance.",
             scale=f"{HEIGHT:g} m design height",rights="Private adult character study",
             absolute=False,units="m",span=HEIGHT,step=1/photo.view.camera.scale,
             calibration=key([frame]),registration=key([photo.view.record()]),solver=folder.name,
             check=key(trial),glb=glb,source="Predicted fields",frames=[frame],
             sequence=dict(profile=method,index=1,total=1,family=folder.name,
                           reference=old["sequence"]["reference"],control=[]),**trial)
    token=publish(cache,row)
    qa=quality.build(prior.ARCHIVE,method,[token],[read_build(HOME,token)])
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
    if (len(methods)!=len(set(methods)) or choice not in methods or
            not set(methods)<=set(transfer.METHODS)):
        raise ValueError("Check front selection")
    cache=Cache(HOME,False)
    photo=front()
    frame=dict(prior.frames_for(cache,[photo],HEIGHT)[0],used=True)
    old=read_build(HOME,BASELINE)
    if frame!=old["frames"][0] or photo.view.record()!=read(prior.ORIGINAL)["view"]:
        raise ValueError("Changed original camera, masks or estimates")
    # Validate raw receipts, including the integer shifts in the padding.
    if phase.publish()!=read(phase.PIN):
        raise ValueError("Changed native inputs")
    previous=read(phase.PIN)["review"]
    study=read_build(BANK,previous["report"])
    original=study["front"]
    rows={k:original["methods"][k] for k in ("previous","balanced")}
    signature=code()
    for method in methods:
        rows[method]=build(cache,method,photo,frame,old,signature)
    package=dict(study,front=dict(original,order=list(rows),choice=choice,methods=rows))
    name=Cache(BANK,False).blob(encode(package),"json")
    return dict(schema=1,report=Path(name).stem,run=choice,archive=prior.ARCHIVE)


def verify(pin):
    prior.verify(pin)
    pack=read_build(BANK,pin["report"])["front"]
    photo=front()
    for method in pack["order"]:
        if method not in transfer.METHODS:
            continue
        row=read_build(HOME,pack["methods"][method]["build"])
        mesh=prior.read_mesh(HOME,row)
        target=np.load(HOME/"work"/row["solver"]/"field.npy",allow_pickle=False)
        if check_projection(photo.view,mesh,target)!=row["diagnostic"]["chart"]:
            raise ValueError("Changed projection")
        count,marked=detect(mesh.xyz,mesh.faces)
        if count or marked.any():
            raise ValueError("Transverse intersection")
        print(method,"intact",flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    cli.add_argument("--methods",nargs="+",choices=list(transfer.METHODS),default=list(transfer.METHODS))
    cli.add_argument("--choice",choices=list(transfer.METHODS),default="select")
    opts=cli.parse_args()
    start=time.monotonic()
    if opts.check:
        pin=read(PIN)
        verify(pin)
    else:
        pin=generate(opts.methods,opts.choice)
        atomic(RUN/PIN.name,encode(pin))
    print("Seconds",round(time.monotonic()-start,1))
    print("http://127.0.0.1:5204/sculpt/?walk="+pin["report"]+"&run="+pin["run"])
