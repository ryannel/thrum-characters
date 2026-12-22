"""Publish further single-camera fits derived from a sealed front comparison.

Use the same archive, frozen field of view, score domain and acceptance gate.
Keep the original comparison reachable by its existing links.
"""
from pathlib import Path
import numpy as np

from h3_transfer_review import (BANK, HOME, PIN as FIRST, quality, prior, compare, Cache, key,
                               read_build, publish, encode, digest, witness, check_projection,
                               checks, bends, detect)
from h3_front_observe import front, read
from sculpt.surface import Surface


def restore(item):
    row=read_build(HOME,item["build"])
    path=HOME/"review"/row["glb"]
    if path.name!=row["glb"] or digest(path)!=path.stem:
        raise ValueError("Restore the original GLB")
    mesh,support=Surface.reload(path)
    return row,mesh,support


def verify_geometry(view,mesh,target):
    topology=mesh.topology()
    if topology["components"]!=1 or not topology["boundaryEdges"] or topology["nonmanifoldEdges"]:
        raise ValueError("Expected one open sheet")
    projection=check_projection(view,mesh,target)
    count,marked=detect(mesh.xyz,mesh.faces)
    if count or marked.any():
        raise ValueError("Transverse intersection")
    return topology,projection


def export(out,photo,frame,old,solve):
    view=photo.view
    model,support,heights,detail=solve(photo,old)
    np.save(out/"field.npy",heights,allow_pickle=False)
    path=out/"surface.glb"
    model.export(path,support)
    actual=prior.stored_model(path,model,support)
    topology,chart=verify_geometry(view,actual,heights)
    proof=witness(actual,[frame])
    if proof!=witness(model,[frame]):
        raise ValueError("Unstable first hits on reload")
    scores=checks.measure(actual,[view],quality.DEPTH[-1],quality.NORMAL[-1])
    stats=dict(topology=topology,views=scores,bends=bends(actual),
               supplied=int((actual.prior>0).sum()),unsupported=int((support==0).sum()))
    stage=dict(view=view.name,after=compare(view,actual),verified={k:dict(changed=0,filled=0) for k in proof},
               support=chart["inferred"],triangles=len(actual.faces))
    return dict(stats=stats,diagnostic=dict(stage=stage,chart=chart,locks=proof,detail=detail,
                pixels={k:v["first"] for k,v in proof.items()}))


def derive(cache,photo,method,old,signature,label,note,solve):
    source=read_build(HOME,old["build"])
    frame,=source["frames"]
    if (frame["job"]!=prior.JOB or any(frame[k]!=x for k,x in photo.view.record().items())
            or source["inputs"]!={prior.JOB:read(prior.ORIGINAL)["photo"]["image.png"]}):
        raise ValueError("Changed original camera, masks or estimates")
    args=dict(base=old["build"],method=method,code=signature,publisher=digest(Path(__file__)))
    folder,trial=cache.stage("Front "+method,args,lambda path:export(path,photo,frame,old,solve))
    glb=cache.blob(cache.read(folder/"surface.glb"),"glb")
    row=dict(source,stage="first-"+method+"-"+folder.name[:16],label=label,note=note,parent=None,
             settings=dict(factor=2,method=method,base=old["build"]),solver=folder.name,
             check=key(trial),glb=glb,
             sequence=dict(source["sequence"],profile=method,family=folder.name),**trial)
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


def pack(study,methods,choice,**extra):
    if choice not in methods or "previous" not in methods:
        raise ValueError("Missing selected trial or control")
    original=study["front"]
    package=dict(study,front=dict(original,order=list(methods),choice=choice,methods=methods,**extra))
    name=Cache(BANK,False).blob(encode(package),"json")
    return dict(schema=1,report=Path(name).stem,run=choice,archive=prior.ARCHIVE)


def verify(pin):
    prior.verify(pin)
    target=read_build(BANK,pin["report"])["front"]
    photo=front()
    for name in target["order"]:
        item=target["methods"][name]
        row,mesh,_=restore(item)
        if "base" not in row["settings"]:
            continue
        heights=np.load(HOME/"work"/row["solver"]/"field.npy",allow_pickle=False)
        topology,projection=verify_geometry(photo.view,mesh,heights)
        if topology!=row["stats"]["topology"] or projection!=row["diagnostic"]["chart"]:
            raise ValueError("Changed shot or shell")
        print(name,"intact",flush=True)


def previous(pin=FIRST):
    project=read(pin)
    if project["archive"]!=prior.ARCHIVE:
        raise ValueError("Incompatible front comparison")
    return read_build(BANK,project["report"])
