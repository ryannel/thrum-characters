"""Verify the world mesh on calibrated rays, then publish the same first-hit tests."""
from pathlib import Path

import numpy as np

from h3_sample_review import front, HOME, HERE, HEIGHT, digest
from h3_transfer_review import (detect, checks, compare, bends, prior, quality, key, publish, code)
from depth.rays import digest as grid_key
from depth.section import outward
from sculpt.sequence import on_grid

# A projective GLB stores world XY in float32. Reprojecting one vertex
# need not reproduce an integer pixel centre exactly. Refuse even a 2 µm
# axial discrepancy. Compare first hits before and after export bit for bit.
TOLERANCE = 2.e-6


def witness(mesh, view):
    result = {}
    for step in (1,2):
        hit,z = on_grid(view.camera,mesh,view.z.shape,step)
        seen = hit>=0
        if not np.isfinite(z[seen]).all():
            raise ValueError("Invalid visible depth")
        result[view.name+"@"+str(step)] = dict(count=int(seen.sum()),empty=int((~seen).sum()),
            first=grid_key(hit),depth=grid_key(z[seen]))
    return result


def verify(view, mesh, target):
    topology = mesh.topology()
    if topology["components"]!=1 or not topology["boundaryEdges"] or topology["nonmanifoldEdges"]:
        raise ValueError("Expected one open sheet")
    if target.shape!=view.valid.shape or not np.isfinite(target[view.foreground]).all():
        raise ValueError("Missing intended axial heights")
    points = view.camera.project(mesh.xyz)
    # A perspective ray can see faces whose normal points away from the
    # central optical axis. Test winding at the actual location in the image.
    if not outward(points.astype("f"),mesh.faces).all():
        raise ValueError("Fold or grazing triangle in the selected projection")
    hit,_,z = view.render(mesh.xyz,mesh.faces)
    if not np.array_equal(hit>=0,view.foreground):
        raise ValueError("Different front silhouette")
    actual = z[view.foreground]
    intended = target[view.foreground]
    delta = np.abs(actual.astype(float)-intended)
    if not np.isfinite(delta).all() or delta.max()>TOLERANCE:
        raise ValueError("Excessive height change after projection")
    count,marked = detect(mesh.xyz,mesh.faces)
    if count or marked.any():
        raise ValueError("Transverse intersection")
    return topology,dict(front=len(actual),background=int((hit<0).sum()),valid=int(view.valid.sum()),
        inferred=int((view.foreground&~view.valid).sum()),intended=grid_key(intended),fitted=grid_key(actual),
        changed=int((actual!=intended).sum()),maxUm=round(float(delta.max())*1e6,6))


def export(path, model, support, intended, info, fitted, observed):
    path_glb = path/"surface.glb"
    np.save(path/"field.npy",intended,allow_pickle=False)
    model.export(path_glb,support)
    actual = prior.stored_model(path_glb,model,support)
    topo,chart = verify(fitted,actual,intended)
    proof = witness(actual,observed)
    if proof!=witness(model,observed):
        raise ValueError("Unstable GLB first hits")
    scores = checks.measure(actual,[observed],quality.DEPTH[-1],quality.NORMAL[-1])
    stats = dict(topology=topo,views=scores,bends=bends(actual),
                 supplied=int((actual.prior>0).sum()),unsupported=int((support==0).sum()))
    stage = dict(view=observed.name,after=compare(observed,actual),
                 verified={k:dict(changed=0,filled=0) for k in proof},support=chart["inferred"],
                 triangles=len(actual.faces))
    diagnostic = dict(stage=stage,chart=chart,locks=proof,detail=info,
        projection=fitted.record()["foreground"],excluded=int((observed.valid&~fitted.valid).sum()),
        pixels={k:v["first"] for k,v in proof.items()})
    return dict(stats=stats,diagnostic=diagnostic)


def build(cache, photo, frame, pins, archive, method, label, mask, signature, solve):
    view = photo.view
    if any(frame[k]!=x for k,x in view.record().items()):
        raise ValueError("Check calibrated camera and untouched fields")
    fitted = front.geometry(view,mask,int((view.valid&~mask).sum()))
    args = dict(method=method,inputs=pins,frame=frame,code=code(),signature=signature,label=label,
                projection=fitted.record()["foreground"],publisher=digest(Path(__file__)),
                scores=digest(HERE/"h3_capture_review.py"))
    def write(path):
        return export(path,*solve(),fitted,view)
    folder,row = cache.stage("Pinhole hollow "+method,args,write)
    glb = cache.blob(cache.read(folder/"surface.glb"),"glb")
    record = dict(schema=1,subject="orla-front",title="Orla · Front",task="3.1",
        stage="first-"+method+"-"+folder.name[:16],label=label[0],note=label[1],parent=None,
        settings=dict(factor=2,method=method),inputs={frame["job"]:pins["image.png"]},
        decision="Alternate camera on the saved front. Original depth and directions. No lock.",
        scale=f"{HEIGHT:g} m design height",rights="Private adult character study",
        absolute=False,units="m",span=HEIGHT,step=1/view.camera.scale,
        calibration=key([frame]),registration=key([view.record()]),solver=folder.name,
        check=key(row),glb=glb,source="Predicted fields",frames=[frame],
        sequence=dict(profile=method,index=1,total=1,family=folder.name,reference=archive,control=[]),**row)
    token = publish(cache,record)
    result = front.classify(cache,token,photo,archive,method)
    print(method,token,result["first"],flush=True)
    return result


def check(view, item, mask):
    """The recorded solver targets and both actual GLB witnesses must replay."""
    row,mesh,support = front.restore(item)
    v = front.geometry(view,mask,int((view.valid&~mask).sum()))
    target = np.load(HOME/"work"/row["solver"]/"field.npy",allow_pickle=False)
    topo,chart = verify(v,mesh,target)
    info = row["diagnostic"]
    if (chart!=info["chart"] or topo!=row["stats"]["topology"] or
            info["projection"]!=v.record()["foreground"] or info["locks"]!=witness(mesh,view) or
            info["excluded"]!=int((view.valid&~mask).sum())):
        raise ValueError("Different registered surface or GLB signature")
    prior.stored_model(HOME/"review"/row["glb"],mesh,support)
    return chart
