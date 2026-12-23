"""Separate adding vertices from increasing normal pressure on the left hand.

This is an isolated development test. Never splice this patch into the front.
"""
import argparse
from dataclasses import replace
from types import SimpleNamespace

import numpy as np

import h3_relief_fit as fit
from h3_front_limits import current, read, HERE, atomic, front, encode
from h3_front_observe import angle
from h3_front_sections import boundaries
from h3_capture_checks import prepare
from h3_relief_profiles import samples, grade, inspect_camera
from h3_patch_fit import window
from h3_web_audit import wider
from h3_refine import split
from depth.rays import face_geometry
from depth.integration import relief, projective

FILE = "profile-density.json"
REGION = "hand0"
SITE = (326,459)


def interior(job):
    """Refine the short-span support, one full ring away from disputed points."""
    tri,xy,field = job["faces"],job["chart"],job["field"]
    edge = relief.boundary_edges(tri,len(xy))
    C,_ = relief.chords(job["cam"],xy,tri,field,edge,spans=((2,1.),))
    active = relief.active_region(xy,edge,C,field.shape[:2])
    fixed = relief.disputed(tri,job["planes"],job["measured"],job["normal"],10.)
    frozen = np.zeros(len(active),bool)
    frozen[fixed] = True
    active[tri[frozen[tri].any(axis=1)].ravel()] = False
    return active


def subdivide(patch,job,active):
    """Interpolate scaled inverse depth so every new vertex lies on an old edge."""
    cam = job["cam"]
    chart = job["chart"].copy()
    chart[:,2] = projective.coordinates(cam,chart[:,2])
    refined,faces = split(chart,job["faces"],active)
    mid = refined[len(chart):]
    mid[:,2] /= cam.scale+cam.inverse_distance*mid[:,2]
    extra = cam.unproject(mid).astype("f")
    count = len(extra)
    model = replace(patch,xyz=np.vstack((patch.xyz,extra)),faces=faces,
                    prior=np.r_[patch.prior,np.zeros(count)])
    task = dict(job,faces=faces,chart=cam.project(model.xyz),
                planes=face_geometry(model.xyz,faces)[0]@cam.R.T,
                normal=np.vstack((job["normal"],np.zeros((count,3)))))
    # Added vertices have no new measurements.
    for key in ("measured","first","repeat"):
        task[key] = np.r_[job[key],np.zeros(count,dtype=job[key].dtype)]
    return model,task


def adjust(model,job,options):
    ids,z,_ = relief.adjust(**job,**options)
    xyz = model.xyz.copy()
    xyz[ids] = job["cam"].unproject(np.column_stack([job["chart"][ids,:2],z])).astype("f")
    return replace(model,xyz=xyz)


def compare():
    study = current("guardedshift")
    v,mesh = study.view,study.mesh
    study.trial = SimpleNamespace(view=v)
    repeat = fit.repeated_depth(study.solver,v)
    field,_,box = study.fields[REGION]
    h,w = field.shape[:2]
    frame = dict(shape=v.z.shape,camera=v.camera.record())
    cam = fit.crop_camera(frame,fit.SIZE,box,(h,w))
    crop = cam.project(mesh.xyz)
    near = (np.min(crop[:,:2],axis=1)>=-5)&(np.min(np.array([w,h])-crop[:,:2],axis=1)>-5)
    ids,inv = np.unique(mesh.faces[near[mesh.faces].any(axis=1)],return_inverse=True)
    tri = inv.reshape(-1,3)
    patch = replace(mesh,xyz=mesh.xyz[ids],faces=tri,prior=mesh.prior[ids])
    x,y = np.rint(study.chart[ids,:2]).astype(int).T
    used = window(v.z.shape,box)&v.valid&study.mask
    job = dict(cam=cam,chart=crop[ids],faces=tri,planes=face_geometry(patch.xyz,tri)[0]@cam.R.T,
               field=field,normal=v.normal[y,x].astype(float),measured=(ids<study.mask.sum())&v.valid[y,x],
               first=v.z[y,x],repeat=repeat[y,x],scale=v.camera.scale)
    with np.load(study.solver.folder/"samples/samples.npz",allow_pickle=False) as data:
        c = prepare(study.solver.folder,data,study.plan,REGION)
        check_wide = wider(study,REGION,data,c)
    _,base,start = inspect_camera(cam,patch,c.mask.shape,boundaries(patch))

    def measure(model):
        hit,_,z = v.render(model.xyz,model.faces)
        if (hit[used]<0).any():
            raise ValueError("A ray is missing")
        err = angle(face_geometry(model.xyz,model.faces)[0][hit[used]]@v.camera.R.T,v.normal[used])
        both = (abs(z[used]-v.z[used])<=.001)&(abs(z[used]-repeat[used])<=.001)
        _,height,safe = inspect_camera(cam,model,c.mask.shape,boundaries(model))
        u,r = SITE
        if not safe[r,u-2:u+3].all():
            raise ValueError("Check finger location")
        fold = 1000.*(height[r,u]-.5*(height[r,u-2]+height[r,u+2]))
        t = samples(cam,field,c.adjusted,c,dict(guardedshift=base,test=height),dict(a=start,b=safe),2)
        result = grade(t[:,0],t[:,1],dict(p=t[:,3]))
        wide = check_wide(model)
        return dict(vertices=len(model.xyz),riseMm=round(float(fold),5),
                    short=result["methods"]["p"],repeated=result["repeated"],quiet=result["quiet"],
                    turns=wide["repeated"]["within2"],second=wide["repeated"]["count"],
                    joint=int(((err<=5)&both).sum()),normal=[int((err<=a).sum()) for a in (5,10,25)])

    active = interior(job)
    rows = {}
    for kind,(model,task) in [("same",(patch,job)),("split",subdivide(patch,job,active))]:
        tests = dict(base=None,guarded=fit.METHODS["safespan"],
                     fourfold=dict(limit=10.,strength=1.4),sixteenfold=dict(limit=10.,strength=5.6))
        if kind=="same":
            tests.update(firmspan=fit.METHODS["firmspan"],hinges=fit.METHODS["hinges"])
        rows[kind] = {}
        for label,options in tests.items():
            value = measure(model if options is None else adjust(model,task,options))
            rows[kind][label] = value
            print(kind,label,value["riseMm"],value["short"]["similar"],value["turns"],value["joint"],flush=True)
    if len({(r["repeated"],r["quiet"],r["second"]) for item in rows.values() for r in item.values()})!=1:
        raise ValueError("Different scoring sites")
    return dict(**study.receipt,region=REGION,cropXY=list(SITE),original=int(used.sum()),
                active=int(active.sum()),tests=rows)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    result = compare()
    if args.check:
        if result!=read(HERE/FILE):
            raise ValueError("Different hand density comparison")
    else:
        atomic(front.DEST/FILE,encode(result))
