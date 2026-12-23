"""Separate depth contradictions, normal misses and incompatible connected slopes."""
import argparse
from types import SimpleNamespace

import numpy as np

from h3_hollow import (check_saved, start, read_front, Surface, HERE, read, front,
                       atomic, encode, repeated_depth)
from h3_sensor_height import Portrait, sensor
from h3_fan_fit import registered
from h3_balance_detail import directions
from h3 import SIZE
from depth.rays import face_geometry
from depth.integration import compatibility

FILE = "front-limits.json"


def current(through="scalp"):
    path = check_saved(through)
    record = read(path.with_suffix(".json"))
    solver,pins,_,token,plan = start("feather")
    if token!=record["samples"] or plan["image"]!=record["photo"] or plan["image"]!=pins["image.png"]:
        raise ValueError("Restore the observations used by the selected front")
    view = sensor(read_front(solver.spec).view,Portrait(**record["camera"]))
    mesh,flags = Surface.reload(path)
    hit,_,z = view.render(mesh.xyz,mesh.faces)
    mask = hit>=0
    chart = registered(view.camera,mesh.xyz,mask)
    receipt = dict(photo=record["photo"],samples=token,mesh=path.name,camera=record["camera"])
    return SimpleNamespace(receipt=receipt,solver=solver,plan=plan,fields=directions(solver,plan),
                           view=view,mesh=mesh,support=flags,mask=mask,chart=chart,hit=hit,z=z,
                           quality=record["quality"])


def areas(shape,fields):
    """The five registered boxes are labelled individually. They can overlap."""
    h,w = shape
    y,x = np.ogrid[:h,:w]
    u,v = (x+.5)*SIZE[0]/w,(y+.5)*SIZE[1]/h
    yield "all",np.ones(shape,bool)
    for name,(_,_,(a,b,c,d)) in fields.items():
        yield name,(u>=a)&(u<c)&(v>=b)&(v<d)
    yield "torso",(x>410)&(x<960)&(y>380)&(y<1050)


def partition(first,repeat,degrees,seen,valid):
    """First-hit tests at 1 mm and 5 degrees, including all missing rays."""
    if not np.all(valid[seen]):
        raise ValueError("Unsupported hit")
    conflict = np.abs(first-repeat)>.002
    # first and repeat are signed residuals relative to the same surface.
    a,b,c = np.abs(first)>.001,np.abs(repeat)>.001,degrees>5.
    rest = seen&~conflict
    groups = dict(missing=valid&~seen,conflict=seen&conflict,success=rest&~(a|b|c),
                  depthOnly=rest&(a|b)&~c,normalOnly=rest&~(a|b)&c,combined=rest&(a|b)&c)
    scores = {k:int(mask.sum()) for k,mask in groups.items()}
    if sum(scores.values())!=valid.sum():
        raise ValueError("Unaccounted first hits")
    return dict(valid=int(valid.sum()),**scores,
                first=int((seen&~a&~c).sum()),repeat=int((seen&~b&~c).sum()))


def audit(study):
    v,m = study.view,study.mesh
    first = v.z
    mean = repeated_depth(study.solver,v)
    seen = v.valid&study.mask
    n = face_geometry(m.xyz,m.faces[study.hit[seen]])[0]@v.camera.R.T
    cosine = np.einsum("ij,ij->i",n,v.normal[seen])
    degrees = np.zeros_like(first)
    degrees[seen] = np.degrees(np.arccos(cosine.clip(-1.,1.)))
    a,b = study.z-first,study.z-mean
    parts = {k:partition(a,b,degrees,seen&area,v.valid&area) for k,area in areas(seen.shape,study.fields)}
    whole = parts["all"]
    if (whole["success"]!=study.quality["allThree"][0] or whole["first"]!=study.quality["both"][0]
            or whole["conflict"]!=int((seen&(np.abs(first.astype(float)-mean)>.002)).sum())):
        raise ValueError("A different surface score or a threshold rounding difference")
    y,x = np.unravel_index(np.argmax(np.where(seen,abs(a),-1)),a.shape)
    worst = dict(x=int(x),y=int(y),firstMm=round(1000.*float(a[y,x]),6),
                 meanMm=round(1000.*float(b[y,x]),6),degrees=round(float(degrees[y,x]),6))
    edges = compatibility.links(study.mask,m.faces)
    # Give the ideal grid slightly MORE tolerance than the actual score.
    tol,angle,length = .0010002,5.02,16
    paths = {}
    for key,u,w in (("original",first,first),("repeated",mean,mean),("joint",first,mean)):
        low = np.maximum(u,w).astype(float)-tol
        high = np.minimum(u,w).astype(float)+tol
        keep = seen&(low<=high)
        note = compatibility.paths(v.camera,low,high,v.normal,keep,edges,degrees=angle,steps=length)
        count = int((seen&~keep).sum())
        paths[key] = dict(note,depthExclusions=count,minimumFailures=count+note["disjoint"])
        print(key,paths[key]["impossibleEdges"],note["disjoint"],"disjoint",count,"excluded",flush=True)
    return dict(study.receipt,shape=list(seen.shape),parts=parts,worst=worst,
                toleranceMm=1000.*tol,degrees=angle,steps=length,paths=paths)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    result = audit(current())
    if args.check:
        if result!=read(HERE/FILE):
            raise ValueError("Different front limits")
    else:
        atomic(front.DEST/FILE,encode(result))
    print(result["parts"]["all"],result["worst"])
