"""Publish local cross sections of an immutable front. No refit or new inference."""
import argparse

import cv2
import numpy as np

from h3 import SIZE
from h3_balance_detail import directions
from h3_capture_checks import prepare
from h3_range_balance import repeated_depth
from h3_review_detail import crop_camera, raster_camera
from h3_sample_audit import sealed
from h3_sample_review import (start, read_front, read_build, front, Cache, BANK, HOME,
                              HERE, read, atomic, encode)
from h3_sensor_height import Portrait, sensor
from depth.rays import face_geometry

BLOCK = 96
PIN = "shift-study.json"


def boundaries(mesh):
    """Keep both sides of any open cut. Never join two fingers in a profile."""
    f = mesh.faces.astype(np.int64)
    a = f.ravel()
    b = np.roll(f,-1,axis=1).ravel()
    n = len(mesh.xyz)
    unique,counts = np.unique(np.minimum(a,b)*n+np.maximum(a,b),return_counts=True)
    if np.any(a==b) or np.any(counts>2):
        raise ValueError("Check open mesh")
    edges = unique[counts==1]
    return np.column_stack((edges//n,edges%n))


def guard(xy,edges,shape):
    """Conservative gap at any projected boundary, including the jaw."""
    ends = np.rint(64.*xy[edges]).astype("int32")
    outside = (ends< -128).all(axis=1)|(ends>64*(np.array(shape[::-1])+2)).all(axis=1)
    out = np.zeros(shape,np.uint8)
    cv2.polylines(out,list(ends[~outside.any(axis=1)]),False,1,2,cv2.LINE_8,shift=6)
    return out.astype(bool)


def derivatives(camera,xy,n):
    """d log-height per pixel, in metres. Do not divide by a grazing angle."""
    if (xy.ndim!=2 or xy.shape[1]!=2 or n.shape!=(len(xy),3) or
            not np.isfinite(xy).all() or not np.isfinite(n).all()):
        raise ValueError("Check direction field and grid")
    c = (xy-camera.center)*camera.inverse_distance/camera.scale
    slope = n[:,:2]*[-1.,1.]
    cosine = n[:,2]+np.einsum("ij,ij->i",c,slope)
    ok = (cosine>=.15)&(np.linalg.norm(n,axis=1)>.75)
    d = np.zeros_like(slope)
    d[ok] = slope[ok]/(camera.scale*cosine[ok,None])
    return d,ok


def tile(cache,shape,box,xy,columns):
    """Only request the small tiles touched by the cross section in the browser."""
    h,w = shape
    if (xy.ndim!=2 or xy.shape[1]!=2 or xy.dtype.kind not in "iu" or
            (xy<0).any() or (xy>=np.array([w,h])).any()):
        raise ValueError("Check sample coordinates")
    x,y = xy.T
    indexes = np.full(shape,-1,int)
    indexes[y,x] = np.arange(len(x))
    if (len(x)==0 or columns.ndim!=2 or columns.shape[0]!=len(x) or
            columns.dtype.kind!="i" or len(np.unique(indexes[y,x]))!=len(x)):
        raise ValueError("Check profile samples")
    tiles = {}
    for j in range(0,h,BLOCK):
        for i in range(0,w,BLOCK):
            group = indexes[j:j+BLOCK,i:i+BLOCK].ravel()
            loc = np.flatnonzero(group>=0)
            if not len(loc):
                continue
            row = dict(x=i,y=j,w=min(w-i,BLOCK),h=min(h-j,BLOCK),
                       index=loc.tolist(),values=columns[group[loc]].tolist())
            tiles[f"{i//BLOCK}-{j//BLOCK}"] = sealed(cache,row)
    return dict(shape=list(shape),box=list(box),count=len(x),tiles=tiles)


def sample(cache,cam,mesh,planes,rim,shape,box,valid,normal,*,other=None,depths=None):
    if (depths is None)==(other is None) or cam.offset[2] or shape!=valid.shape:
        raise ValueError("Expected a calibrated range or a second local direction")
    uv = cam.project(mesh.xyz)
    hit,_,z = raster_camera(cam,uv,mesh.faces,*shape[::-1])
    y,x = np.nonzero(valid)
    xy = np.column_stack((x,y))
    face = hit[valid]
    seen = face>=0
    flags = guard(uv[:,:2],rim,shape)[valid].astype(int)+8*(~seen)
    actual = planes[face]
    def measured(field,bit):
        n = field[valid].astype(float)
        n /= np.maximum(1.e-10,np.linalg.norm(n,axis=1,keepdims=True))
        d,ok = derivatives(cam,xy,n)
        flags[~ok] |= bit
        dot = np.einsum("ij,ij->i",n,actual)
        angle = np.degrees(np.arccos(dot.clip(-1.,1.)))
        angle[~seen] = 0.
        return (d*1.e9,angle*100.)
    original = measured(normal,2)
    if depths is not None:
        extra = tuple(t[valid]*1.e6 for t in depths)
    else:
        extra = measured(other,4)
    # First height in micrometres, derivatives in nanometres per sample,
    # angular errors in centidegrees. The flags separate missing hits.
    columns = np.column_stack([np.where(seen,z[valid],0.)*1.e6,*original,*extra,flags])
    if not np.isfinite(columns).all() or np.max(abs(columns))>=2**31:
        raise ValueError("Invalid sample units")
    record = tile(cache,shape,box,xy,np.rint(columns).astype("int32"))
    return dict(record,pitchMm=1000./cam.scale,missing=int((~seen).sum()))


def publish(pin):
    book = read_build(BANK,pin["report"])
    study = book["front"]
    choice = pin["choice"]
    solver,pins,_,token,plan = start("feather")
    if (choice!="guardedshift" or study["choice"]!=choice or
            pin["samples"]!=token or study["samples"]!=token or
            study["sensors"]["source"]!=pins["image.png"] or pin["source"]!=pins["image.png"]):
        raise ValueError("A different photo or candidate")
    row,mesh,_ = front.restore(study["methods"][choice])
    if row["glb"]!=pin["methods"][choice]["mesh"]:
        raise ValueError("Different GLB")
    v = sensor(read_front(solver.spec).view,Portrait(**study["optics"]["camera"]))
    cam = v.camera
    cache = Cache(HOME,False)
    rim = boundaries(mesh)
    planes = face_geometry(mesh.xyz,mesh.faces)[0]@cam.R.T
    sensors = dict(frame=sample(cache,cam,mesh,planes,rim,v.z.shape,[0,0,*SIZE],v.valid,v.normal,
                                depths=(v.z,repeated_depth(solver,v))))
    ref = dict(shape=v.z.shape,camera=cam.record())
    fields = directions(solver,plan)
    with np.load(solver.folder/"samples/samples.npz",allow_pickle=False) as data:
        for name,(normal,_,box) in fields.items():
            t = prepare(solver.folder,data,plan,name)
            local = crop_camera(ref,SIZE,box,t.mask.shape)
            record = sample(cache,local,mesh,planes,rim,t.mask.shape,box,t.mask,normal,other=t.adjusted)
            expected = study["pairs"]["fans"][choice]["crops"][name]
            if record["count"]!=expected["count"] or box!=expected["box"]:
                raise ValueError("Different crop rays")
            sensors[name] = record
    measures = study["balance"][choice]
    if sensors["frame"]["count"]!=measures["valid"] or sensors["frame"]["missing"]!=measures["measuredMissing"]:
        raise ValueError("Changed original sample")
    profile = read(HERE/"section-checks.json")
    if (profile["source"]!=pin["source"] or profile["samples"]!=pin["samples"] or
            any(profile["meshes"][k]!=pin["methods"][k]["mesh"] for k in ("body","scalp",choice))):
        raise ValueError("Check section audit inputs and export")
    section = dict(schema=1,mesh=row["glb"],block=BLOCK,grids=sensors,
                   inverse=cam.inverse_distance,photo=pin["source"],size=list(SIZE),
                   profiles=profile)
    print("Cross sections",[(k,v["count"],len(v["tiles"])) for k,v in sensors.items()],flush=True)
    report = sealed(Cache(BANK,False),dict(book,front=dict(study,sections=section)))
    return dict(pin,report=report)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    base = read(HERE/PIN)
    result = publish(base)
    if args.check:
        if result!=base:
            raise ValueError("Different cross sections")
    else:
        atomic(front.DEST/PIN,encode(result))
    print(result["report"])
