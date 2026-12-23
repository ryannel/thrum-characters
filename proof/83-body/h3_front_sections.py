"""Publish local cross sections of an immutable front. No refit or new inference."""
import argparse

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
from depth.integration.relief import boundary_edges, guard, derivatives

BLOCK = 96
PIN = "shift-study.json"


def boundaries(mesh):
    return boundary_edges(mesh.faces,len(mesh.xyz))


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


def publish(pin,profile=None,prior=None):
    book = read_build(BANK,pin["report"])
    study = book["front"]
    choice = pin["choice"]
    solver,pins,_,token,plan = start("feather")
    if (choice not in ("guardedshift","safespan","hinges","joint","banks","bends","sides") or study["choice"]!=choice or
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
    if profile is None:
        profile = read(HERE/"section-checks.json")
    if (profile["source"]!=pin["source"] or profile["samples"]!=pin["samples"] or
            any(profile["meshes"][k]!=pin["methods"][k]["mesh"] for k in ("body","scalp",choice))):
        raise ValueError("Check section audit inputs and export")
    section = dict(schema=1,mesh=row["glb"],block=BLOCK,grids=sensors,
                   inverse=cam.inverse_distance,photo=pin["source"],size=list(SIZE),
                   profiles=profile)
    if prior is not None:
        previous = read_build(BANK,prior["report"])["front"]["sections"]
        anchor = pin["methods"][prior["choice"]]["mesh"]
        if (previous["mesh"]!=anchor or previous["photo"]!=section["photo"] or
                previous["inverse"]!=section["inverse"] or previous["size"]!=section["size"]):
            raise ValueError("Different comparison frame")
        for part,grid in sensors.items():
            a = previous["grids"][part]
            if any(a[k]!=grid[k] for k in ("shape","box","pitchMm","count")):
                raise ValueError("Incompatible profile grids")
        section["prior"] = {k:previous[k] for k in ("mesh","photo","size","inverse","block","grids")}
        section["prior"]["choice"] = prior["choice"]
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
