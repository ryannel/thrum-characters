"""Expose the exact scalar and vector arrays read during Orla's first hollow.

The UI loads a PNG to pan and a small lossless tile to inspect one value.
Both are made here, before any GLB rendering and independently of the photo matte.
"""
import argparse
import base64
import hashlib
from dataclasses import replace

import numpy as np

from h3 import SIZE
import h3_hollow as hollow
from h3_front_sections import (read, read_build, BANK, HOME, HERE, Cache, front, atomic,
                               encode, sealed, BLOCK)
from h3_local import bank,byte,unit
from h3_sensor_height import ray_height, registration_bias, complete
from h3_capture_fit import combine

PIN="inputs-study.json"
SUMMARY="inputs-checks.json"
FULL=[0,0,*SIZE]
STATES=["Excluded","Input","Inferred support","Grazing limit","Outside shared sample"]


def checksum(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def table(z,valid):
    """Match the original full body grey ramp in metres, with brighter points closer."""
    lo,hi=np.percentile(z[valid],[1,99])
    if not np.isfinite([lo,hi]).all() or hi<=lo:
        raise ValueError("Check body depth contrast")
    return .5*(lo+hi),(hi-lo)*.16


def preview(values,flags,curve):
    if values.ndim==3:
        # Match the raw field convention. The viewer reverses red exactly once.
        image=byte(.5+.5*unit(values))
        image[flags==0]=18
    else:
        centre,width=curve
        image=byte(.5+np.arctan((values.astype(float)-centre)/width)/np.pi)
        image[flags==0]=0
    return image


def layer(cache,images,box,values,flags,curve,*,display=None,unit_name=None):
    """Never infer support from the picture. Each sample has an independent flag."""
    vector=values.ndim==3
    shape=flags.shape
    display=values if display is None else display
    if (len(shape)!=2 or not all(shape) or values.dtype.kind!="f" or values.itemsize not in (4,8)
            or values.shape!=shape+((3,) if vector else ()) or flags.dtype!=np.uint8
            or flags.max()>=len(STATES) or not flags.any() or not np.isfinite(values).all()
            or values.shape!=display.shape or not np.isfinite(display).all()
            or not (0<=box[0]<box[2]<=SIZE[0] and 0<=box[1]<box[3]<=SIZE[1])):
        raise ValueError("Bad sculpt input grid")
    if vector:
        lengths=np.linalg.norm(values[flags>0],axis=1)
        if lengths.min()<.01:
            raise ValueError("Empty sculpt direction")
    png=bank.image(images,preview(display,flags,curve))
    tiles={}
    h,w=shape
    width=values.itemsize
    for y in range(0,h,BLOCK):
        for x in range(0,w,BLOCK):
            q=np.s_[y:y+BLOCK,x:x+BLOCK]
            status=flags[q]
            if not status.any():
                continue
            field=values[q].astype("<f"+str(width),copy=False)
            packed=base64.b64encode(status.tobytes()+field.tobytes()).decode("ascii")
            tiles[f"{x//BLOCK}-{y//BLOCK}"]=sealed(cache,dict(x=x,y=y,w=status.shape[1],h=status.shape[0],values=packed))
    return dict(image=png,box=list(box),size=[w,h],channels=3 if vector else 1,width=width,
                units=unit_name or ("direction" if vector else "metres"),tiles=tiles,
                counts=np.bincount(flags.ravel(),minlength=len(STATES)).tolist(),
                data=checksum(values),flags=checksum(flags))


def coverage(valid,domain,images):
    """Distinguish fit evidence, inference and measurements cut from the mesh."""
    if (valid.dtype!=bool or domain.dtype!=bool or valid.ndim!=2 or valid.shape!=domain.shape):
        raise ValueError("Check body and fit sample grids")
    category=np.select([valid&domain,domain,valid],[1,2,3],default=0).astype("uint8")
    palette=np.array([[0,0,0],[56,151,143],[255,192,80],[250,88,102]],"uint8")
    return dict(image=bank.image(images,palette[category]),size=list(valid.shape[::-1]),box=FULL,
                counts=np.bincount(category.ravel(),minlength=4).tolist(),data=checksum(category))


def layers(st,cache,images,maps):
    v=st.trial.view
    cam=v.camera
    data=st.solver.data
    shape=v.z.shape
    valid=v.valid
    chart=st.chart
    curve=table(v.z,valid)
    def record(values,mask,*,box=FULL,**kw):
        return layer(cache,images,box,values,mask.astype("uint8"),curve,**kw)
    def heights(h,mask):
        return record(h,mask,display=ray_height.decode(cam,h.astype(float)),unit_name="log metres")
    def slopes(n,values,flags,box=FULL):
        args={} if box==FULL else dict(size=SIZE,box=box)
        same,limited=ray_height.slopes(cam,n,shape,**args)
        if not np.array_equal(same,values):
            raise ValueError("Different directions from the actual height solve")
        return record(values,np.where(limited&(flags==1),3,flags),box=box,unit_name="chart")
    masks=dict(primary=valid.astype("uint8"),
               support=np.where(valid,1,np.where(v.foreground,2,0)),
               contact=np.where(st.contact,np.where(valid,1,2),0))
    first=masks["primary"]
    repeat=hollow.repeated_depth(st.solver,v)
    average,(scale,bias)=st.solver.average
    offsets=[data["pointmap"+str(i)] for i in (0,2,1,3)]
    if not np.array_equal(average,combine(offsets)[...,2]):
        raise ValueError("Different repeated observation")
    target=ray_height.encode(cam,np.where(valid,repeat,0.).astype(float)).astype("f")
    shifted=(target+.5*registration_bias(chart.z,target,valid)).astype("f")
    filled,n=complete(replace(chart,z=shifted))
    if (not np.array_equal(n[valid],chart.normal[valid]) or
            not np.array_equal(filled[valid],shifted[valid])):
        raise ValueError("Support changed a measured point")
    # Use the same functions, camera and cached arrays as hollow.assemble().
    primary,stamp=hollow.camera_fit.coupled.anchor(st,**hollow.camera_fit.OPTIONS["paired"])
    second,other=hollow.local.bounded(st)
    fitted=front.geometry(chart,st.contact,int((valid&~st.contact).sum()))
    def extend(z):
        return hollow.contact.fringe.extend(z,fitted.normal,st.contact,fitted.valid,fitted.camera.scale)
    def full(a):
        return np.ones(a.shape[:2],"uint8")
    print("Recording body inputs",flush=True)
    normal=dict(body=record(v.normal,first),chart=slopes(v.normal,chart.normal,first),
                support=record(n,masks["support"],unit_name="chart"),
                fingers=record(st.fine,first,unit_name="chart"))
    for name in ("normal1024","normal1536"):
        normal[name]=record(data[name],full(data[name]))
    normal["detail"]=slopes(data["normal1536"],st.detail.data["normal1536"],full(data["normal1536"]))
    depth=dict(body=record(v.z,first),repeat=record(repeat,first),chart=heights(chart.z,first),
               bias=heights(shifted,first),support=heights(filled,masks["support"]),
               integrated=heights(st.initial,masks["support"]),
               paired=heights(primary,masks["support"]),bounded=heights(second,masks["support"]),
               rim=heights(extend(primary),masks["contact"]),secondrim=heights(extend(second),masks["contact"]))
    for i in range(4):
        z=data["pointmap"+str(i)][...,2]
        depth["offset"+str(i)]=record(z,full(z),display=z.astype(float)*scale+bias,unit_name="model")
    print("Recording local rotations and slope conversions",flush=True)
    local={}
    for part,(field,turn,box) in st.fields.items():
        src=maps["items"][part]
        if box!=src["box"] or src["size"]!=list(field.shape[:2][::-1]):
            raise ValueError("Different local pixels")
        flags=full(field)
        row=record(field,flags,box=box)
        if row["image"]!=src["aligned"]:
            # The stored field is already unit length to float precision. A
            # second normalisation can move a channel across a rounding tie.
            if bank.image(images,byte(.5+.5*field))!=src["aligned"]:
                raise ValueError("Different rotated normal field")
            row["image"]=src["aligned"]
        local[part]=dict(rotation=row,localchart=slopes(field,st.windows[part][0],flags,box))
    return dict(normal=normal,depth=depth,local=local,curve=curve,coverage=coverage(valid,st.contact,images),
                camera=cam.record(),calibration=[float(scale),float(bias)],
                heights=[st.anchor["key"],stamp["key"],other["key"]])


def build(base=None):
    pin=read(base or HERE/"inspection-study.json")
    book=read_build(BANK,pin["report"])
    study=book["front"]
    maps=study["nativeMaps"]
    mesh=pin["methods"][pin["choice"]]["mesh"]
    if (pin["choice"]!="hinges" or maps["inspection"]["mesh"]!=mesh or
            "inputs" in maps or study["choice"]!=pin["choice"]):
        raise ValueError("Bind the viewer to one existing front")
    st=hollow.Front(Cache(front.DEST/"hollow",False))
    if (maps["photo"]!=st.pin["source"] or maps["samples"]!=st.pin["samples"] or
            st.trial.view.camera.record()!=study["optics"]["camera"]):
        raise ValueError("Different source, camera or sample run")
    cache,images=Cache(HOME,False),Cache(BANK,False)
    result=layers(st,cache,images,maps)
    count=result["depth"]["body"]["counts"][1]
    measured,support=result["depth"]["rim"]["counts"][1:3]
    checks=study["balance"][pin["choice"]]
    if (count!=checks["valid"] or count-measured!=checks["measuredMissing"]
            or measured+support!=int(st.contact.sum())):
        raise ValueError("Disagreement between the solver and exported surface")
    entry=dict(schema=1,photo=maps["photo"],samples=maps["samples"],mesh=mesh,
               block=BLOCK,states=STATES,**result)
    maps["inputs"]=entry
    def brief(q):
        return {k:v for k,v in q.items() if k not in ("tiles","image")}
    stats=dict(schema=1,photo=entry["photo"],samples=entry["samples"],mesh=mesh,
               source=pin["report"],heights=result["heights"],counts=dict(primary=count,
               measured=measured,inferred=support,cut=count-measured),states=STATES)
    stats["coverage"]=brief(result["coverage"])
    for name in ("normal","depth"):
        stats[name]={k:brief(q) for k,q in result[name].items()}
    stats["local"]={part:{k:brief(q) for k,q in data.items()} for part,data in result["local"].items()}
    return dict(pin,report=sealed(images,book)),stats


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    cli.add_argument("--cache-parent",action="store_true",help="Use a draft inspection until the report is pinned")
    args=cli.parse_args()
    pin,stats=build(front.DEST/"inspection-study.json" if args.cache_parent else None)
    for name,value in ((PIN,pin),(SUMMARY,stats)):
        if args.check:
            if read(HERE/name)!=value:
                raise ValueError("Different sculpt field record in "+name)
        else:
            atomic(front.DEST/name,encode(value))
    print("http://127.0.0.1:5204/sculpt/?walk="+pin["report"]+"&run="+pin["choice"])
    print(stats["counts"])
