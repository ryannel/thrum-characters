"""Audit one-pixel and two-pixel slopes on raw, paired and four-pass depths.

All passes use the same source. Only estimates of the same ray are averaged.
A centred derivative jumps over the middle sample. Test a real triangle too.
"""
import argparse
from functools import lru_cache

import numpy as np

from h3_front_observe import (angle, unit, distribution, interior, HERE, RUN, read, encode, atomic)
from h3_front_resolution import (resize, register, original, summary, direct, unpad,
                                 energy, reversed_edges)
import h3_native_audit as full
import h3_window_audit as local
import h3_native_phases as sweep
import h3_window_phases as repeat
from h3 import digest

PIN=HERE/"front-phases.json"
BANK=full.worker.FOLDER
SIZES=(1024,1536,2048)


@lru_cache(maxsize=1)
def files():
    base=full.receipt()
    hf=sweep.check(BANK/"phases",base)
    return dict(base["items"],**hf["items"])


def phase(h,dx,mirror=False):
    if h not in SIZES or dx not in (0,1,2,3) or mirror and h==1024:
        raise ValueError("Check offset and grid")
    if h==1024:
        return unpad("pointmap5_"+("dx"+str(dx) if dx else "fp32"))
    name=f'hf_pointmap_{h}_{"flip" if mirror else "frame"}{dx}0'
    if dx%2==0:
        return full.array(name)
    left,right=files()[name]["pad"]
    a=np.load(BANK/"phases"/(name+".npy"),allow_pickle=False,mmap_mode="r")
    return a[:,left+dx:a.shape[1]-right+dx]


def combine(views):
    if len(views) not in (1,2,4) or any(t.shape!=views[0].shape for t in views):
        raise ValueError("Expected registered grids")
    if len(views)==1:
        return views[0]
    # Accumulate in double before storing the float32 estimate.
    acc=views[0].astype(float)
    for t in views[1:]:
        acc+=t
    return (acc/len(views)).astype("f")


def pointmap(h,mirror=False,count=4):
    return combine([phase(h,k,mirror) for k in (0,2,1,3)[:count]])


def normals(h,mirror=False):
    if h==1024:
        if mirror:
            raise ValueError("No matching mirrored control")
        return direct("5_fp32")[1]
    return full.fields(f"hf{h}pair",mirror)[1]


def window_z(part,context=False,count=4):
    """Rightmost three columns lack common support and never enter a test."""
    name="contextz" if context else "z"
    views=[local.array(part,name)]
    for dx in (2,1,3)[:count-1]:
        k=name+str(dx)
        a=(np.load(BANK/"odd"/f"{part}_{k}.npy",allow_pickle=False,mmap_mode="r")
              if dx%2 else local.array(part,k))
        views.append(a[:,dx:])
    out=views[0].copy()
    stop=out.shape[1]-3
    out[:,:stop]=combine([a[:,:stop] for a in views])
    return out


def forward(z,scale):
    """Normal of the triangle with the horizontal and vertical forward edges."""
    if z.ndim!=2 or scale<=0:
        raise ValueError("Check height map and pixel scale")
    dx=np.diff(z,axis=1,append=z[:,-1:])
    dy=np.diff(z,axis=0,append=z[-1:])
    return unit(np.dstack((-scale*dx,scale*dy,np.ones_like(z))))


def slope_statistics(z,n,scale,core,*,original_n=None):
    """All four incident right triangles guard against selecting a favourable diagonal."""
    if core.dtype!=bool or core.shape!=z.shape or n.shape!=z.shape+(3,) or not scale>0:
        raise ValueError("Need registered fields")
    y,x=np.nonzero(core)
    if not len(x) or min(x.min(),y.min(),len(z)-1-y.max(),z.shape[1]-1-x.max())<1:
        raise ValueError("Missing neighbour")
    a=z[y,x].astype(float)
    b=z[y,x+1].astype(float)
    c=z[y+1,x].astype(float)
    d=z[y+1,x+1].astype(float)
    h=[(a-b)*scale,(z[y,x-1]-a)*scale]
    v=[(c-a)*scale,(a-z[y-1,x])*scale]
    one=np.ones_like(a)
    def direction(i,j):
        return unit(np.column_stack([i,j,one]))
    def dist(p):
        return distribution(angle(p,n[core]))
    tri=direction(h[0],v[0])
    centre=direction((h[0]+h[1])*.5,(v[0]+v[1])*.5)
    heights=np.abs(a-b-c+d)*250
    result=dict(centred=dist(centre),triangle=dist(tri),
                other=[dist(direction(h[i],v[j])) for i,j in [(0,1),(1,0),(1,1)]],
                mixedQuarterMm=np.percentile(heights,[50,95]).round(6).tolist())
    if original_n is not None:
        result["toOriginal"]=distribution(angle(tri,original_n[core]))
    return result


def frame(h):
    v=original().view
    n=normals(h)
    core=resize(interior(v.valid,8),n.shape[:2])
    scale=v.camera.scale*h/len(v.z)
    ref=resize(v.normal,core.shape)
    out={}
    for count in (1,2,4):
        xyz=pointmap(h,count=count)
        z=xyz[:,:,2]
        (k,b),diff=register(z,v)
        aligned=z.astype(float)*k+b
        row=slope_statistics(aligned,n,scale,core,original_n=ref)
        row.update(fit=[round(float(t),9) for t in (k,b)],held=diff,diagonal=energy(z,core),
                   x=reversed_edges(xyz[:,:,0],core),tangents=full.tangent_check(xyz,n,core))
        if h>1024 and count==4:
            flip=pointmap(h,True)[:,::-1,2]
            (gain,bias),_=register(flip,v)
            other=flip.astype(float)*gain+bias
            row["mirrorDepth"]=summary((other-aligned)[core])
            row["mirrorTriangle"]=distribution(angle(forward(aligned,scale)[core],
                                                      forward(other,scale)[core]))
        out[str(count)]=row
        print(h,count,row["centred"]["median"],row["triangle"]["median"],
              row["x"]["reversed"],row["mixedQuarterMm"],diff["medianMm"],flush=True)
    return out


def window(part,box,valid):
    v=original().view
    n=local.array(part,"base")
    scale=v.camera.scale*full.SHAPE[1]/len(v.z)*len(valid)/(box[3]-box[1])
    target=full.sample(local.registered_depth(),box,valid.shape,full.SHAPE)
    core=local.core_pixels(valid)
    y,x=np.indices(valid.shape)
    held=core&((x//96+y//96)%2==1)
    out={}
    for count in (1,2,4):
        a=window_z(part,count=count)
        aligned,fit=local.fit_depth(a,target,core)
        row=slope_statistics(aligned,n,scale,held)
        row.update(**fit,diagonal=energy(a,core))
        if count==4:
            outer=local.expand(box)
            b=window_z(part,True)
            shrunk=local.in_box(b,outer,box,valid.shape)
            other,sec=local.fit_depth(shrunk,target,core)
            row.update(repeat=summary((aligned-other)[held]),context=sec)
        out[str(count)]=row
        print(part,count,row["centred"]["median"],row["triangle"]["median"],
              row["mixedQuarterMm"],fit["held"]["medianMm"],flush=True)
    return out


def report():
    earlier=read(local.PIN)
    if (full.receipt()["reports"]!=read(full.PIN)["receipts"]
            or digest(full.PIN)!=earlier["whole"] or full.PHOTO!=earlier["source"]
            or digest(local.BANK/"report.json")!=earlier["receipt"]):
        raise ValueError("Check prior receipts")
    files()
    crop=local.check(local.BANK)
    odd=repeat.check(BANK/"odd",crop)
    from h3_front_clean import check as verify
    from h3_front_resolution import FOLDER
    verify(FOLDER/"direct")
    return dict(schema=1,source=full.PHOTO,control=digest(local.PIN),
                inputs={k:digest(BANK/k/"report.json") for k in ("phases","odd")},
                versions=dict(sweep.versions(),**odd["versions"]),
                frame={str(h):frame(h) for h in SIZES},
                windows={k:window(k,b,valid) for k,b,_,__,valid in full.windows() if k in local.BOXES})


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args=cli.parse_args()
    evidence=report()
    if args.check:
        if evidence!=read(PIN):
            raise ValueError("Different phase measurements")
        print("Verified",PIN)
    else:
        atomic(RUN/PIN.name,encode(evidence))
