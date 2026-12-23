"""Audit disjoint depth pairs on the selected open front. Never refit the surface."""
import argparse

import numpy as np
from scipy import ndimage

import h3_front_sections as cuts
import h3_map_trace as provenance
from h3_front_limits import current, partition, areas, face_geometry, HERE, read, encode, atomic, front
from h3_front_resolution import resize, register
from h3_phase_audit import combine
from h3_profile_offsets import PAIRS

SUMMARY = "offset-agreement.json"
PIN = "offset-study.json"


def resample(field,valid,shape):
    """Use exactly the sensor support and pixel centres of the original observation."""
    if (valid.ndim!=2 or valid.dtype!=bool or field.shape!=valid.shape or
            not np.isfinite(field[valid]).all() or shape!=tuple(2*i for i in valid.shape)):
        raise ValueError("Check original and target sensor grids")
    weight = resize(valid.astype("f"),shape)
    values = resize(np.where(valid,field,0.).astype("f"),shape)
    return values/np.maximum(weight,1.e-5),weight


def readings(solver,shape,indices):
    """Calibrate once per set of offsets against the same original calibration blocks."""
    raw = combine([solver.data["pointmap"+str(i)] for i in indices])[...,2]
    base = solver.standard
    (scale,bias),_ = register(raw,base)
    first = resize(raw,base.z.shape).astype(float)*scale+bias
    direct = (resize(raw,shape).astype(float)*scale+bias).astype("f")
    matched,_ = resample(first,base.valid,shape)
    return direct,matched


def compare(z,first,second,angles,seen,valid,windows):
    """All scores include missing hits. Use the same thresholds as the front lock."""
    if not (z.shape==first.shape==second.shape==angles.shape==seen.shape==valid.shape
            and seen.dtype==valid.dtype==bool and not (seen&~valid).any()
            and all(np.isfinite(g[seen]).all() for g in (z,first,second,angles))):
        raise ValueError("Check surface and depth pair")
    a,b = z-first,z-second
    return {k:partition(a,b,angles,seen&m,valid&m) for k,m in windows.items() if (valid&m).any()}


def error(delta,mask):
    e = 1000.*np.abs(delta[mask].astype(float))
    return dict(count=len(e),absoluteMm=np.percentile(e,[50,95,100]).round(6).tolist(),
                within1=int(np.sum(e<=1.)))


def analyze():
    study = current("hinges")
    v,m = study.view,study.mesh
    solver = study.solver
    shape = v.z.shape
    visible = study.mask&v.valid
    normal = face_geometry(m.xyz,m.faces[study.hit[visible]])[0]@v.camera.R.T
    cosine = np.einsum("ij,ij->i",normal,v.normal[visible])
    angles = np.zeros_like(v.z)
    angles[visible] = np.degrees(np.arccos(cosine.clip(-1.,1.)))
    base = solver.standard
    original,mass = resample(base.z,base.valid,shape)
    if not np.allclose(original[v.valid],v.z[v.valid],rtol=0.,atol=1.e-7) or (mass[v.valid]<=.48).any():
        raise ValueError("The original grid uses different contributors")
    mean,matched = readings(solver,shape,(0,2,1,3))
    if not np.array_equal(mean,cuts.repeated_depth(solver,v)):
        raise ValueError("Changed the four-offset mean")
    direct,zero = readings(solver,shape,(0,))
    y,x = np.ogrid[:shape[0],:shape[1]]
    interior = (ndimage.distance_transform_edt(v.valid)>10)&((x//96+y//96)%2==1)
    conflict = visible&(np.abs(v.z.astype(float)-mean)>.002)
    windows = dict(areas(shape,study.fields),interior=interior,partial=mass<1.,full=mass==1.,
                   incompatible=conflict,compatible=visible&~conflict)
    def score(a,b):
        return compare(study.z,a,b,angles,visible,v.valid,windows)
    primary = score(v.z,mean)
    counts = read(HERE/"profile-checks.json")["fans"]["hinges"]["shift"]["parts"]
    if any(primary[k]!=r for k,r in counts.items()):
        raise ValueError("Different score at the original targets")
    stats = {name:dict(direct=error(direct-v.z,mask),matched=error(zero-v.z,mask),
                       change=error(mean-matched,mask))
             for name,mask in (("all",v.valid),("interior",interior),("partial",v.valid&(mass<1.)))}
    trials = {}
    for pair in PAIRS:
        a,b = [readings(solver,shape,row) for row in pair]
        name = "".join(map(str,pair[0]))
        trials[name] = dict(groups=[list(row) for row in pair],direct=score(a[0],b[0]),matched=score(a[1],b[1]))
        if name=="02":
            even,odd = a[1],b[1]
    # The worst *original* depth error defines the location. No phase may choose its own site.
    j,i = np.unravel_index(np.argmax(np.where(visible,abs(study.z-v.z),-1)),shape)
    fields = dict(first=v.z,mean=mean,surface=study.z,matchedMean=matched,directZero=direct,
                  matchedZero=zero,even=even,odd=odd)
    site = dict(x=int(i),y=int(j),support=float(mass[j,i]),degrees=round(float(angles[j,i]),5),
                heightMm={k:round(float(r[j,i])*1000.,6) for k,r in fields.items()})
    result = dict(schema=1,**study.receipt,original=primary,matchedMean=score(v.z,matched),
                  route=stats,splits=trials,worst=site)
    trace = provenance.inspect(study,cuts.Cache(cuts.HOME,False))
    result["support"] = {k:v for k,v in trace.items() if k!="tiles"}
    return result,(v.valid,even,odd,mass,matched,trace)


def publish(summary,observations):
    """Extend the frame's private tiles with two registered heights and support."""
    base = read(HERE/"inputs-study.json")
    book = cuts.read_build(cuts.BANK,base["report"])
    study = book["front"]
    section = study["sections"]
    if (base["choice"]!="hinges" or section["mesh"]!=summary["mesh"] or section["photo"]!=summary["photo"]
            or study["samples"]!=summary["samples"] or section["block"]!=cuts.BLOCK):
        raise ValueError("Wrong front")
    valid,even,odd,mass,matched,trace = observations
    study["nativeMaps"]["inputs"]["trace"] = trace
    add_offsets(section,summary["splits"]["02"]["matched"],valid,even,odd,mass,matched)
    return dict(base,report=cuts.sealed(cuts.Cache(cuts.BANK,False),book))


def add_offsets(section,split,valid,even,odd,mass,matched):
    grid = section["grids"]["frame"]
    if list(valid.shape)!=grid["shape"] or int(valid.sum())!=grid["count"]:
        raise ValueError("Different range grid")
    cache,tiles = cuts.Cache(cuts.HOME,False),{}
    for key,token in grid["tiles"].items():
        tile = cuts.read_build(cuts.HOME,token)
        x,y,h,w = (tile[k] for k in ("x","y","h","w"))
        iy,ix = np.nonzero(valid[y:y+h,x:x+w])
        if (iy*w+ix).tolist()!=tile["index"]:
            raise ValueError("Different sample support")
        loc = iy+y,ix+x
        # Metres to micrometres. The mass has denominator sixteen at 2x.
        data = np.column_stack([even[loc]*1.e6,odd[loc]*1.e6,mass[loc]*16,matched[loc]*1.e6])
        old = np.asarray(tile["values"])
        if old.shape!=(len(iy),7) or not np.isfinite(data).all():
            raise ValueError("Check earlier range rows")
        values = np.column_stack((old[:,:-1],np.rint(data).astype(int),old[:,-1:]))
        tiles[key] = cuts.sealed(cache,dict(tile,values=values.tolist()))
    grid.update(tiles=tiles,offsets=True)
    section["offsets"] = {key:split[key] for key in ("all","incompatible","head","hand0","hand1","foot0","foot1")}


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    summary,observations = analyze()
    menu = publish(summary,observations)
    for name,value in ((SUMMARY,summary),(PIN,menu)):
        if args.check:
            if read(HERE/name)!=value:
                raise ValueError("Changed "+name)
        else:
            atomic(front.DEST/name,encode(value))
    print("http://127.0.0.1:5204/sculpt/?walk="+menu["report"]+"&run=hinges")
