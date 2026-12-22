"""Measure where pixel density helps an unchanged front. No spatial filtering.

Evaluate old and new fields in the same camera. The two unused windows
are still the only consistency checks, regardless of which input wins.
"""
import argparse
import numpy as np
from h3_front_observe import (angle, unit, interior, distribution, HERE, RUN, read, encode, atomic, digest)
from h3_front_resolution import resize, register, MIRROR, original, summary, field
from h3_phase_audit import (full, local, slope_statistics, pointmap, combine, reversed_edges, energy,
                            window_z, PIN as PHASES)
from h3_front_bias import centres, compare_spots, bend
from h3_local import sample
import h3_front_response as job

BANK=job.FOLDER/"returns"
PIN=HERE/"front-response.json"


def array(part,variant,task="normal",dx=0,dy=0):
    return np.load(BANK/f"{part}_{variant}_{task}_{dx}{dy}.npy",allow_pickle=False,mmap_mode="r")


def repeat():
    """Compare decoded float32 values independent of NumPy file layout."""
    result={}
    for task in ("normal","pointmap"):
        for dx in range(4 if task=="pointmap" else 1):
            key=task+"5_"+("dx"+str(dx) if dx else "fp32")
            first=field(key)
            current=array("frame","base",task,dx)
            result[key]=bool(np.array_equal(first,current))
    for part in job.PARTS:
        result[part]=bool(np.array_equal(local.array(part,"base"),array(part,"div1")))
    if not all(result.values()):
        raise ValueError(f"Float values differ on the same input {result}")
    return result


def unshift(a,dx,dy):
    """Undo a sensor offset. Unmatched bottom rows never enter a test."""
    if a.shape!=(1024,768,3) or not (0<=dx<4 and 0<=dy<4):
        raise ValueError("Check pointmap shape and offset")
    v=a[dy:,43+dx:725+dx]
    return np.pad(v,((0,dy),(0,0),(0,0)),mode="edge") if dy else v


def frame(variant,offsets=None):
    if offsets is None:
        offsets=[(i,0) for i in (0,2,1,3)]
    if not offsets or len(set(offsets))!=len(offsets):
        raise ValueError("A position can contribute once")
    result=np.zeros((1024,682,3),float)
    for dx,dy in offsets:
        a=array("frame",variant,"pointmap",dx,dy)
        result+=unshift(a,dx,dy)
    return (result/len(offsets)).astype("f")


def directions(variant="base",dy=0):
    return unit(unshift(array("frame",variant,"normal",0,dy),0,dy))


def shifts():
    v=original().view
    n=directions()
    core=resize(interior(v.valid,8),n.shape[:2])
    if core[-4:].any():
        raise ValueError("The subject touches a dropped row")
    core_scale=v.camera.scale*len(core)/len(v.z)
    pairs=dict(horizontal=[(i,0) for i in range(4)],vertical=[(0,i) for i in range(4)],
               square=[(i,j) for i in range(4) for j in range(4)])
    known=pointmap(1024)
    if not np.array_equal(known,frame("base",pairs["horizontal"])):
        raise ValueError("The four-pass control changed")
    reflection=frame("flip")[:,::-1]
    normal=directions("flip")[:,::-1]*MIRROR
    gain,bias=register(reflection[:,:,2],v)[0]
    target=gain*reflection[:,:,2].astype(float)+bias
    controls=dict(mirror=distribution(angle(normal[core],n[core])),
                  vertical=distribution(angle(directions(dy=2)[core],n[core])))
    scores={}
    for name,offsets in pairs.items():
        xyz=frame("base",offsets)
        z=xyz[:,:,2]
        (k,b),held=register(z,v)
        aligned=k*z.astype(float)+b
        row=slope_statistics(aligned,n,core_scale,core)
        row.update(positions=len(offsets),core=int(core.sum()),held=held,
                   reversed=reversed_edges(xyz[:,:,0],core),diagonal=energy(z,core),
                   mirror=summary((aligned-target)[core]),fit=[round(float(t),9) for t in (k,b)])
        scores[name]=row
        print(name,row["triangle"]["median"],row["mixedQuarterMm"],row["reversed"],row["mirror"],flush=True)
    return dict(normals=controls,depth=scores)


def crop_range(part,variant):
    estimates=[array(part,variant,"pointmap",dx)[:,dx:dx+765] for dx in (0,2,1,3)]
    return combine(estimates)


def raw_depth(part,box,native_fields,valid):
    """Hold the crop size constant for comparing full and reduced RGB."""
    v=original().view
    raw=pointmap(1024)[:,:,2]
    k,b=register(raw,v)[0]
    anchor=sample(raw,box,valid.shape,full.SHAPE)*k+b
    core=local.core_pixels(valid,12)
    pixels=len(core)*v.camera.scale*full.SHAPE[1]/(len(v.z)*(box[3]-box[1]))
    y,x=np.indices(valid.shape)
    test=core&((x//96+y//96)%2==1)
    if test[:,764:].any():
        raise ValueError("Unmeasured shifted border")
    rows={}
    for name in ("div8","div1"):
        data=crop_range(part,name) if name=="div8" else window_z(part)[:,:765]
        z,reg=local.fit_depth(data,anchor[:,:765],core[:,:765])
        if reg["fit"][0]>=0.:
            raise ValueError("Inverted range")
        q=slope_statistics(z,native_fields[name][:,:765],pixels,test[:,:765])
        rows[name]=dict(fit=reg,slope=q)
    return rows


def narrow(part,box,base,valid,context):
    """Test 1:1 centres on the same held rays. The tight mirror checks repeatability."""
    tiny=job.detail(box)
    shape=(1024,768)
    target=unit(array(part,"tight"))
    flip=unit(array(part,"mirror")[:,::-1]*MIRROR)
    def sub(field):
        return local.in_box(field,box,tiny,shape)
    mask=local.core_pixels(sub(valid.astype("f"))>.999,16)
    old=unit(sub(base))
    control=unit(sub(context))
    rows={}
    for name,pred in (("normal",old),("tight",target)):
        rows[name]=dict(context=local.compare(control,pred,mask),
                        sites=full.probes(pred,tiny,part))
        print(part,name,"native",rows[name]["context"]["post"]["median"],
              rows[name]["context"]["chords"]["2"],rows[name]["sites"],flush=True)
    view=original().view
    whole=pointmap(1024)[:,:,2]
    k,b=register(whole,view)[0]
    anchor=sample(whole,tiny,shape,full.SHAPE)*k+b
    y,x=np.indices(shape)
    test=mask&((x//96+y//96)%2==1)
    data=crop_range(part,"tight")
    z,fit=local.fit_depth(data,anchor[:,:765],mask[:,:765])
    scale=view.camera.scale*full.SHAPE[1]/len(view.z)
    if fit["fit"][0]>=0 or test[:,764:].any():
        raise ValueError("Check tight range calibration and support")
    return dict(candidates=rows,repeat=local.compare(flip,target,mask),box=tiny,
                depth=dict(fit=fit,slope=slope_statistics(z,target[:,:765],scale,test[:,:765])))


def windows():
    from h3_phase_audit import normals
    images={f"frame{h}":normals(h) for h in (1024,1536,2048)}
    result={}
    selected=centres()
    for part,box,_,__,valid in full.windows():
        if part not in job.PARTS:
            continue
        if tuple(box)!=job.BOXES[part] or valid.shape!=(1024,768):
            raise ValueError("Window changed")
        ctx=unit(local.in_box(local.array(part,"context"),local.expand(box),box,valid.shape))
        flip=unit(local.array(part,"mirror")[:,::-1]*MIRROR)
        fields={f"div{d}":unit(array(part,f"div{d}")) for d in job.DIVISORS}
        wide={name:full.in_window(data,box,valid.shape) for name,data in images.items()}
        rows={}
        for name,pred in {**wide,**fields}.items():
            first=local.compare(ctx,pred,valid)
            second=local.compare(flip,pred,valid)
            row=dict(context=first,mirror=second,sites=full.probes(pred,box,part))
            if part=="head":
                row["spots"]=compare_spots(bend(pred),selected)
            rows[name]=row
            print(part,name,first["pre"]["median"],first["post"]["median"],
                  first["chords"]["2"],second["chords"]["2"],row["sites"],flush=True)
        result[part]=dict(box=box,candidates=rows,depth=raw_depth(part,box,fields,valid),
                          detail=narrow(part,box,fields["div1"],valid,ctx))
    if set(result)!=set(job.PARTS):
        raise ValueError("Missing controls")
    return result


def report():
    rec=job.check(BANK)
    job.verify_boxes()
    from h3_phase_audit import (files, BANK as prior, repeat as odd)
    files()
    crop=local.check(local.BANK)
    odd.check(prior/"odd",crop)
    before=read(PHASES)
    if (before["source"]!=job.PHOTO or before["control"]!=digest(local.PIN) or
            any(digest(prior/name/"report.json")!=stamp for name,stamp in before["inputs"].items()) or
            digest(local.BANK/"report.json")!=read(local.PIN)["receipt"]):
        raise ValueError("Restore the phase controls")
    return dict(schema=1,source=job.PHOTO,control=digest(PHASES),receipt=digest(BANK/"report.json"),
                count=len(rec["items"]),versions=rec["versions"],repeat=repeat(),shifts=shifts(),
                windows=windows())


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args=cli.parse_args()
    evidence=report()
    if args.check:
        if evidence!=read(PIN):
            raise ValueError("Changed pixel response")
        print("Verified",PIN)
    else:
        atomic(RUN/PIN.name,encode(evidence))
