"""What reaches the actual triangles on the original camera?

Controls are re-estimates of the same pixels. The wider window and reflection
are not input to any fit. They are consistency checks, not independent views.
Use one alignment per check array, shared by every method. Score missed rays.
"""
import argparse
from functools import lru_cache

import numpy as np
from h3_front_observe import angle, unit, distribution, calibrate, HERE, RUN, read, encode, atomic
from h3_front_resolution import variation, MIRROR, summary
from h3_front_bias import bend, centres, contrast, compare_spots
from h3_phase_audit import local, full
from h3_review_detail import crop_camera, raster
from h3_transfer_review import BANK, PIN as TRIALS, prior, transfer, read_build, digest, HOME
from depth.rays import face_geometry

PIN=HERE/"front-details.json"


def direction_score(predicted,target,domain,seen):
    """Treat every miss as a failure even at the edge of a finger."""
    if (predicted.shape!=target.shape or predicted.shape!=domain.shape+(3,)
            or seen.shape!=domain.shape or domain.dtype!=bool or seen.dtype!=bool):
        raise ValueError("Check common test grid")
    ok=seen&domain
    err=np.full(int(domain.sum()),180.)
    err[seen[domain]]=angle(predicted[ok],target[ok])
    return dict(distribution(err),missing=int((domain&~seen).sum()))


@lru_cache(maxsize=5)
def references(part):
    _,box,reference,_,mask=next(row for row in full.windows() if row[0]==part)
    wide=unit(local.in_box(local.array(part,"context"),local.expand(box),box,mask.shape))
    mirror=unit(local.array(part,"mirror")[:,::-1]*MIRROR)
    y,x=np.indices(mask.shape)
    core=local.core_pixels(mask,12)&((x//96+y//96)%2==1)
    # Both ends of the chord must belong to this same held-out block.
    inner=core&(x%96>=6)&(x%96<90)&(y%96>=6)&(y%96<90)
    controls={}
    for name,test in [("wide",wide),("mirror",mirror)]:
        matrix,fit=calibrate(reference,test,mask)
        controls[name]=(test,test@matrix.T,fit["rotvecDeg"])
    return box,core,inner,controls


def chord_record(predicted,target,domain,seen):
    """Report coverage for the change statistic separately from all-ray scores."""
    ends=domain&seen
    for axis in (0,1):
        for d in (-6,-2,2,6):
            ends&=np.roll(seen,d,axis=axis)
    return dict(centres=int(domain.sum()),usable=int(ends.sum()),
                short=variation(predicted,target,ends,pixels=2),
                long=variation(predicted,target,ends,pixels=6))


def sample_part(part,mesh,frame,directions):
    box,core,inner,controls=references(part)
    camera=crop_camera(frame,full.SHAPE,box,core.shape)
    hit,_,z=raster(camera.project(mesh.xyz),mesh.faces,*core.shape[::-1])
    seen=hit>=0
    predicted=np.where(seen[:,:,None],directions[hit],0.)
    out={}
    for name,(raw,aligned,rotation) in controls.items():
        out[name]=dict(raw=direction_score(predicted,raw,core,seen),rotation=rotation,
                       aligned=direction_score(predicted,aligned,core,seen))
        if name=="wide":
            out[name]["chords"]=chord_record(predicted,aligned,inner,seen)
    if part in ("head","hand0"):
        out["features"]=full.probes(predicted,box,part)
    if part=="head":
        selection=centres()
        if not local.core_pixels(seen,16)[selection].all():
            raise ValueError("Spot test clipped")
        excess=bend(predicted)
        zm=z.astype(float)
        relief=(.25*contrast(zm,6)-contrast(zm,3))*1.e6
        out["spots"]=dict(bend=compare_spots(excess,selection),um=compare_spots(relief,selection))
    return out


def evaluate(method,item,v,corrected):
    record=read_build(HOME,item["build"])
    frame,=record["frames"]
    if (any(frame[k]!=x for k,x in v.record().items()) or
            record["inputs"]!={prior.JOB:full.PHOTO} or record["settings"]["method"]!=method):
        raise ValueError("Mismatched control")
    mesh=prior.read_mesh(HOME,record)
    directions=face_geometry(mesh.xyz,mesh.faces)[0]@v.camera.R.T
    h,_,z=v.render(mesh.xyz,mesh.faces)
    valid=v.valid
    shown=valid&(h>=0)
    dz=z[shown]-corrected[shown]
    def counts(error):
        return [int((np.abs(error)<=k).sum()) for k in prior.quality.DEPTH]
    if counts(z[shown]-v.z[shown])!=item["depth"]:
        raise ValueError("Different original measurements")
    windows={k:sample_part(k,mesh,frame,directions) for k in local.BOXES}
    rates=[]
    for box in windows.values():
        r=box["wide"]["aligned"]
        rates.append(round(100*r["within5"]/r["count"],2))
    print(method,counts(dz),rates,flush=True)
    return dict(build=item["build"],glb=record["glb"],original=item["depth"],
                corrected=dict(valid=int(valid.sum()),missing=int((valid&~shown).sum()),
                               depth=counts(dz),covered=summary(dz)),
                bends=record["stats"]["bends"],regions=windows)


def report(pin):
    photo=prior.front()
    front=read_build(BANK,pin["report"])["front"]
    v=photo.view
    corrected,_=transfer.range_field(v)
    results={name:evaluate(name,front["methods"][name],v,corrected) for name in front["order"]}
    return dict(schema=1,source=full.PHOTO,report=pin["report"],rows=results)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args=cli.parse_args()
    evidence=report(read(TRIALS))
    if args.check:
        if evidence!=read(PIN):
            raise ValueError("Different consistency evidence")
        print("Verified",PIN)
    else:
        atomic(RUN/PIN.name,encode(evidence))
