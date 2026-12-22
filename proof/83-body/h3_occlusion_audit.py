"""Cross-check an overlap using other predictions from the same exposure.

Freeze traces before the test. The centre of a range edge is especially
sensitive to estimator resolution. Compare centres and flanks separately.
"""
import argparse
import cv2
import numpy as np

from h3_front_observe import front, interior, angle, unit, RAW, JOB, RUN, HERE, read, encode, atomic
from h3_front_resolution import resize
from h3_phase_audit import pointmap, normals
from h3_front_transfer import range_field, full
from h3_front_occlusion import tracks
import h3_front_branch as branch
import h3_occlusion_review as review
from depth.rays import face_geometry

PIN=HERE/"front-overlap.json"


def align(v,n,z,train):
    """One range scale and offset away from all detected traces. No angular fit."""
    fit=train&(n[:,:,2]>.05)
    a=np.column_stack([z[fit],np.ones(fit.sum())])
    b=v.z[fit].astype(float)
    if len(b)<100 or not np.isfinite(a).all():
        raise ValueError("Check whole-image range calibration")
    spec=np.linalg.lstsq(a,b,rcond=None)[0]
    for _ in range(3):
        w=(1+((a@spec-b)/.01)**2)**(-.25)
        spec=np.linalg.lstsq(a*w[:,None],b*w,rcond=None)[0]
    if spec[0]>=0.:
        raise ValueError("Expected positive away")
    return (z*spec[0]+spec[1]).astype('f'),n,dict(n=len(b),fit=spec.round(8).tolist())


def torso(v,train):
    """Use the archived 768 × 1,024 torso window on the registered centres."""
    base=RAW/JOB
    a,b,c,d=read(base/"fields.json")["regions"]["_crop"]["box"]
    y,x=np.indices(v.z.shape,dtype='f')
    u=((x+.5)*full.SHAPE[0]/v.z.shape[1]-a)*768/(c-a)-.5
    i=((y+.5)*full.SHAPE[1]/v.z.shape[0]-b)*1024/(d-b)-.5
    def at(f):
        return cv2.remap(f,u,i,cv2.INTER_LINEAR)
    with np.load(base/"fields.npz",allow_pickle=False) as raw:
        return align(v,unit(at(raw["normal_crop"])),at(raw["pointmap_crop"][:,:,2]),train)


def profile(v,path,z,n):
    """Strongest turn and step in a strip. Keep the two junctions separate."""
    y=np.arange(path.start+21,path.end-5)
    base=path.curve[y-path.start]
    x=np.rint(base[:,None]+np.arange(-7,8)).astype(int)
    valid=v.valid[y[:,None],x].all(axis=1)
    if not valid.any():
        raise ValueError("No crossing profile")
    y,x,base=y[valid],x[valid],base[valid]
    a=n[y[:,None],x,0]
    depth=z[y[:,None],x]
    dx=a[:,:-1]-a[:,1:]
    dz=np.diff(depth,axis=1)*path.side*1000
    j=np.arange(len(y))
    def peak(field):
        i=np.argmax(field,axis=1)
        offset=x[j,i]+.5-base
        return dict(median=round(float(np.median(field[j,i])),5),
                    shift=round(float(np.median(offset)),4),
                    absolute=round(float(np.median(abs(offset))),4),
                    p90=round(float(np.percentile(abs(offset),90)),4))
    return dict(rows=len(y),turn=peak(dx),step=peak(dz),
                spanMm=round(float(np.median(dz.sum(axis=1))),4),
                innerMm=round(float(np.median(dz[:,5:9].sum(axis=1))),4))


def domains(v,paths):
    y,x=np.indices(v.z.shape)
    distance=np.full(y.shape,np.inf)
    envelope=np.zeros(v.z.shape,bool)
    for t in paths:
        distance=np.minimum(distance,t.distance(x,y))
        envelope|=(y>=t.start+12)&(y<t.end-3)&(abs(t.signed(x,y))<14.)
    train=interior(v.valid,8)&((x//96+y//96)%2==0)&(distance>48)
    return train,dict(centre=envelope&(distance<3)&v.valid,
                       flanks=envelope&(distance>=3)&v.valid,
                       whole=(distance<14)&v.valid)


def compare(name,mesh,v,paths,areas,measurements):
    hit,_,z=v.render(mesh.xyz,mesh.faces)
    n=face_geometry(mesh.xyz,mesh.faces)[0][hit]
    shown=hit>=0
    scores={}
    for area,domain in areas.items():
        scores[area]={}
        if not shown[domain].all():
            raise ValueError("Missing original overlap")
        for key,(target,field,_) in measurements.items():
            dz=1000*np.abs(z[domain]-target[domain])
            err=angle(n[domain],field[domain])
            scores[area][key]=dict(n=len(dz),depthMm=round(float(np.median(dz)),4),
                                   outside20=int((dz>20).sum()),medianDeg=round(float(np.median(err)),4),
                                   outside25=int((err>25).sum()))
    print(name,[(k,r["depthMm"],r["medianDeg"]) for k,r in scores["centre"].items()],flush=True)
    return dict(scores=scores,profiles=[profile(v,t,z,n) for t in paths])


def report(pin):
    photo=front()
    v=photo.view
    z4,n0=range_field(v)
    curves=tracks(v,z4,n0)
    train,areas=domains(v,curves)
    fields=dict(original=(v.z,n0,None),four=(z4,n0,None))
    for height in (1536,2048):
        n=unit(resize(normals(height),v.z.shape))
        z=resize(pointmap(height)[:,:,2],v.z.shape)
        fields[str(height)]=align(v,n,z,train)
    fields["torso"]=torso(v,train)
    inputs={k:dict(fit=meta,profiles=[profile(v,t,z,n) for t in curves]) for k,(z,n,meta) in fields.items()}
    study=branch.read_build(branch.BANK,pin["report"])["front"]
    rows={}
    for name in ("three",*review.METHODS):
        item=study["methods"][name]
        original,mesh,_=branch.restore(item)
        rows[name]=dict(source=item["build"],glb=original["glb"],**compare(name,mesh,v,curves,areas,fields))
    return dict(schema=1,report=pin["report"],inputs=inputs,rows=rows)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args=cli.parse_args()
    evidence=report(read(review.PIN)["review"])
    if args.check:
        if evidence!=read(PIN):
            raise ValueError("Different overlap measurements")
    else:
        atomic(RUN/PIN.name,encode(evidence))
