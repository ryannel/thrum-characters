"""Audit direction fitting and a second pair of occlusions on the front."""
import argparse
from pathlib import Path
import numpy as np
from h3_front_observe import HERE, RUN, front, atomic, read, encode, digest, angle
from h3_front_transfer import range_field
import h3_front_branch as branch
import h3_occlusion_audit as check
import h3_detail_review as detail
import h3_front_folds as folds
from raster import raster
from depth.rays import face_geometry

PIN=HERE/"front-folds.json"
METHODS=dict(
    angular=("Arm angles","Fit triangle directions on each side of the upper arm. Same cut, camera and face as Limit · 4×.",False,False),
    continuous=("Keep joined","Refit the lower chest and torso continuously with the same input depth and normal estimates.",True,False),
    folds=("Four edges","Keep the torso behind the chest where colour and depth both show an edge. Rotate to inspect the open boundaries.",True,True)
)


def solve(photo,item,lower,separate):
    row,mesh,support=branch.restore(item)
    if row["settings"]["method"]!="three":
        raise ValueError("Check opening exposure")
    v=photo.view
    model,support,info=folds.fit(photo,mesh,support,*range_field(v),
                                  angular_fit=True,lower=lower,separate=separate)
    result,support,heights,features=detail.solver.refine(v,model,support,factor=4,limit=21.,length=.004)
    info.update(features=features)
    return result,support,heights,info


def signature():
    return dict(control=detail.parent.source.base_code(),code=digest(Path(__file__)),
                detail=digest(Path(detail.solver.__file__)),split=digest(Path(folds.fold.__file__)),
                folds=digest(Path(folds.__file__)))


def generate():
    prior=branch.previous()
    photo=front()
    baseline=branch.read_build(branch.BANK,read(detail.PIN)["review"]["report"])["front"]
    original=branch.read_build(branch.BANK,read(detail.parent.source.PIN)["review"]["report"])["front"]
    methods={k:baseline["methods"][k] for k in ("previous","bounded")}
    cache=branch.Cache(branch.HOME,False)
    for k,(label,note,lower,separate) in METHODS.items():
        methods[k]=branch.derive(cache,photo,k,original["methods"]["three"],signature(),label,note,
            lambda p,item:solve(p,item,lower,separate))
    return branch.pack(prior,methods,"folds")


def domains(photo,z,n):
    v=photo.view
    paths=folds.fold.tracks(v,z,n)
    spans=folds.crossings(v,photo.rgb,z)
    train,areas=check.domains(v,paths)
    y,x=np.indices(v.z.shape)
    dist=np.minimum.reduce([t.distance(x,y) for t in spans])
    arm=np.minimum.reduce([t.distance(x,y) for t in paths])
    train&=dist>48
    masks=dict(arms=areas["centre"],lower=(dist<3)&v.valid,
               armBand=(arm<28)&v.valid,lowerBand=(dist<14)&v.valid)
    return masks,check.torso(v,train)


def score(d,n,target,axes,area):
    err=angle(n[area],axes[area])
    diff=1000*np.abs(d[area]-target[area])
    return dict(n=len(err),within5=int((err<=5).sum()),outside10=int((err>10).sum()),
                outside25=int((err>25).sum()),outside20=int((diff>20).sum()),
                medianDeg=round(float(np.median(err)),4),medianMm=round(float(np.median(diff)),4))


def compare(pin):
    photo=front()
    v=photo.view
    z4,n0=range_field(v)
    masks,(zt,nt,calibration)=domains(photo,z4,n0)
    methods=branch.read_build(branch.BANK,pin["report"])["front"]["methods"]
    rows={}
    base=None
    native=None
    for name in ("bounded",*METHODS):
        row,mesh,support=branch.restore(methods[name])
        k=int(v.foreground.sum())
        if np.count_nonzero(support[k:]):
            raise ValueError("Unsupported points counted as samples")
        hit,_,d=v.render(mesh.xyz,mesh.faces)
        if not np.array_equal(hit>=0,v.foreground):
            raise ValueError("Changed registered silhouette")
        n=face_geometry(mesh.xyz,mesh.faces)[0][hit]
        cam=v.camera.resample(8448/v.z.shape[0])
        mask=raster(cam.project(mesh.xyz),mesh.faces,5632,8448)[0]>=0
        if native is None:
            native=mask
            base=(d,n,support[:k])
        far=v.valid.copy()
        far[505:688]=False
        if (not np.array_equal(native,mask) or not np.array_equal(base[0][far],d[far]) or
                not np.array_equal(base[1][far],n[far]) or not np.array_equal(base[2],support[:k])):
            raise ValueError("Native hits, a distant measurement or the support changed")
        checks={key:dict(original=score(d,n,v.z,n0,domain),torso=score(d,n,zt,nt,domain))
                for key,domain in masks.items()}
        rows[name]=dict(source=methods[name]["build"],glb=row["glb"],checks=checks,
                        original=score(d,n,v.z,n0,v.valid),native=int(mask.sum()),bends=row["stats"]["bends"])
        print(name,rows[name]["original"],flush=True)
    return dict(torso=calibration,rows=rows)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args=cli.parse_args()
    if args.check:
        evidence=read(PIN)
        pin=evidence["review"]
        branch.verify(pin)
        if compare(pin)!=evidence["measurements"]:
            raise ValueError("Different overlap measurements")
    else:
        pin=generate()
        atomic(RUN/"folds-draft.json",encode(pin))
        atomic(RUN/PIN.name,encode(dict(schema=1,review=pin,measurements=compare(pin))))
    print("http://127.0.0.1:5204/sculpt/?walk="+pin["report"]+"&run=folds&before=1&versus=bounded")
