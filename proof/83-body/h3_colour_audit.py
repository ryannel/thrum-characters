"""What can pigment imprint on Orla's fixed front?

Use alternate predictions from numeric controls only. Never change coverage
in the source, publish a synthetic texture, or infer uncovered anatomy.
"""
from dataclasses import replace
import argparse

import numpy as np
from scipy import ndimage as ndi

from h3_colour import pigment
from h3_front_observe import (angle, unit, interior, distribution, front, HERE, RUN, read, encode, atomic, digest)
from h3_response_audit import (job, frame, directions, local, resize, summary, BANK)
from h3_front_transfer import body, range_field, complete
from h3_occlusion_audit import torso
from h3_detail_review import PIN as CANDIDATE
from depth.rays import face_geometry
import h3_front_branch as branch

PIN=HERE/"front-colour-response.json"


def patches(rgb):
    components,count=ndi.label(pigment(rgb))
    masks=[components==i for i in range(1,count+1) if (components==i).sum()>100]
    masks.sort(key=lambda m:(np.mean(np.nonzero(m)[0])>len(rgb)*.4,np.mean(np.nonzero(m)[1])))
    if len(masks)!=3:
        raise ValueError("Check front coverage")
    return dict(zip(("left","right","lower"),masks,strict=True))


def chord_indices(blue,valid,*,offset=10,width=3):
    """Common axial chords through the closest measured crossing of each pigment edge.

    A pair spans 2 * width - 1 pixels. Place two identical chords, one on
    either side of the crossing. Exclude contours that graze along the axis.
    """
    if blue.dtype!=bool or valid.dtype!=bool or blue.shape!=valid.shape or width<2 or offset<2*width:
        raise ValueError("Check masks and side controls")
    margin=offset+width
    phi=ndi.distance_transform_edt(blue)-ndi.distance_transform_edt(~blue)
    lines=[]
    for axis in (0,1):
        y,x=np.nonzero(np.diff(blue,axis=axis))
        if not len(x):
            continue
        sign=blue[y,x].astype(int)*2-1
        direction=np.eye(2,dtype=int)[axis]
        centres=np.column_stack([y,x])+direction*.5
        points=centres[:,None,:]+(direction*sign[:,None])[:,None,:]*(
            np.arange(-margin,margin)+.5)[None,:,None]
        coords=points.round().astype(int)
        inside=np.all((coords>=0)&(coords<blue.shape),axis=(1,2))
        coords=coords[inside]
        idx=tuple(coords.transpose(2,0,1))
        ok=valid[idx].all(axis=1)
        sides=blue[idx]
        ok&=sides[:,:margin].all(axis=1)&~sides[:,margin:].any(axis=1)
        phi_values=phi[idx]
        ok&=(phi_values[:,margin-4]-phi_values[:,margin+3])>5.7
        lines.append(coords[ok])
    if not lines or not any(len(item) for item in lines):
        raise ValueError("No complete crossings")
    return tuple(np.concatenate(lines).transpose(2,0,1))


def ridge(z,n,idx,*,width=3):
    """Extra change of direction and absolute height bow at the colour edge."""
    span=2*width-1
    v=n[idx]
    h=z[idx].astype(float)
    if h.shape[1]%2 or h.shape[1]<=2*span or n.shape!=z.shape+(3,):
        raise ValueError("Need equal flanks and consistent samples")
    offset=h.shape[1]//2-width
    select=[0,offset,2*offset]
    change=angle(v[:,:-span],v[:,span:])[:,select]
    deviation=(h[:,width-1:width+2*offset]+h[:,width:width+2*offset+1]
               -h[:,:-span]-h[:,span:])[:,select]*500.
    def stats(x):
        if not np.isfinite(x).all():
            raise ValueError("Nonfinite ridge")
        delta=x[:,1]-.5*(x[:,0]+x[:,2])
        return dict(medians=np.median(x,axis=0).round(5).tolist(),
                    edge90=round(float(np.percentile(x[:,1],90)),5),
                    paired=round(float(np.median(delta)),5))
    return dict(count=len(change),degrees=stats(change),absBowMm=stats(abs(deviation)),
                signedBowMm=stats(deviation))


def actual(photo):
    """First-hit triangle directions in the shipped hollow and the three original targets."""
    v=photo.view
    masks=patches(photo.rgb)
    train=interior(v.valid,8)&~pigment(photo.rgb)
    fields=dict(original=(v.z,v.normal),four=range_field(v),torso=torso(v,train)[:2])
    pin=read(CANDIDATE)["review"]
    item=branch.read_build(branch.BANK,pin["report"])["front"]["methods"][pin["run"]]
    _,mesh,_=branch.restore(item)
    hit,_,z=v.render(mesh.xyz,mesh.faces)
    if not np.array_equal(hit>=0,v.foreground):
        raise ValueError("Changed front projection")
    n=face_geometry(mesh.xyz,mesh.faces)[0][hit]
    fields["hollow"]=(z,n)
    valid=v.valid&(v.normal[:,:,2]>.5)
    out={}
    for part,blue in masks.items():
        idx=chord_indices(blue,valid)
        out[part]={key:ridge(a,b,idx) for key,(a,b) in fields.items()}
        if part=="lower":
            # Use a fixed common upper strip to separate the overlap between legs.
            top=idx[0].mean(axis=1)<953
            out["lowerTop"]={key:ridge(a,b,tuple(i[top] for i in idx)) for key,(a,b) in fields.items()}
        print(part,"hollow",out[part]["hollow"],flush=True)
    return dict(build=item["build"],checks=out)


def fitted_z(view,n,depth):
    """Run the same whole-body integration with only the sensor readings changed."""
    shape=view.z.shape
    z=resize(depth,shape).astype("f")
    directions=unit(resize(n,shape)).astype("f")
    complete_z,complete_n=complete(replace(view,z=z,normal=directions))
    result=body(view,complete_z,complete_n)
    if result.shape!=shape or not np.isfinite(result[view.foreground]).all():
        raise ValueError("Changed chart")
    return resize(result,depth.shape)


def compare_fields(z0,n0,h0,z,n,h,mask):
    if mask.dtype!=bool or mask.shape!=z0.shape or not mask.any():
        raise ValueError("Invalid common mask")
    out=dict(degrees=distribution(angle(n[mask],n0[mask])),
             depth=summary((z-z0)[mask]),integrated=summary((h-h0)[mask]))
    for key,t in (("depth",z-z0),("integrated",h-h0)):
        out[key]["signedMm"]=round(float(np.median(t[mask]))*1000,5)
    return out


def controls(photo):
    """Calibrate all range predictions away from every affected area on alternating blocks."""
    v=photo.view
    shape=(1024,682)
    core=resize(interior(v.valid,14),shape)
    ref=resize(v.z,shape)
    y,x=np.indices(shape)
    u,w,r=job.DISK
    distance=np.hypot(x-u,y-w)
    masks={key:resize(blue,shape) for key,blue in patches(photo.rgb).items()}
    blue=resize(pigment(photo.rgb),shape)
    dist=ndi.distance_transform_edt(~blue)
    far=core&(dist>50)&(distance>r+50)
    if (blue&(distance<r+8)).any() or not core[distance<=r].all():
        raise ValueError("Bad spot position")
    bands={"centre":distance<r*.5,"shoulder":(distance>=r*.5)&(distance<r-3),
           "edge":abs(distance-r)<=3,"outside":(distance>r+3)&(distance<r+12),
           "local":(distance>=r+12)&(distance<r+23)&(dist>10)}
    for key,mask in masks.items():
        m=ndi.distance_transform_edt(~mask)-ndi.distance_transform_edt(mask)
        bands[key+"Core"]=m<-4
        bands[key+"Edge"]=abs(m)<=3
        bands[key+"Around"]=(m>6)&(m<=12)
    bands["distant"]=far&((x//96+y//96)%2==1)
    def predict(k):
        n=directions(k)
        z,cal=local.fit_depth(frame(k)[:,:,2],ref,far)
        if cal["fit"][0]>=0.:
            raise ValueError("Reversed depth")
        return z,n,fitted_z(v,n,z),cal
    base=predict("base")
    rows={}
    for variant in ("tint","hard","fade"):
        current=predict(variant)
        scores={k:compare_fields(*base[:3],*current[:3],mask&core) for k,mask in bands.items()}
        rows[variant]=dict(fit=current[3],patches=scores)
        print(variant,[(k,scores[k]["degrees"]["median"],scores[k]["depth"]["medianMm"],
                        scores[k]["integrated"]["medianMm"]) for k in bands],flush=True)
    return dict(base=base[3],disk=list(job.DISK),far=int(far.sum()),tests=rows)


def report():
    job.check(BANK)
    photo=front()
    return dict(schema=1,source=job.PHOTO,control=digest(CANDIDATE),receipt=digest(BANK/"report.json"),
                measured=actual(photo),probes=controls(photo))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args=cli.parse_args()
    evidence=report()
    if args.check:
        if evidence!=read(PIN):
            raise ValueError("Changed colour response")
        print("Verified",PIN)
    else:
        atomic(RUN/PIN.name,encode(evidence))
