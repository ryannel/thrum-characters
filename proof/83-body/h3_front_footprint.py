"""What can a perfect low-resolution observation say at an occlusion?

Only render the reloaded candidate. Do not edit the photograph, its predicted
fields, a camera or a mesh. Panel A is the actual front measurement. Panel B
is a forward simulation with known depths, so it can reveal interpolation
error even for a perfect surface. It is not a new quality gate.
"""
import argparse
from pathlib import Path

import numpy as np
from h3_front_observe import (angle, front, atomic, read, encode, digest, RUN, HERE, unit)
from h3_front_resolution import original,resize,register
from h3_phase_audit import pointmap
from h3_front_transfer import range_field
from h3_folds_review import PIN as BASE,domains
import h3_front_branch as branch
from depth.rays import face_geometry
from raster import raster

PIN=HERE/"front-footprint.json"


def accumulate(hit,depth,directions,n):
    """Mean of the covered sample rays only. A hole carries no weight."""
    h,w=hit.shape
    if (n<1 or h%n or w%n or hit.shape!=depth.shape or directions.shape[1:]!=(3,)
            or not len(directions) or not np.issubdtype(hit.dtype,np.integer)
            or np.any((hit<-1)|(hit>=len(directions))) or not np.isfinite(directions).all()):
        raise ValueError("Check ray grid and triangle table")
    fg=hit>=0
    if not np.isfinite(depth[fg]).all():
        raise ValueError("Nonfinite surface")
    def total(v):
        return v.reshape(h//n,n,w//n,n).sum(axis=(1,3),dtype=float)
    count=total(fg)
    z=total(np.where(fg,depth,0.))/np.maximum(count,1.)
    normals=unit(np.stack([total(np.where(fg,k[hit],0.)) for k in directions.T],axis=-1))
    return (count>0),z,normals


def observe(camera,shape,mesh,directions,n):
    """Regular n by n samples of each pixel footprint at its true offset."""
    h,w=shape
    if not 1<=n<=6:
        raise ValueError("Check sampling factor")
    c=camera.resample(n)
    hit,_,depth=raster(c.project(mesh.xyz),mesh.faces,w*n,h*n)
    return accumulate(hit,depth,directions,n)


def reconstruct(depth,normal,valid,shape):
    """Reproduce the exact pixel-centre registration used by read_photo."""
    if depth.shape!=valid.shape or normal.shape!=(*valid.shape,3):
        raise ValueError("Check channels")
    def up(v):
        return resize(v.astype("f"),shape)
    mass=up(valid)
    def field(a):
        return up(np.where(valid,a,0.))/np.maximum(mass,1.e-5)
    z=field(depth)
    n=unit(np.stack([field(ax) for ax in normal.transpose(2,0,1)],axis=-1))
    return (mass>.48),z,n


def numbers(z,n,a,b,domain,seen):
    ok=domain&seen
    if not ok.any():
        raise ValueError("No visible rays")
    d=np.abs(z[ok].astype(float)-a[ok])*1000
    t=angle(n[ok],b[ok])
    return dict(n=int(domain.sum()),missing=int((domain&~seen).sum()),
                mm1=int((d<=1).sum()),deg5=int((t<=5).sum()),
                mm20=int((d>20).sum()),deg25=int((t>25).sum()),
                mm=np.percentile(d,[50,95,100]).round(4).tolist(),
                deg=np.percentile(t,[50,95,100]).round(4).tolist())


def inspect(hi,lo,mesh,regions,z4,low4,store=None):
    """Use the registered camera as authority, even for the half-grid pass."""
    if tuple(np.array(lo.z.shape)*2)!=hi.z.shape:
        raise ValueError("Expected the two archived sampling grids")
    cam=hi.camera.resample(.5)
    dirs=face_geometry(mesh.xyz,mesh.faces)[0]@hi.camera.R.T
    hit,_,z=hi.render(mesh.xyz,mesh.faces)
    n=dirs[hit]
    if not np.array_equal(hit>=0,hi.foreground):
        raise ValueError("Wrong front silhouette")
    support,a,b=reconstruct(lo.z,lo.normal,lo.valid,hi.z.shape)
    if (not np.array_equal(hi.valid,support&hi.foreground)
            or not np.array_equal(a[hi.valid],hi.z[hi.valid])
            or np.max(np.abs(b[hi.valid]-hi.normal[hi.valid]))>2.e-6):
        raise ValueError("Different high-resolution registration")
    masks={"full":hi.valid,**{k:regions[k]&hi.valid for k in ("arms","lower","armBand")}}
    def score(m,d,axes):
        return {key:dict(raw=numbers(d,axes,hi.z,hi.normal,r,m),
                         four=numbers(d,axes,z4,hi.normal,r,m),
                         self=numbers(d,axes,z,n,r,m)) for key,r in masks.items()}
    row=dict(direct=score(hit>=0,z,n))
    predicted={}
    for k in (1,2,4):
        # A two by two grid exactly reuses the registered camera's rays.
        seen,d,axes=observe(cam,lo.z.shape,mesh,dirs,k)
        native=dict(raw=numbers(d,axes,lo.z,lo.normal,lo.valid,seen),
                    four=numbers(d,axes,low4,lo.normal,lo.valid,seen))
        ok,photo,direction=reconstruct(d,axes,seen&lo.valid,hi.z.shape)
        item=dict(native=native,registered=score(ok,photo,direction))
        large=hi.valid&(np.abs(hi.z-z)>.020)
        alias=hi.valid&ok&(np.abs(photo-z)>.020)
        item["common"]=int((large&alias).sum())
        item["opposite"]=int((large&alias&((photo-z)*(hi.z-z)<0)).sum())
        predicted[k]=alias
        row[str(k)]=item
        if store is not None and k==4:
            store.update(z=z,n=n,seen=ok,patch=photo,normal=direction)
        print(k,native["raw"]["n"],native["raw"]["missing"],
              [item["registered"]["full"][group]["mm20"] for group in ("raw","four","self")],
              item["common"],item["opposite"],flush=True)
    row["coincidence"]=dict(atAll=int((large&predicted[1]&predicted[2]&predicted[4]).sum()),
                            atEitherDense=int((large&(predicted[2]|predicted[4])).sum()),
                            atBothDense=int((large&predicted[2]&predicted[4]).sum()))
    return row


def report(store=None):
    photo=front()
    v=photo.view
    lo=original().view
    z4,n=range_field(v)
    raw=pointmap(1024)[:,:,2]
    (k,b),_=register(raw,lo)
    # The unpadded FP32 sensor keeps all 1,024 rows. The archived native
    # comparison uses 1,023. Register both by pixel centres, without cropping.
    low4=resize(raw,lo.z.shape).astype(float)*k+b
    regions,_=domains(photo,z4,n)
    source=read(BASE)["review"]["report"]
    item=branch.read_build(branch.BANK,source)["front"]["methods"]["folds"]
    rec,mesh,_=branch.restore(item)
    result=inspect(v,lo,mesh,regions,z4,low4,store)
    return dict(schema=1,build=item["build"],mesh=rec["glb"],source=source,
                script=digest(Path(__file__)),rows=result)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args=cli.parse_args()
    data=report()
    if args.check:
        if data!=read(PIN):
            raise ValueError("Different sampling evidence")
    else:
        atomic(RUN/PIN.name,encode(data))
