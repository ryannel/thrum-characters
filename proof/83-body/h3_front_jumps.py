"""An alarm for a systematic depth jump unsupported by measured directions.

Use this only at a known painted boundary. An alert requests inspection.
The optional re-fit is a counterfactual on a synthetic test patch. Never
override the observed colour, original scores or a real occlusion.
"""
from dataclasses import replace
import argparse

import numpy as np
from scipy import ndimage, sparse
from scipy.sparse.linalg import spsolve

from h3_front_observe import front, read, encode, atomic, RUN, HERE, digest
from h3_front_transfer import range_field, complete, unit, resize, body
from h3_colour_audit import chord_indices, patches, PIN as BASE
from h3_response_audit import job, BANK, frame, directions

PIN=HERE/"front-jumps.json"


def excess(z,n,scale,idx,*,span=8):
    """Signed disagreement from inside to outside along the measured chord.

    An even span requires two symmetric placements about a half-pixel
    crossing. Using a multiple of four keeps endpoints in the same decoder
    phase. Compare actual altitude change with the sum of normal slopes.
    """
    if (not scale>0 or z.shape+(3,)!=n.shape or span<4 or span%4 or
            len(idx)!=2 or idx[0].ndim!=2 or idx[0].shape!=idx[1].shape or
            idx[0].shape[1]%2 or idx[0].shape[1]<span+2):
        raise ValueError("Check normals, calibration and crossing span")
    a=(idx[0].shape[1]-span)//2
    values=[]
    for start in (a-1,a):
        q=tuple(i[:,start:start+span+1] for i in idx)
        axes=n[q].astype(float)
        dx,dy=(np.diff(i,axis=1) for i in q[::-1])
        if (np.any(abs(dx)+abs(dy)!=1) or np.any(axes[:,:,2]<=0)
                or not np.isfinite(axes).all() or not np.isfinite(z[q]).all()):
            raise ValueError("Invalid ray or direction")
        g=axes[:,1:]+axes[:,:-1]
        desired=(dy*g[:,:,1]-dx*g[:,:,0])/g[:,:,2]
        actual=np.diff(z[q].astype(float),axis=1)*scale
        values.append(np.sum(actual-desired,axis=1)/scale)
    return 500.*(values[0]+values[1])


def inspect_patch(z,n,scale,mask,valid):
    """Do most eligible crossings have the same unexplained step over 1 mm?"""
    idx=chord_indices(mask,valid)
    d=excess(z,n,scale,idx)
    counts=[int((d<-1.).sum()),int((d>1.).sum())]
    if len(d)<32:
        status="unresolved"
    elif max(counts)>=.75*len(d):
        status="inspect"
    else:
        status="no coherent step"
    return dict(status=status,n=len(d),beyondMm=counts,mm=np.percentile(d,[10,50,90]).round(5).tolist())


def hypothesis(v,z,n,h,mask,*,reach=.014):
    """Drop the range term only inside the marked area and keep a fixed exterior.

    Solve a correction to the original heights at the same vertices. Retain
    individual slopes, ramp depth confidence on the outside and never join
    disconnected components. Refuse incomplete or unsupported test patches.
    """
    scale=v.camera.scale
    if (reach<=0. or mask.shape!=v.valid.shape or mask.dtype!=bool or
            not mask.any() or not v.valid[mask].all()):
        raise ValueError("Need a fully observed test patch")
    dist=ndimage.distance_transform_edt(~mask)/scale
    active=dist<reach
    if (not v.valid[ndimage.binary_dilation(active)].all() or active[0].any() or active[-1].any()
            or active[:,0].any() or active[:,-1].any()):
        raise ValueError("Do not extrapolate at a silhouette or overlap")
    ij=np.full(z.shape,-1,int)
    ij[active]=np.arange(active.sum())
    diag=(dist[active]/reach)**2/(scale*.022)**2
    rhs=diag*scale*(z[active]-h[active])
    rows,cols,vals=[],[],[]
    y,x=np.nonzero(active)
    for dx,dy,i,sign in [(1,0,0,-1),(-1,0,0,1),(0,1,1,1),(0,-1,1,-1)]:
        other=(y+dy,x+dx)
        ids=ij[other]
        use=ids>=0
        ta=n[active]
        tb=n[other]
        c=.5*(ta[:,2]+tb[:,2])
        if np.any(c<=0):
            raise ValueError("Missing slope")
        step=.5*sign*(ta[:,i]+tb[:,i])/np.maximum(.1,c)
        diff=(h[other]-h[active])*scale
        residual=step-diff
        w=c**2/(1.+(residual/(.025*scale))**6)
        diag+=w
        rhs-=w*residual
        rows.append(np.nonzero(use)[0])
        cols.append(ids[use])
        vals.append(-w[use])
    off=sparse.coo_matrix((np.concatenate(vals),(np.concatenate(rows),np.concatenate(cols))),
                          shape=(len(diag),)*2).tocsr()
    step=spsolve(off+sparse.diags(diag),rhs,permc_spec="MMD_AT_PLUS_A")/scale
    if not np.isfinite(step).all():
        raise ValueError("Invalid test patch")
    out=h.copy()
    out[active]+=step
    return out


def describe(delta,centre,edge,ring):
    def measure(where):
        return dict(n=int(where.sum()),median=round(float(np.median(delta[where])),5),
                    absolute=round(float(np.median(abs(delta[where]))),5),
                    p95=round(float(np.percentile(abs(delta[where]),95)),5))
    c,r=measure(centre),measure(ring)
    return dict(centre=c,edge=measure(edge),ring=r,relative=round(c["median"]-r["median"],5))


def report():
    job.check(BANK)
    records=read(BASE)
    if records["source"]!=job.PHOTO or records["receipt"]!=digest(BANK/"report.json"):
        raise ValueError("Check the original control")
    photo=front()
    v=photo.view
    z0,n0=range_field(v)
    valid=v.valid&(v.normal[:,:,2]>.5)
    actual={k:inspect_patch(z0,n0,v.camera.scale,b,valid) for k,b in patches(photo.rgb).items()}
    y,x=np.indices(v.z.shape)
    cx,cy,radius=job.DISK
    distance=np.hypot((x+.5)*682/v.z.shape[1]-.5-cx,(y+.5)*1024/v.z.shape[0]-.5-cy)
    disk=distance<radius
    areas=(distance<radius*.5,abs(distance-radius)<=3,(distance>=radius+12)&(distance<radius+23)&v.valid)
    study={}
    for name in ("base","hard","fade"):
        rec=records["probes"]
        fit=rec["base"] if name=="base" else rec["tests"][name]["fit"]
        k,b=fit["fit"]
        depth=resize(frame(name)[:,:,2].astype(float)*k+b,v.z.shape).astype("f")
        normal=unit(resize(directions(name),v.z.shape)).astype("f")
        z,n=complete(replace(v,z=depth,normal=normal))
        alarm=inspect_patch(z,n,v.camera.scale,disk,valid)
        h=body(v,z,n)
        if name=="base":
            baseline=h
        alternative=hypothesis(v,z,n,h,disk)
        result=alternative if alarm["status"]=="inspect" else h
        row=dict(diagnosis=alarm,raw=describe(1000*(h-baseline),*areas),
                 optional=describe(1000*(alternative-baseline),*areas),
                 proposed=describe(1000*(result-baseline),*areas),
                 changed=int((result!=h).sum()))
        study[name]=row
        print(name,alarm,row["raw"]["relative"],row["proposed"]["relative"],flush=True)
    return dict(schema=1,control=digest(BASE),source=job.PHOTO,actual=actual,study=study)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args=cli.parse_args()
    evidence=report()
    if args.check:
        if evidence!=read(PIN):
            raise ValueError("Changed boundary warning")
        print("Verified",PIN)
    else:
        atomic(RUN/PIN.name,encode(evidence))
