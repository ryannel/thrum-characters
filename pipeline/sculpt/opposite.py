"""Calibrate opposing parallel cameras by their common outline.

A turn through 180 degrees reverses horizontal order. Neither observation
can see enough of the other's depth for the ordinary ICP step. Use a single
similarity in sensor coordinates, retaining the original pixels.
"""
import numpy as np
from dataclasses import replace
from scipy.optimize import least_squares
from depth.registration import bilinear, distance
from depth.camera import Camera


def edge(mask):
    """Return all foreground-background crossings at half-pixel spacing."""
    y,x=np.nonzero(mask[1:]!=mask[:-1])
    v=np.c_[x,y+.5]
    y,x=np.nonzero(mask[:,1:]!=mask[:,:-1])
    return np.vstack((v,np.c_[x+.5,y]))


def antipode(reference,other):
    """Propose an antipodal orientation, preserving the incoming origin and scale."""
    f,c=reference.camera,other.camera
    change=float(np.degrees(np.arccos(np.clip(-f.R[2]@c.R[2],-1,1))))
    if change>12:
        raise ValueError("This camera is too far from the opposing direction")
    candidate=Camera(np.diag([-1.,1.,-1.])@f.R,c.scale,c.offset)
    cam,info=aligned(reference,replace(other,camera=candidate))
    return cam,dict(info,axisChange=change,peer=reference.name)


def aligned(a,b):
    f,c=a.camera,b.camera
    if (not np.allclose(f.R[2],-c.R[2],atol=1.e-6) or
            any(getattr(x,'inverse_distance',0.) for x in (f,c))):
        raise ValueError("Require antipodal parallel cameras")
    def samples(view):
        pts=edge(view.foreground)
        if len(pts)<32:
            raise ValueError("Too few outline samples")
        ds=distance(view.foreground)
        return pts,(ds-.5*np.sign(ds))/view.camera.scale
    first,d1=samples(a)
    second,d2=samples(b)
    def world(camera,uv):
        return camera.unproject(np.c_[uv,np.full(len(uv),camera.offset[2])])
    xyz=world(f,first)
    def pose(p):
        angle,zoom,dx,dy=p
        u,v=np.cos(angle),np.sin(angle)
        rot=np.array([[u,-v,0],[v,u,0],[0,0,1.]])
        return Camera(rot@c.R,c.scale*np.exp(zoom),c.offset+np.array([dx,dy,0])*c.scale)
    def discrepancies(p,held):
        k=pose(p)
        w=slice(None,None,4) if held else slice(1,None,4)
        one=bilinear(d2,k.project(xyz[w])[:,:2])*c.scale/k.scale
        two=bilinear(d1,f.project(world(k,second[w]))[:,:2])
        return np.r_[one,two]
    limits=np.array([.055,.047,.03,.03])
    def penalty(p):
        return np.r_[discrepancies(p,False),.14*p/limits]
    initial=np.zeros(4)
    p=least_squares(penalty,initial,loss='soft_l1',f_scale=.008,bounds=(-limits,limits),
                    max_nfev=28).x
    def score(p):
        r=np.abs(discrepancies(p,True))
        return dict(median=float(np.median(r)),mean=float(np.mean(r)),p95=float(np.percentile(r,95)))
    before,after=score(initial),score(p)
    ok=after['mean']<before['mean'] and after['median']<=before['median']+.0002
    return (pose(p) if ok else c),dict(before=before,after=after,params=p.tolist(),accepted=bool(ok))


def range_origin(previous, view, *, span=.52, max_step=.05):
    """Estimate a single depth translation from the older sensors.

    The head solver's plates split rays by spatial blocks. Select a shift
    using shared, similarly oriented patches, then accept only on a different
    block set. The incoming image and the projections of all pixels stay put.
    """
    from depth.shell import field, calibrate
    if not previous or not (np.isfinite(max_step) and 0<max_step<span):
        raise ValueError("Require earlier observations and finite bounds")
    def plate(v,held):
        image=field.Exposure(v.name,v.camera,v.foreground,v.z,v.normal,v.valid)
        return calibrate.Plate(image,span,.005,2,held)
    def overlaps(held):
        target=plate(view,False)
        values=[]
        for old in previous:
            if old.name==view.name:
                raise ValueError("Cannot calibrate against the same view")
            if old.camera.R[2]@view.camera.R[2]<-.75:
                continue
            supported,dz,angle,_,_=calibrate.check_rays(
                plate(old,held),target,old.camera,view.camera)
            ok=supported&(angle<35.)
            if ok.sum()>=12:
                values.append(dz[ok])
        return np.concatenate(values) if values else np.empty(0)
    train=overlaps(False)
    held=overlaps(True)
    info=dict(calibration=len(train),held=len(held),shift=0.,accepted=False)
    if len(train)<60 or len(held)<20:
        return view.camera,info
    change=-float(np.median(train))
    before=float(np.median(np.abs(held)))
    after=float(np.median(np.abs(held+change)))
    ok=abs(change)<=max_step and after<before
    info.update(before=before,after=after,shift=change,accepted=ok)
    offset=view.camera.offset+[0.,0.,change]
    return (replace(view.camera,offset=offset) if ok else view.camera),info
