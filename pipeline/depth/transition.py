"""Join the calibrated surfaces in the part hidden from the earlier view."""
import cv2
import numpy as np
from raster import interp


def band(visible,new,reference,estimate,scale,*,center=None,ceiling=None,length=1.5,limit=.45):
    """Continue the discrepancy from shared samples into the new surface.

    Small residuals are extended with a screened diffusion. The measured
    high-frequency field is kept. A confidence falloff avoids dragging a
    discontinuity from a different layer into the newly exposed area.
    """
    from scipy.sparse import csr_matrix
    size=max(1.,length*scale)
    if not new.any():return reference
    edge=visible&cv2.dilate(np.uint8(new),np.ones((3,3),'uint8')).astype(bool)
    if not edge.any():return reference
    delta=np.zeros_like(reference)
    residual=estimate[edge]-reference[edge]
    vector=delta.ndim==3
    dist=np.linalg.norm(residual,axis=1) if vector else abs(residual)
    conf=1./(1.+(dist/limit)**2)
    if vector:
        delta[edge]=residual*conf[:,None]
    else:
        delta[edge]=residual*conf
    reach=cv2.distanceTransform(np.uint8(~edge),cv2.DIST_L2,5)
    active=new&(reach<=3.*size)
    # Work in the narrow band around the actual join. A step at a true
    # discontinuity in the observation should survive the continuation.
    valid=active|edge
    y,x=np.nonzero(active)
    if not len(x):return reference
    ix=np.full(valid.shape,-1,'i')
    ix[y,x]=np.arange(len(x))
    indices=[]; weights=[];offset=[]
    h,w=valid.shape
    diag=np.full(len(x),1./size**2,'f')
    rhs=delta[y,x]*0.
    base=reference if center is None else center
    for dy,dx in [(1,0),(0,1),(-1,0),(0,-1)]:
        a,b=(y+dy).clip(0,h-1),(x+dx).clip(0,w-1)
        test=base[y,x]-base[a,b]
        sq=np.sum(test**2,axis=1) if base.ndim==3 else test**2
        value=valid[a,b]/(1.+sq/(limit**2))
        value[(a==y)&(b==x)]=0
        diag+=value
        if vector:rhs+=value[:,None]*delta[a,b]
        else:rhs+=value*delta[a,b]
        ids=ix[a,b]
        good=ids>=0
        indices.append(ids[good]); weights.append(value[good]);offset.append(np.flatnonzero(good))
    A=csr_matrix((np.hstack(weights),(np.hstack(offset),np.hstack(indices))),shape=(len(x),len(x)))
    inv=(1./diag)[:,None] if vector else 1./diag
    room=(ceiling-reference)[y,x] if ceiling is not None else None
    d=rhs*inv
    for j in range(max(16,round(size*3.))):
        tmp=(A@d+rhs)*inv
        # Damped second-order iteration on the positive screened grid.
        change=tmp-d
        if j:change+=.72*(d-last)
        last=d
        d=d+change
        if room is not None:d=np.minimum(room,d)
    delta[y,x]=d
    out=reference.copy()
    out[y,x]+=d
    return out


def continue_normals(q,t,colors,front,other,observed,fresh,shared_hit,bar,*,overlap=False,**params):
    supplied=np.zeros_like(observed)
    seen=(shared_hit>=0)&~fresh
    edge=seen&cv2.dilate(np.uint8(fresh),np.ones((5,5),'uint8')).astype(bool)
    if edge.any():
        code=interp(colors,t,shared_hit[edge],bar[edge])
        supplied[edge]=((code/127.5-1)*[-1.,1.,1.])@front.R@other.R.T
    continued=band(seen,fresh,observed,supplied,other.scale,**params)
    if overlap:
        if continued is observed:continued=observed.copy()
        continued[edge]=supplied[edge]
    return continued

