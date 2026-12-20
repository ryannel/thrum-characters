"""Recover the width of the *whole* nasal relief from both frontal captures.

A sparse point on the skin where the wing attaches is not a measurement
of its outside width. Compare the spatial distribution of transverse
normal directions and relative depth along the bridge, tip and wings.
The two inputs have different camera gauges and arbitrary depth ranges.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from base import unit,normals,ramp
from conform import LID,mirror
from raster import sample,interp,raster
from .project import Camera

# Search in log space, so widening and narrowing are reciprocal. An
# optimum against a bound means the local registration is inconclusive.
LOG=np.linspace(-.36,.36,73)
ZERO=len(LOG)//2


def curves(x,source,target,half):
    """Scan horizontal scale only. No absolute interpretation of depth."""
    band=abs(x)<half
    if np.sum(band)<16:
        return
    selected=x[band]
    grid=selected[None,:]*np.exp(-LOG[:,None])
    result=[]
    for i in (0,1):
        a,b=source[:,i],target[band,i]
        if not (np.isfinite(a).all() and np.isfinite(b).all()):
            return
        model=np.interp(grid,x,a)
        if i==0:
            # Positive X on the right, negative on the left. An eye or
            # inverted/weak field cannot establish the roll of the nose.
            for f in (model[ZERO],b):
                if min(np.median(f[selected>0]),-np.median(f[selected<0]))<.08:
                    return
            model=model/np.linalg.norm(model,axis=1,keepdims=True).clip(min=1.e-6)
            b=b/np.linalg.norm(b)
        else:
            # Normalise each interval separately. Subtract the minimum
            # on that interval to make the arbitrary depth zero immaterial.
            def relative(z):
                return (z-z.min(-1,keepdims=True))/np.maximum(np.ptp(z,axis=-1,keepdims=True),1.e-7)
            for f in (model[ZERO],b):
                if np.ptp(f)<1.e-5 or abs(selected[f.argmax()])>.5*half:
                    return
            model,b=relative(model),relative(b)
        result.append(np.mean((model-b)**2,axis=1))
    return np.array(result)


def consensus(costs,half,pixel):
    """Cross-predict each modality from the other three.

    An isolated distorted plate, a one-sided light edge or a strong
    gradient in just one depth field must not shrink a nose. Each curve
    must improve at the scale predicted *without* its own minimum.
    """
    if any(v is None for v in costs) or len(costs)!=2:
        return 0.,dict(reason='incomplete cross section')
    curves=np.vstack(costs)
    index=curves.argmin(axis=1)
    vote=LOG[index]
    report=dict(scales=np.exp(vote).round(4).tolist())
    if np.any((index==0)|(index==len(LOG)-1)):
        return 0.,dict(**report,reason='search boundary')
    held=[np.median(np.delete(vote,i)) for i in range(len(vote))]
    ratios=[float(np.interp(val,LOG,f)/max(1.e-13,f[ZERO])) for val,f in zip(held,curves)]
    report['omitOneLossRatios']=np.round(ratios,4).tolist()
    measure=float(np.median(vote))
    if (np.min(vote)*np.max(vote)<=0. or max(ratios)>=1.
            or min(abs(np.exp(vote)-1))*half<pixel):
        return 0.,dict(**report,reason='insufficient agreement')
    return measure,dict(**report,reason='supported')


def sample_mesh(v,t,span):
    rate=256./span
    xy=Camera(160.,32.,rate,0.,0.).project(v)
    hit,bar,z=raster(xy,t,320,288)
    direction=unit(interp(normals(v,t),t,hit,bar))
    return np.dstack((direction[:,:,0],z-80.)),hit>=0


def measure(v,t,panels,span,axis,length):
    mesh,valid=sample_mesh(v,t,span)
    x=np.arange(-144,145)*span/256.
    levels=np.arange(.10,.89,.075)*length
    mid=np.interp(levels,*axis)
    yoff=np.arange(-4,5)*span/256.
    pos=np.empty((len(levels),len(yoff),len(x),3),'f')
    pos[:,:,:,0]=mid[:,None,None]+x
    pos[:,:,:,1]=-levels[:,None,None]+yoff[None,:,None]
    pos[:,:,:,2]=0.
    xy=pos[:,:,:,:2]*[256./span,-256./span]+[160.,32.]
    ok=sample(np.uint8(valid),xy)>0
    def smooth(signal):
        return gaussian_filter1d(signal.mean(axis=1),3.,axis=1)
    model=smooth(sample(np.float32(mesh),xy))
    observations=[]
    for o in panels:
        location=o.cam.project(pos)[...,:2]
        n=unit(sample(o.normal,location)*o.signs)@o.cam.R
        depth=sample(o.depth,location)
        ok&=sample(o.sdf,location)>4.
        observations.append(smooth(np.stack((n[...,0],depth),-1)))
    pixel=max(1./o.cam.scale for o in panels)
    rows=[]
    for k,height in enumerate(levels):
        half=span*(.22+.16*ramp(.04,.62,height/length))
        costs=[curves(x,model[k],obs[k],half) for obs in observations] if ok[k][:,abs(x)<half].all() else []
        shift,row=consensus(costs,half,pixel)
        rows.append(dict(heightMm=float(height),logShift=shift,**row))
    return rows


def proposal(body,surface,panels,p,span):
    """Move the common neutral cage, preserving every seam and all asymmetry."""
    report=dict(order=['portrait normals','portrait depth','atlas normals','atlas depth'],rows=[])
    if not {'front','atlasFront'}<=set(panels):
        return body,dict(**report,reason='single front')
    pair=[panels[k] for k in ('front','atlasFront')]
    if (pair[0] is pair[1] or any(o.normal is None or o.depth is None or not hasattr(o,'signs')
                or o.cam.yaw or o.cam.pitch or o.cam.vault is not None for o in pair)):
        return body,dict(**report,reason='missing or unregistered fields')
    length=-p[2,1]
    if not .40*span<length<1.10*span:
        return body,dict(**report,reason='unusable base landmark')
    centre=body[[133,135,294,317]]
    axis=(-centre[:,1],centre[:,0])
    if not np.all(np.diff(axis[0])>0):
        return body,dict(**report,reason='invalid anatomical order')
    v=surface.smooth(body)
    rows=report['rows']=measure(v,surface.tri,pair,span,axis,length)
    vote=np.array([row['logShift'] for row in rows])
    # Require independent support at adjacent anatomical heights.
    support=np.r_[False,vote[1:]*vote[:-1]>0]
    support[:-1]|=support[1:]
    if not support.any():
        return body,dict(**report,reason='no contiguous support')
    vote*=support
    scale=gaussian_filter1d(vote,1.15,mode='nearest')
    levels=np.array([row['heightMm'] for row in rows])
    x,y,z=body.T
    h=-y
    local=x-np.interp(h,*axis)
    width=span*(.16+.17*ramp(.16,.71,h/length))
    side=ramp(width+.18*span,width,abs(local))
    # Do not deform a canthus or the inner eyelid as a side effect of
    # the bridge fit. The lower edge fades out before the upper lip.
    inner=min(abs(p[133,0]),abs(p[362,0]))
    side*=1.-ramp(.44*inner,inner,abs(local))*ramp(.37,.13,h/length)
    end=max(length+.10*span,min(-p[0,1],length+.24*span))
    gate=side*ramp(-.17,.12,h/length)*ramp(end,length*.95,h)*ramp(-.20,.04,z/span)
    gate[np.r_[LID,mirror()[LID]]]=0.
    delta=gate*local*np.expm1(np.interp(h,levels,scale))
    out=body.copy()
    out[:,0]+=delta
    return out,dict(**report,reason='supported',scale=np.exp(scale).round(4).tolist(),
                    peakMm=float(abs(delta).max()))
