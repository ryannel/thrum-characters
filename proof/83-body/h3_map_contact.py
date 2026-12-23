"""Audit an ankle-bounded floor proposal separately from the native colour edge."""
import cv2
import numpy as np

from h3 import SIZE
from h3_sensor_fit import support, reject_floor
from h3_sensor_margin import classify
from h3_contact_checks import distance, summary
from h3_balance_detail import directions
from depth import matte


def trough(colour,initial):
    """The lowest visible contour can have a narrow dark line before the floor.

    Use a short column through that contact only when its minimum is strongly
    bracketed on both sides. A gradual shadow has no such minimum. Never
    search for this cue within a foot or in another part of the frame.
    """
    if (initial.dtype!=bool or initial.ndim!=2 or colour.shape!=initial.shape+(3,)
            or colour.dtype!=np.uint8):
        raise ValueError("Check colour and floor camera")
    selected=initial.copy()
    x=np.flatnonzero(initial.any(axis=0))
    y=len(initial)-1-initial[::-1,x].argmax(axis=0)
    active=(y>=12)&(y<len(initial)-12)
    x,y=x[active],y[active]
    t=np.arange(-10,11)
    vals=colour[y[:,None]+t,x[:,None],1].astype(float)
    i=np.arange(len(y))
    low=vals.argmin(axis=1)
    drop=np.minimum(np.median(vals[:,:4],axis=1),np.median(vals[:,-4:],axis=1))-vals[i,low]
    confident=(drop>15)&(abs(t[low])<=5)&initial[y-7,x]
    signs=t[None,:]<=t[low,None]
    span=(abs(t[None,:])<=6)&confident[:,None]
    j,k=np.nonzero(span)
    selected[y[j]+t[k],x[j]]=signs[j,k]
    return selected


def assess(mask, top, marks, contour):
    """Use only the original development marks for evaluation."""
    edges=np.array(contour(mask),float).reshape(-1,2,2)-.5
    segments=edges[(edges[:,:,1]>top).any(axis=1)]
    scores={key:distance(np.asarray(marks[key],float),segments) for key in ("foot0","foot1")}
    return dict(both=summary(np.concatenate(list(scores.values()))),
                **{k:dict(summary(d),worstXY=marks[k][int(d.argmax())]) for k,d in scores.items()})


def preserve_clear_edges(rgb,alpha,candidate):
    """Keep the original colour crossing where a floor proposal meets bare backdrop.

    A sloped foot can face the same way as the floor. A uniform patch of skin
    against clean background has stronger evidence than this direction test.
    Test each connected disagreement against its *own* external neighbourhood.
    """
    if (alpha.shape!=candidate.shape or alpha.ndim!=2 or rgb.shape!=alpha.shape+(3,)
            or not alpha.dtype==candidate.dtype==rgb.dtype==np.uint8):
        raise ValueError("Check floor and colour grids")
    original,changed=alpha>=128,candidate>=128
    outside=~(original|changed)
    if not outside.any():
        raise ValueError("No visible background")
    # Estimate the plate on both outer sides away from the floor shadow.
    margin=max(1,rgb.shape[1]//20)
    background=np.median(np.concatenate([rgb[:,:margin],rgb[:,-margin:]],axis=1),axis=(0,1))
    restore=np.zeros_like(outside)
    _,labels,boxes,_=cv2.connectedComponentsWithStats((original^changed).astype('uint8'),connectivity=8)
    for i,(x,y,w,h,area) in enumerate(boxes[1:],start=1):
        q=np.s_[max(0,y-8):y+h+8,max(0,x-8):x+w+8]
        component=labels[q]==i
        around=cv2.dilate(component.astype('uint8'),np.ones((15,15),'uint8')).astype(bool)
        ring=rgb[q][around&outside[q]].astype(float)
        if len(ring)<8 or np.linalg.norm(np.median(ring,axis=0)-background)>18.:
            continue
        colour=rgb[q][component].astype(float)
        spread=np.percentile(colour[:,1],90)-np.percentile(colour[:,1],10)
        diff=np.linalg.norm(np.median(colour,axis=0)-background)
        cut=np.sum(component&original[q])>.5*area
        # Reject cuts across strongly contrasted, even skin and additions
        # which have the same appearance as nearby air.
        if (cut and spread<25 and diff>45) or (not cut and diff<14):
            restore[q]|=cv2.dilate(component.astype('uint8'),np.ones((3,3),'uint8')).astype(bool)
    return np.where(restore,alpha,candidate)


def apply(rgb,photo,solver,plan,proposed,marks,contour):
    if (marks["image"]!=plan["image"] or marks["size"]!=list(SIZE) or
            rgb.shape!=(*SIZE[::-1],3) or proposed.alpha.shape!=rgb.shape[:2]):
        raise ValueError("Different contact marks or photo")
    ankle=int(np.floor(photo.joints[13:15,1].min()))
    fields=directions(solver,plan)
    original=support.contour.outline(photo,test_floor=True)
    shadow=reject_floor(original,photo.joints,fields)
    contact,sensors=classify(original,shadow,rgb,ankle,fields)
    if len(sensors)!=2:
        raise ValueError("Check floor separation at each foot")
    top=int(np.floor(ankle*SIZE[1]/contact.shape[0]))
    base=matte.grid(contact,rgb.shape[:2])
    if not np.array_equal(base[:top],proposed.previous[:top]):
        raise ValueError("Floor estimate changed a point above the ankle")
    old=proposed.previous[top:]
    coarse=base[top:]
    def length(a):
        return cv2.distanceTransform(a.astype('uint8'),cv2.DIST_L2,5)
    edge=length(coarse)-length(~coarse)
    contact_area=length(old==coarse)<=16.
    opacity=coarse.astype('uint8')*255
    for cell in sensors:
        x0,_,x1,_=cell.box
        cols=np.arange(coarse.shape[1])[None,:]
        y,x=np.nonzero((abs(edge)<13.)&(cols>=x0)&(cols<x1))
        uv=(np.stack([x,y+top],axis=1)+.5)*np.array(contact.shape[::-1])/SIZE-.5
        signed=cell.signed(uv)
        opacity[y,x]=np.rint(np.clip(.5+signed*2.,0.,1.)*255.).astype('uint8')
    trial=proposed.alpha.copy()
    trial[top:][contact_area]=opacity[contact_area]
    altered=trough(rgb[top:],trial[top:]>=128)
    flip=(altered!=(trial[top:]>=128))&contact_area
    trial[top:][flip]=altered[flip].astype('uint8')*255
    uncertain=proposed.uncertain.copy()
    uncertain[top:]|=contact_area&((coarse!=old)|(abs(edge)<=2))
    trial[top:]=preserve_clear_edges(rgb[top:],proposed.alpha[top:],trial[top:])
    adjusted=matte.protect(matte.Matte(base,trial,uncertain))
    out=matte.Matte(proposed.previous,adjusted.alpha,adjusted.uncertain)
    # Include the complete lower quarter so each mark can reach both sides.
    tests=dict(previous=proposed.previous,colour=proposed.alpha>=128,
               contact=base,selected=out.alpha>=128)
    stats={k:assess(mask,int(.75*len(rgb)),marks,contour) for k,mask in tests.items()}
    for part in ("foot0","foot1"):
        if (stats["selected"][part]["within2"]<stats["contact"][part]["within2"] or
                stats["selected"][part]["over4"]>stats["contact"][part]["over4"]):
            raise ValueError("Check shadow crossings on "+part)
    return out,base,dict(top=top,changed=int(np.sum((out.alpha>=128)!=(proposed.alpha>=128))),tests=stats)
