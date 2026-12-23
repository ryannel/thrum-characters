"""Find long runs where the outline has no supporting colour transition.

A connected outline can carry a notch or pick up background. Search the
entire perimeter, then accept changes only across observed RGB crossings.
The rules here apply to the neutral backdrop of the covered exposure.
"""
import cv2
import numpy as np


def patrol(rgb,mask,radius=3,threshold=23.):
    if (mask.dtype!=bool or rgb.shape!=(*mask.shape,3) or rgb.dtype!=np.uint8 or
            mask.ndim!=2 or radius<1 or radius>12 or threshold<=0):
        raise ValueError("Check original photo and registered outline")
    contours,_ = cv2.findContours(mask.astype("uint8"),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    if len(contours)!=1:
        raise ValueError("Inspect detached parts first")
    x,y = contours[0][:,0].T
    if min(x.min(),y.min(),mask.shape[1]-1-x.max(),mask.shape[0]-1-y.max())<radius:
        raise ValueError("An exterior photo margin is required")
    offsets = np.arange(-radius,radius+1)
    i = y[:,None,None]+offsets[None,:,None]
    j = x[:,None,None]+offsets[None,None,:]
    values = rgb[i,j].astype("f")
    signal = np.linalg.norm(values.max((1,2))-values.min((1,2)),axis=1)
    weak = np.flatnonzero(signal<threshold)
    groups = []
    if len(weak):
        runs = np.split(weak,np.where(np.diff(weak)>8)[0]+1)
        if len(runs)>1 and weak[0]+len(x)-weak[-1]<=8:
            runs = [np.r_[runs[-1],runs[0]],*runs[1:-1]]
        for k in sorted(runs,key=lambda v:-len(v)):
            if len(k)<12:
                continue
            box = [int(x[k].min()),int(y[k].min()),int(x[k].max()+1),int(y[k].max()+1)]
            groups.append(dict(box=box,samples=len(k),median=round(float(np.median(signal[k])),3)))
    return dict(perimeter=len(x),weak=len(weak),threshold=threshold,radius=radius,runs=groups)


def crossing(row,mode):
    """Last foreground centre, bracketed by both local colour samples."""
    r = row.astype(float)
    if mode=="warm":
        signal = r[:,0]-r[:,2]
        gap = 5
    elif mode=="dark":
        signal = -r[:,0]
        gap = 2
    else:
        raise ValueError("Unknown type of contrast")
    strength = signal[:-2*gap]-signal[2*gap:]
    if not len(strength):
        return None
    j = int(np.argmax(strength))+gap
    if j<13 or j+13>=len(r):
        return None
    a = np.median(r[j-12:j-7],0)
    b = np.median(r[j+7:j+12],0)
    c = a-b
    if np.linalg.norm(c)<20:
        return None
    if mode=="warm":
        if c[0]-c[2]<12 or a[0]-a[2]<30 or b[0]-b[2]>26:
            return None
    elif b[0]-a[0]<50 or b[2]-a[2]<30:
        return None
    # Inspect the actual samples at the crossing. No interpolation of labels.
    part = r[j-7:j+8]
    amount = ((part-b)@c)/(c@c)
    if amount[0]<.75 or amount[-1]>.25 or np.count_nonzero(np.diff(amount>=.5))!=1:
        return None
    return j-7+int(np.flatnonzero(amount>=.5)[-1])


def resolve(rgb,previous,box):
    """Return a local replacement, or leave a low-contrast or small shift alone."""
    x,y,a,b = box
    vertical = a-x>2*(b-y)
    mode = "dark" if vertical else "warm"
    l,t,w,h = max(0,x-32),max(0,y-32),min(rgb.shape[1],a+32),min(rgb.shape[0],b+32)
    region = np.s_[t:h,l:w]
    image,old = rgb[region],previous[region]
    if vertical:
        image,old = image.swapaxes(0,1),old.T
    result = old.copy()
    track = []
    for i,line in enumerate(image):
        edge = crossing(line,mode)
        if edge is None or not old[i,0] or old[i,-1]:
            continue
        measured = np.arange(len(line))<=edge
        if mode=="dark" and np.any(measured&~old[i]):
            continue
        if mode=="warm" and np.any(old[i]&~measured):
            continue
        track.append((i,edge,int(np.count_nonzero(measured!=old[i]))))
    if len(track)<12 or np.percentile([n for _,_,n in track],75)<8:
        return region,None,dict(reason="Insufficient sustained displacement")
    # Terminal support is checked against the prior on either side. Require
    # neighbouring photo traces at every large displacement.
    refs = {i:j for i,j,n in track}
    for i,j,n in track:
        if n<2 or i<10 or i>=len(old)-10:
            continue
        if not any(k in refs and abs(refs[k]-j)<=4 for k in (i-1,i+1)):
            continue
        result[i] = np.arange(len(old[i]))<=j
    if not np.any(result^old):
        return region,None,dict(reason="No supported transitions")
    return region,result.T if vertical else result,dict(mode=mode,traces=len(track),
            added=int(np.sum(result&~old)),removed=int(np.sum(old&~result)),
            largest=max(n for _,_,n in track))


def inspect(rgb,prior):
    report = patrol(rgb,prior)
    out = prior.copy()
    for part in report["runs"]:
        region,covered,info = resolve(rgb,prior,part["box"])
        part["review"] = info
        if covered is not None:
            out[region] = covered
    return out,dict(before=report,after=patrol(rgb,out))
