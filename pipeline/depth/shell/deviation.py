"""Where does a rendered surface lose or invent detail?

Score both directions on the same raster. Missing samples stay in the
coverage totals. No optical flow or alignment enters these measurements.
"""
import cv2
import numpy as np
from ..inspection import angle, peaks, stats
from .occluding import edges, links


def layers(z,d,valid,seen,span,px):
    """Foreground jumps in model units with directions pointing into the gap."""
    minimum = max(5./px,.054*span)
    reference = edges(z,valid,px,minimum)
    model = edges(d,seen,px,minimum)
    signal = np.zeros_like(z,'f')
    def discrepancies(a,b):
        _,dist,agree = links(a,b,.061*px*span)
        length = max(float(a.area.sum()),1.e-10)
        keep = agree>.5
        misses = (dist>.035*span*px)|~keep
        xs,ys = np.floor(a.xy+.5).astype(int).T
        err = np.minimum(.2*span,np.where(keep,dist/px,np.inf))
        np.maximum.at(signal,(ys,xs),err)
        return dict(samples=len(dist),lengthMm=float(a.area.sum()),noPair=int((~keep).sum()),
                    unmatchedMm=float(a.area[misses].sum()),
                    matched=float(a.area[~misses].sum()/length) if len(dist) else None,
                    separationMm=stats(dist[keep]/px))
    return dict(reference=discrepancies(reference,model),model=discrepancies(model,reference),
                minJumpMm=minimum,withinMm=.035*span),signal


def detail(source,actual,shared,span_px,*,low=.006,high=.032):
    """Signed response in a physical frequency band, without counting contrast as agreement.

    A blurred version, a flat surface, a shifted ridge and an extra ridge
    can have the same angular median. Compare spatially coincident vectors.
    """
    def band(n):
        signal = np.where(shared[:,:,None],n,0.).astype('f')
        def smooth(radius):
            s = max(.5,span_px*radius)
            den = cv2.GaussianBlur(shared.astype('f'),(0,0),s)
            return cv2.GaussianBlur(signal,(0,0),s)/np.maximum(.001,den[:,:,None])
        return smooth(low)-smooth(high)
    a = band(source)
    b = band(actual)
    def dot(u,v):
        return np.where(shared,np.einsum('ijk,ijk->ij',u,v),0.)
    ref,model,cross = dot(a,a),dot(b,b),dot(a,b)
    def summary(y,x):
        energy,amplitude,projection = [float(field[y,x].sum(dtype='d')) for field in (ref,model,cross)]
        if energy<=1.e-12:
            return dict(gain=None,amplitude=None,alignment=None)
        return dict(gain=projection/energy,amplitude=np.sqrt(amplitude/energy),
                    alignment=projection/max(np.sqrt(amplitude*energy),1.e-12))
    # Rank lost contrast and additional structure separately. Equal
    # energy at different positions remains visible as a displaced edge.
    return summary, np.sqrt(np.maximum(ref-model,0.)),np.sqrt(np.maximum(model-ref,0.))


def diagnose(z,d,target,actual,domain,seen,vd,vn,span,px):
    valid = domain&vn&seen
    side = span*px
    evidence,events = layers(z,d,domain&vd,seen,span,px)
    band,loss,extra = detail(target,actual,valid,side)
    error = angle(target,actual)
    focus = {}
    h,w = seen.shape
    r = max(1,int(round(side*.17)))
    for field,values in (('layers',events),('soft',loss),('extra',extra)):
        selected=[]
        for x,y in peaks(values,values>1.e-5,r,count=8):
            left,top = max(x-r,0),max(y-r,0)
            right,bottom = min(x+r+1,w),min(y+r+1,h)
            sub = np.s_[top:bottom,left:right]
            record=dict(box=[left,top,right-left,bottom-top],
                        missed=int((domain[sub]&~seen[sub]).sum()),
                        spill=int((seen[sub]&~domain[sub]).sum()),
                        surface=stats(error[sub][valid[sub]]),
                        detail=band(*sub),events=int((events[sub]>.035*span).sum()))
            selected.append(record)
        focus[field]=selected
    return dict(layers=evidence,widths=widths(domain,seen,px),detail=dict(**band(slice(None),slice(None)),
                samples=int(valid.sum()),domain=int((domain&vn).sum()),
                scalesMm=[.006*span,.032*span])),focus


def widths(domain,seen,px):
    """Report all directions and include empty and newly invented scan lines."""
    from .envelope import row_ends
    summary={}
    for axis,source,candidate in [('rows',domain,seen),('columns',domain.T,seen.T)]:
        src=source.any(1)
        dst=candidate.any(1)
        common=src&dst
        sides=(row_ends(candidate)-row_ends(source))*[-1.,1.]/px
        entry=dict(total=len(src),expected=int(src.sum()),shared=int(common.sum()),
                   missing=int((src&~dst).sum()),outside=int((~src&dst).sum()),
                   difference=stats(sides[common].sum(axis=1)),endpoints=stats(sides[common]))
        first,last=('left','right') if axis=='rows' else ('top','bottom')
        for side,values in zip((first,last),sides.T):
            q=stats(values[common])
            if q:
                position=np.flatnonzero(common)[np.argmax(abs(values[common]))]
                q.update(index=int(position),offsetMm=float(values[position]))
            entry[side]=q
        summary[axis]=entry
    return summary
