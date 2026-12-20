"""Bounds for inferred smiles from a registered open-mouth observation.

A stretch is a different action. It can rule out an implausibly large
excursion, but cannot specify a smile. Only limit a prediction which
exceeds both tracks of the subject's own margin, allowing for alignment
error. Everything stays in the pupil frame, in mm.
"""
import numpy as np
from base import ramp


def lateral_support(opened,error):
    """Look for a measured upper lip over both canine regions.

    The centre contact and the two neighbouring contacts give the local
    scale. A sample under one corner alone cannot constrain the smile.
    """
    pair=opened['pairedEnamel']
    contact=pair.get('centralPair') or {}
    x=np.asarray(contact.get('xMm',[]))
    edges=np.asarray(pair.get('edges',{}).get('maxilla',[]))
    inset=np.asarray(opened['cornerInsetMm'])
    if (x.shape!=(3,) or not np.isfinite(x).all() or np.any(np.diff(x)<=0.)
            or edges.ndim!=2 or edges.shape[1]!=3 or not np.isfinite(edges).all()
            or inset.shape!=(2,) or not np.isfinite(inset).all() or min(inset)<=error):return
    pitch=np.mean(np.diff(x))
    centre=.5*(opened['left']+opened['right'])
    width=opened['width']
    if not np.isfinite([centre,width]).all() or abs(x[1]-centre)>pitch/2.:return
    t=np.linspace(-.5,.5,41)*width/pitch
    upper=np.asarray(opened['lips'][1])
    if upper.shape!=t.shape or not np.isfinite(upper).all():return
    for sign in (-1,1):
        distance=sign*(edges[:,0]-centre)/pitch
        # Check actual edge samples, not an extrapolation from incisors.
        use=(distance>=1.5)&(distance<=2.5)
        if use.sum()<3 or np.ptp(distance[use])<.5:return
        top=np.interp(distance[use]*sign,t,upper)
        if np.median(edges[use,2]-top)>=0:return
    return dict(pitch=t,upper=upper,error=error,
                widthMm=float(width+np.sum(inset)*.5+2.*error))


def support(studies,library):
    if not all(k in studies for k in ('neutral','stretch')):return
    rest,action=(studies[k] for k in ('neutral','stretch'))
    if rest.get('prior') or action.get('prior'):return
    m,opened=rest['mouth'],action['mouth']
    paired=opened.get('pairedEnamel') or {}
    reliability=paired.get('confidence')
    error=action.get('alignmentMm')
    # Use the same evidence floor as the paired incisor and arch fits.
    if (reliability is None or reliability<.62 or error is None or 'cornerInsetMm' not in opened or
            not np.isfinite([reliability,error]).all() or error<0.):return
    # Compare homologous tracks. The neutral skin folds and the inner
    # corners in an exposed cavity use different landmark columns.
    def track(pose):
        p=np.asarray(pose['landmarks'])
        return np.array([p[291,0]-p[61,0],p[308,0]-p[78,0],p[13,1]])
    width,inner,lip=track(action)-track(rest)
    if not np.isfinite([width,inner,lip]).all():return
    if min(width,inner)<=2.*error or lip<=error:return
    # The macro and its parent must agree on the position of the arch.
    # Require the band of enamel below the centre of the upper lip.
    band=paired.get('bands',{}).get('maxilla',{}).get('yMm')
    if np.shape(band)!=(2,) or not np.isfinite(band).all():return
    top,bottom=band
    rim=np.mean(np.asarray(m['lips'])[1:3],axis=0)
    upper=np.asarray(opened['lips'][1])
    if not bottom<top<=upper[20]+error:return
    measured=np.median((upper-rim)[18:23])
    if not np.isfinite(measured) or measured<=error:return
    # Use the larger supported excursion plus one registration error per
    # endpoint. The prior can retain the entire action when these agree.
    travel=max(width,inner)+2.*error
    lift=max(lip,measured)+error
    ref=library['full']['lips'][1][20]
    if not np.isfinite(ref) or ref<=0:return
    width=float(m['width']+travel)
    lateral=lateral_support(opened,error)
    if lateral:
        # The target is a lip seam. A stretch exposes a wet edge inside
        # the skin folds. Bracket the seam halfway between the two tracks
        # with a registration allowance at each end.
        width=min(width,max(m['width']+2.*error,lateral['widthMm']))
    return dict(widthMm=width,lateral=lateral,upperRatio=float(min(1.,lift/ref)),
                confidence=float(min(1.,reliability)))


def limit(bounds,width,b,c,rim):
    if bounds is None:return width,b,c
    confidence=bounds['confidence']
    width-=confidence*max(0.,width-bounds['widthMm'])
    excess=confidence*(1.-bounds['upperRatio'])*max(0.,b[20]-rim[20])
    if bounds.get('lateral'):
        # The template can lift the sides too far even when the centre
        # agrees. Keep the person's own asymmetry and the smile at both
        # corners. Apply only the common excess over the measured arches.
        lateral=bounds['lateral']
        t=lateral['pitch']
        over=b-excess-lateral['upper']
        bands=[over[(s*t>=1.5)&(s*t<=2.5)] for s in (-1,1)]
        if all(len(values)>=2 for values in bands):
            high=min(map(np.median,bands))-lateral['error']
            if high>0:excess+=confidence*high*ramp(.5,2.,abs(t))
    if not np.any(excess):return width,b,c
    # Lower both corners with the upper lip. Leave the lower cushion and
    # the jaw at their fitted heights. The two margins must meet only once.
    sides=ramp(.36,.92,np.abs(np.linspace(-1.,1.,len(b))))
    return width,b-excess,np.minimum(c-excess*sides,b-excess)
