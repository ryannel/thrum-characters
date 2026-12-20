"""Keep a verified portrait independent of a rendered camera guide."""
import numpy as np
from .observations import unpack
from .anchors import coordinates


def independent(folder, atlas):
    # Both sets must trace back to the same neutral photo. Do not silently
    # substitute another swap of the guide as independent evidence.
    refs,points,meta=unpack(folder)
    for k in ('front','landmarks','recipe'):
        if not atlas['inputs'].get(k) or atlas['inputs'][k]!=meta['inputs'].get(k):
            raise ValueError('Different portrait reference '+k)
    if (set(refs)!={'front','left','right','rear'} or 'views' not in meta['inputs']
            or 'guide' in meta['inputs'] or 'sheet' in meta['inputs']
            or meta['recipe']!=atlas['recipe'] or meta['jawConfidence']!=atlas['jawConfidence']):
        raise ValueError('Expected independent portrait observations')
    return refs,points,meta


def combine(atlas,refs):
    """Retain the portrait camera for feature and margin measurements.

    The generated series is one family of correlated contours. Give each
    family comparable total influence. Depth planes retain all angular
    evidence, including the independent frontal field.
    """
    sources={'front':refs['front']}
    for k,o in atlas.items():
        key=k if k!='front' else 'swapFront'
        sources[key]=o
    for k,o in refs.items():
        if k!='front':
            sources['reference.'+k]=o
    # Projected perimeter is already divided by camera scale. Do not let
    # densely spaced generated views outvote the only original view.
    cardinal=('front','left','right','rear')
    mass=sum(1 if k in cardinal else .47 for k in atlas)
    for k,o in atlas.items():
        o.outlineWeight=(1 if k in cardinal else .47)*len(refs)/mass
    for o in refs.values():
        o.outlineWeight=1.
    return sources


def crown_height(panel,span):
    p,c,px=coordinates(panel.points,span)
    if panel.top<2 or panel.points.shape!=(478,2):
        raise ValueError('Unmeasured or clipped crown')
    # Measure twice more using the two canthal baselines. This separates
    # a vertical change from a small error in the sizes of the pupils.
    a,b=np.array([(468,473),(33,263),(133,362)]).T
    widths=np.linalg.norm(p[b]-p[a],axis=1)
    if np.min(widths)<=0 or not np.isfinite(widths).all():
        raise ValueError('Invalid ocular measurements')
    return (c[1]-panel.top)/px, widths, float(p[[70,105,334,300],1].max()), px


def vault(reference,swap,span):
    """Estimate a shared shape error in the guide-conditioned image set.

    The original portrait defines dimensions. Re-estimate the excess
    from each independent ocular baseline, rejecting a correction when
    a baseline predicts another one worse than keeping the original.
    """
    a,aa,brow,u=crown_height(reference,span)
    b,bb,_,v=crown_height(swap,span)
    changes=b*aa/bb-a
    cross=abs(changes-(changes.sum()-changes)/2.)
    noise=np.hypot(1/u,1/v)
    residual=float(np.median(changes))
    ok=(abs(changes)>cross+noise).all() and (a>brow>0)
    # Bound the extreme differential scale analytically, including
    # compression. Do not repair a completely different or cropped head.
    if ok and 1.5*abs(residual) < .5*(a-brow):
        correction=(brow,float(a),residual)
    else:
        correction=None
    return correction,dict(portraitMm=float(a),swapMm=float(b),
        discrepanciesMm=changes.tolist(),leaveOneOutMm=cross.tolist(),
        samplingMm=float(noise),calibration=correction)
