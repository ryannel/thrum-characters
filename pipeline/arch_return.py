"""Constrain a fitted upper dental arch using repeated frontal observations.

A wide smile can hide outer teeth. It supplies evidence for the visible
width, not the number of hidden crowns. Work in model millimetres.
"""
import numpy as np


def observed(study,canines):
    """Bracket the projected width of a continuous row, including both ends."""
    if not study or study.get('prior'):return
    m=study.get('mouth') or {}
    fields=m.get('regions') or {}
    if 'maxilla' not in fields:return
    rows=np.asarray(fields['maxilla'],float)
    lips=np.asarray(m.get('lips',[]),float)
    if (rows.ndim!=2 or rows.shape[1]!=3 or len(rows)<3 or not np.isfinite(rows).all() or
            lips.ndim!=2 or lips.shape[0]!=4 or lips.shape[1]<3):return
    a,b,error,quality=m.get('left'),m.get('right'),study.get('alignmentMm'),m.get('confidence')
    if any(v is None or not np.isfinite(v) for v in (a,b,error,quality)):return
    # Use the same label confidence floor as crown_study.lower_only.
    if a>=b or error<0. or not .72<=quality<=1.:return
    h=(b-a)/(lips.shape[1]-1)
    x,top,bottom=rows.T
    # A missing sampling column or a row ending at the lip is ambiguous.
    # Require at least one cell of enamel height on both outer samples.
    if error>h or np.min(np.diff(x))<=0. or np.max(np.diff(x))>1.5*h:return
    if np.any(top<=bottom) or min((top-bottom)[[0,-1]])<=h:return
    if min(x[0]-a,b-x[-1])<=h:return
    if min(.5*(a+b)-x[0],x[-1]-.5*(a+b))<=.5*canines:return
    # The last measured samples are lower bounds. The endpoints can each
    # lie as far out as the next column. Allow a further registration
    # residual when transferring this total width into the fitted camera.
    width=float(np.ptp(x))
    return width,width+2.*h+error


def upper_bound(studies,canines):
    """Wide expressions must agree on a common interval."""
    readings={}
    sources=set()
    for key in ('full','laugh','stretch'):
        shot=studies.get(key)
        sample=observed(shot,canines)
        if not sample:continue
        source=shot.get('source')
        if not source or source in sources:continue
        sources.add(source)
        readings[key]=sample
    if len(readings)<2:return
    low,high=zip(*readings.values())
    if max(low)>min(high):return
    # Keep the highest plausible value. A single wider observation can
    # protect against fitting to the more occluded side of another smile.
    return max(high),readings


def fit_return(arch,fit):
    """Integrate only the unsupported turn behind the canines.

    Preserve the curve and arc lengths in front. Stop at the existing
    occlusal fit's curvature limit, even if this leaves a width error.
    Both gums and teeth then use the same path through the entire motion.
    """
    cfg=arch.cfg
    spec=getattr(fit,'identity',None) or {}
    if (arch.lower or not spec or spec.get('captureMode')=='compact' or
            not getattr(fit,'studies',None) or cfg.get('adjust') or
            not all(k in cfg for k in ('upperCurve','upperSize','visibleArchWidth','biteRise'))):return
    if any(rec.get('override') is not None for rec in spec.get('regions',{}).get('teeth',{}).values()):return
    sizes=np.asarray(cfg['upperSize'][0],float)
    if sizes.shape!=(7,) or not np.isfinite(sizes).all() or min(sizes)<=0.:return
    from occlusal import path,MAX_TURN_RATE
    curve=cfg['upperCurve']
    begin=float(sum(sizes[:3]))
    end=float(sum(sizes[:6]))
    def extent(q):
        return float(np.ptp(arch.place(np.array([-q,q]),np.zeros(2),np.zeros(2))[:,0]))
    bound=upper_bound(fit.studies,extent(begin))
    if bound is None:return
    cap,readings=bound
    initial=extent(end)
    low,high=0.,MAX_TURN_RATE-curve[1]
    if initial<=cap or high<=0.:return
    def trial(slope):
        x,z=path(arch.s,*curve,canine=begin,extra=slope).T
        arch.x,arch.z=x,-z
        return extent(end)
    # Choose the least extra curvature reaching support at the distal
    # edge of the first molar. Stay on the wider side of the bracket.
    for _ in range(20):
        mid=.5*(low+high)
        if trial(mid)>cap:low=mid
        else:high=mid
    final=trial(low)
    return dict(observedBoundsMm=readings,limitMm=cap,firstMolarBeforeMm=initial,
                firstMolarAfterMm=final,extraRadiansPerMm=low)
