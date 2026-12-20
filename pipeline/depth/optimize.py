"""Bounded depth-only fitting in an arbitrary linear displacement basis.

Use the same visibility and differential as fusion.increment. A changing
first-hit surface is a non-smooth objective. Re-render a trial before
acceptance, and damp poorly observed columns on early iterations. Keep
the objective in source space. Camera, masks and gauge are immutable.
"""
from dataclasses import replace
import numpy as np
from . import fusion


def loss(v,t,views,width):
    """Mean bounded squared error per camera. A missing ray has maximal cost.

    Equal weight across cameras guards against resolution bias. This is a
    line search, never an acceptance score. Every pixel is still tested by
    evaluate, with its separately measured precision.
    """
    totals = {}
    for o in views:
        hit,_,d = o.render(v,t)
        ok = o.valid&(hit>=0)
        diff = (d[ok].astype(float)-o.z[ok])/width
        n = int(o.valid.sum())
        missing = n-int(ok.sum())
        totals[o.name] = dict(missing=missing,valid=n,
                               cost=float((np.sum(1.-1./(1.+diff**2))+missing)/n))
    return float(np.mean([r['cost'] for r in totals.values()])),totals


def solve(v,t,views,maps,*,iterations=24,stop=0.,width=None,prior=None,check=None):
    """Trust-limited Gauss-Newton for registered ranges on a free mesh.

    width is the physical Cauchy half-weight. The default is two image
    samples at the median sampling pitch. Damping is relative to the
    largest diagonal of the normal equations. A successful step quarters
    the diagonal damping, restoring poorly observed modes as the visible
    surface becomes accurate. A failure increases damping. No target shape,
    vertex correspondence, view labels or anatomical scale are used.

    The caller owns any anatomical constraints via check(before, trial).
    Return the last accepted surface and the history, including rejections.
    """
    views = tuple(views)
    if not views or len(set(o.name for o in views))!=len(views):
        raise ValueError('Expected distinct observation names')
    pitch = float(np.median([1./o.camera.scale for o in views]))
    width = 2.*pitch if width is None else float(width)
    if (not np.isfinite(width) or width<=0 or not np.isfinite(stop) or stop<0 or
            not isinstance(iterations,int) or iterations<=0):
        raise ValueError('Expected a positive width and iteration count')
    points = np.asarray(v,float).copy()
    cost,by_view = loss(points,t,views,width)
    settings = fusion.Settings(width=width)
    damping = 1./16
    steps = []
    for _ in range(iterations):
        step = dict(before=cost,byView=by_view,width=width,damping=damping,trials=[],maxStep=0.)
        steps.append(step)
        if not cost:
            break
        x,stats = fusion.increment(points,t,views,maps,
                replace(settings,ridge=damping),prior=prior)
        delta = fusion.apply(maps,x)
        peak = float(np.linalg.norm(delta,axis=1).max())
        step.update(views=stats,unboundedStep=peak)
        if peak<=stop:
            break
        # A weakly observed control cannot take a larger step than the
        # current error envelope, with a floor at one robust radius.
        radius = max(width,*(r['rangeP95'] for r in stats.values()))
        gain = min(1.,radius/peak)
        for _ in range(7):
            trial = points+gain*delta
            record = dict(gain=gain)
            step['trials'].append(record)
            if check is None or check(points,trial):
                value,summary = loss(trial,t,views,width)
                record['cost'] = value
                if value<cost:
                    points,cost,by_view = trial,value,summary
                    damping = max(settings.ridge,damping/4.)
                    step.update(maxStep=gain*peak,after=value)
                    break
            else:
                record['rejected'] = True
            gain *= .5
        else:
            if damping>=1. or peak<=pitch*np.finfo('f').eps**.5:
                break
            damping *= 4.
    return points,steps
