"""Identify a normal sample that belongs to a different visible layer.

Near a depth discontinuity, matching a slope at the same image pixel can
stamp a second edge onto the foreground. Require comparable depth ordering
over the footprint. A global translation or gain in measured range is not
in itself a layer change. Excludes no observations from evaluation.
"""
import cv2
import numpy as np
from base import ramp


def consistency(measured, rendered, overlap, span, px, *, radius=.032, spread=.055):
    if min(radius,spread,span,px)<=0:
        raise ValueError('Nonpositive depth support scale')
    if measured.shape!=rendered.shape or measured.shape!=overlap.shape:
        raise ValueError('Range, surface and visibility must share a camera')
    sigma=max(.75,radius*span*px)
    ok=overlap&np.isfinite(measured)&np.isfinite(rendered)
    if not np.any(ok):
        return np.zeros_like(measured,'f')
    def avg(x):
        return cv2.GaussianBlur(np.float32(x),(0,0),sigma)
    size=avg(ok)
    def center(d):
        # Centre range first to make the covariance stable across units.
        mid=np.median(d[ok][::32])
        v=np.where(ok,(d-mid)/span,0.).astype('f')
        return v,avg(v)
    a,u=center(measured)
    b,v=center(rendered)
    aa=np.maximum(0.,size*avg(a*a)-u*u)
    bb=np.maximum(0.,size*avg(b*b)-v*v)
    ab=size*avg(a*b)-u*v
    contrast=np.sqrt(np.maximum(aa,bb))/np.maximum(.05,size)
    # A perfectly correlated step supplies the correct normal even with
    # a different measured range scale. A displaced step does not.
    correlation=np.clip(ab/np.maximum(np.sqrt(aa*bb),1.e-10),0.,1.)
    trust=ramp(.31,.93,correlation)
    strength=ramp(spread*.5,spread*1.5,contrast)
    return np.float32(ok*(1.-strength*(1.-trust)))


