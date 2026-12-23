"""Identify the repeated four-pixel diagonal error in registered depth readings.

The fitted term is a quadrature pair for one measured carrier. Neither input
nor output is resampled. Keep the unmodified observations and the estimated
bias. Fitting on a single depth reading without translation evidence is invalid.
"""
import cv2
import numpy as np


def mixed(x):
    return x[:-1,:-1]+x[1:,1:]-x[:-1,1:]-x[1:,:-1]


def common(mask):
    return mask[:-1,:-1]&mask[1:,1:]&mask[1:,:-1]&mask[:-1,1:]


def carrier(shape):
    y,x = np.ogrid[:shape[0],:shape[1]]
    phase = (x-y)%4
    return tuple(np.asarray(q,dtype=float)[phase] for q in ([1,0,-1,0],[0,1,0,-1]))


def fit(z,raw,support,*,pitch=16,adaptive=False):
    """Least squares amplitude of the decoder carrier from complete 2 × 2 cells.

    For sin/cos(pi/2 * (x-y)) the forward mixed difference is twice the
    original value. Pair opposite phases within each detector period to
    cancel constant mixed curvature. Reject strong bends and unsupported
    sites. The only possible change is the measured periodic component.
    """
    if z.shape!=support.shape or z.ndim!=2 or support.dtype!=bool or raw.shape!=z.shape or pitch%4 or pitch<8:
        raise ValueError("Check phase support")
    if not (np.isfinite(z[support]).all() and np.isfinite(raw[support]).all()):
        raise ValueError("Invalid measured ranges")
    live = common(support)
    d = mixed(z.astype(float))
    single = mixed(raw.astype(float))
    if live.sum()<128:
        raise ValueError("Too few complete depth cells")
    cap = np.percentile(abs(d[live]),90)
    first = np.percentile(abs(single[live]),90)
    if first<max(4*cap,1.e-10):
        raise ValueError("No substantial change at the detector period")
    def square(q,k):
        return cv2.boxFilter(q.astype(float),-1,(k,k),normalize=False,borderType=cv2.BORDER_CONSTANT)
    def window(q):
        if adaptive:
            # Triangular weighting of detector phase measurements only.
            # Two four-cell sums have the mass of one 8 × 8 sum after /4.
            return square(square(q,4),4)/4.
        return square(q,pitch)

    ceiling = 2.*cap
    if adaptive:
        if pitch!=8:
            raise ValueError("The adaptive response was verified at eight detector cells")
        # Estimate local carrier strength from the difference between
        # repeated measurements. Relief shared by those reads cancels.
        power = np.where(live,np.minimum(abs(single-d),first*3.)**2,0.)
        local = np.sqrt(np.maximum(0.,square(power,pitch)))/pitch
        ceiling = np.maximum(ceiling,.12*local)
    clipped = np.clip(d,-ceiling,ceiling)
    delta = np.zeros_like(z,dtype=float)
    for basis in carrier(z.shape):
        a = basis[:-1,:-1]
        phases = []
        for sign in (-1,1):
            use = live&(a==sign)
            mass = window(use)
            value = window(np.where(use,clipped,0.))
            phases.append((value/np.maximum(mass,1.),mass))
        strength = (phases[1][0]-phases[0][0])*.25
        weight = np.minimum(phases[0][1],phases[1][1])/(pitch**2/4)
        delta[:-1,:-1] += a*strength*np.minimum(1.,weight*2.)
    delta[~support] = 0.
    return delta.astype("f")
