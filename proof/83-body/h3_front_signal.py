"""Detect periodic interference at the model output. Never filter the fields."""
import numpy as np
from scipy import fft
from depth.rays import interior


def energy(field,core):
    """Fraction of mixed-difference power near the diagonal 4-pixel period.

    Differences operate only on fully observed 2 by 2 blocks. Clipping the
    top 5% of absolute differences limits the leverage of occluding contours.
    The input is read only. Do not use a downsampled or shifted array to
    measure periodic noise at the native decoder pitch.
    """
    if field.ndim!=2 or field.shape!=core.shape or core.dtype!=bool:
        raise ValueError("Check frequency sample")
    inside=core[:-1,:-1]&core[1:,:-1]&core[:-1,1:]&core[1:,1:]
    if not inside.any() or not np.isfinite(field[core]).all():
        raise ValueError("Need finite interior cells")
    d=np.diff(np.diff(field.astype("f"),axis=0),axis=1)
    cap=float(np.percentile(np.abs(d[inside]),95))
    if cap==0:
        return 0.
    high=np.clip(np.where(inside,d,0.),-cap,cap)
    # Pad the FFT to avoid large prime factors on cropped grids.
    h,w=(fft.next_fast_len(x) for x in field.shape)
    power=np.abs(fft.fft2(high,s=(h,w)))**2
    fy=np.abs(np.abs(fft.fftfreq(h))-.25)<.04
    fx=np.abs(np.abs(fft.fftfreq(w))-.25)<.04
    return round(float(power[np.ix_(fy,fx)].sum(dtype=float)/max(1e-20,power.sum(dtype=float))),6)


def reversed_edges(x,core):
    """Fraction of horizontal edges with swapped left-to-right camera X."""
    if x.shape!=core.shape or core.dtype!=bool or not np.isfinite(x[core]).all():
        raise ValueError("Check pointmap sample")
    dx=np.diff(x,axis=1)[core[:,1:]&core[:,:-1]]
    if not len(dx):
        raise ValueError("No edges")
    return dict(edges=len(dx),reversed=int((dx<=0).sum()))
