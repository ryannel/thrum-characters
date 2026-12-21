"""Reject silhouettes that cannot coexist in the registered parallel cameras.

This is a permissive test, independent of the depth images and any fitted
mesh. In each other image, a point is allowed anywhere in the measured
foreground pixel square plus an explicit registration tolerance. Enlarge
that region again for discretisation of the search along the source ray.
"""
from types import SimpleNamespace
import cv2
import numpy as np
from depth.accumulate import seek


def cover(source, peer, step, tolerance):
    if any(getattr(v.camera,'inverse_distance',0.) for v in (peer,source)):
        raise ValueError("This diagnostic requires parallel cameras")
    mask=peer.foreground
    if mask.dtype!=bool or mask.ndim!=2 or not mask.any():
        raise ValueError("Need a measured silhouette")
    speed=np.max(np.abs(peer.camera.R[:2]@source.camera.R[2]))*peer.camera.scale
    # At worst a sample lies step/2 away in Z. Rounding its projection to
    # the nearest pixel adds half a pixel per axis. The measured pixel
    # already extends half a pixel. Include round-off conservatively.
    extent=tolerance+1.+step*.5*speed
    pad=int(np.floor(extent+1.e-4))
    if (mask[:pad+1].any() or mask[-pad-1:].any() or
            mask[:,:pad+1].any() or mask[:,-pad-1:].any()):
        raise ValueError("A silhouette is too close to the crop for this test")
    expanded=cv2.dilate(mask.astype('uint8'),np.ones((2*pad+1,2*pad+1),'uint8'))
    # Bilinear lookup in the head ray matcher gives at least .25 weight
    # to the closest pixel. An inside corner must be enough to pass.
    depth=np.where(expanded,1.e6,-1.e4).astype('f')
    return SimpleNamespace(camera=peer.camera,depth=depth)


def impossible(source, peers, span, *, step=.003, tolerance=1., take=None):
    """Test pixel centres, within one design height of the camera's origin plane."""
    if (not peers or len(peers)>16 or not np.isfinite([step,tolerance,span]).all()
            or not 0<step<span<100 or tolerance<0 or source.name in [p.name for p in peers]):
        raise ValueError("Check the independent views, spacing and scene scale")
    locks=SimpleNamespace(locks=[cover(source,p,step,tolerance) for p in peers])
    occupied=source.foreground
    y,x=np.where(occupied if take is None else occupied&take)
    out=np.zeros_like(occupied)
    if len(x):
        offsets=seek(source.camera,np.c_[x,y],np.full(len(x),source.camera.offset[2]),locks,
                     -span,span,stride=step,shrink=0,margin=0,iterations=0)
        out[y,x]=~np.isfinite(offsets)
    return out
