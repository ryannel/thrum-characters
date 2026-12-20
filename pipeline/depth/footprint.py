"""Measure how much of every pixel footprint remains open after projection."""
import ctypes
from functools import lru_cache
from pathlib import Path
import cv2
import numpy as np
from native_build import shared_object


@lru_cache(maxsize=1)
def _measure():
    source=Path(__file__).with_suffix('.cpp')
    path=shared_object(source,source.parents[2]/'.cache/libfootprint.so',
                       ['-std=c++17','-O3','-shared','-fPIC'],stdlib=True)
    lib=ctypes.CDLL(str(path))
    native=lib.remaining
    native.argtypes=[ctypes.c_int]*3+[ctypes.c_void_p]*4
    native.restype=ctypes.c_int
    return native


def uncovered(xyz,triangles,domain,*,interior=True):
    """Return open area in pixel² and a witness inside its largest convex piece.

    Positions are in pixel centres. The default one-pixel erosion matches the
    subsample report. The native outline is tested independently on all pixels.
    """
    raw=np.asarray(triangles)
    if raw.dtype.kind not in 'ui' or (raw.size and (raw.min()<0 or raw.max()>=len(xyz))):
        raise ValueError('Expected triangle indices into the supplied points')
    xyz=np.ascontiguousarray(xyz,np.float32)
    tri=np.ascontiguousarray(raw,np.int32)
    mask=np.ascontiguousarray(domain,np.uint8)
    if (xyz.ndim!=2 or tri.ndim!=2 or xyz.shape[1]!=3 or tri.shape[1]!=3 or
            not np.isfinite(xyz).all() or mask.ndim!=2 or not mask.size):
        raise ValueError('Invalid projected surface or pixel grid')
    if interior:
        mask=cv2.erode(mask,np.ones((3,3),'uint8'),borderType=cv2.BORDER_CONSTANT,borderValue=0)
    h,w=mask.shape
    values=np.zeros((h,w,3),'f')
    status=_measure()(w,h,len(tri),*[v.ctypes.data for v in (xyz,tri,mask,values)])
    if status:raise ArithmeticError(f'Pixel footprint clipping failed ({status})')
    y,x=np.nonzero(values[:,:,0])
    coords=np.column_stack([x,y])+values[y,x,1:]
    return coords,values[y,x,0]

