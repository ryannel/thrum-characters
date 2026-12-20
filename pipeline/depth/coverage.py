"""Super-sample actual projected faces. Test for interior leaks at arbitrary scale."""
import ctypes
from functools import lru_cache
from pathlib import Path
import cv2
import numpy as np
from native_build import shared_object


@lru_cache(maxsize=1)
def _raster():
    source=Path(__file__).with_suffix('.cpp')
    lib=source.parents[2]/'.cache/liboccupancy.so'
    shared_object(source,lib,['-std=c++17','-O3','-shared','-fPIC'],stdlib=True)
    f=ctypes.CDLL(str(lib)).occupancy
    f.argtypes=[ctypes.c_int]*4+[ctypes.c_void_p]*3
    f.restype=None
    return f


def occupancy(xyz,tri,width,height,grid=4):
    xyz=np.ascontiguousarray(xyz,np.float32)
    tri=np.ascontiguousarray(tri,np.int32)
    if (xyz.ndim!=2 or tri.ndim!=2 or xyz.shape[1]!=3 or tri.shape[1]!=3 or
            not np.isfinite(xyz).all() or (tri.size and (tri.min()<0 or tri.max()>=len(xyz))) or
            grid not in (1,2,3,4)):
        raise ValueError('Invalid projected surface or sample grid')
    hits=np.zeros((height,width),np.uint16)
    _raster()(width,height,len(tri),grid,xyz.ctypes.data,tri.ctypes.data,hits.ctypes.data)
    return hits


COUNTS=np.array([i.bit_count() for i in range(1<<16)],dtype=np.uint8)


def gaps(xyz,tri,domain,grid=4):
    """Report partial holes separately from the native outline.

    Restrict this additional test to the one-pixel interior. Every boundary
    sample remains in the primary coverage, depth and normal tests.
    """
    inside=cv2.erode(domain.astype('uint8'),np.ones((3,3),'uint8'),
                     borderType=cv2.BORDER_CONSTANT,borderValue=0)>0
    fields=occupancy(xyz,tri,*domain.shape[::-1],grid)
    return grid*grid-COUNTS[fields],inside,grid*grid

