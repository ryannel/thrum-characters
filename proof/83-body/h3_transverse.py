"""Second opinion on transverse intersections, starting from the GLB bytes."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import numpy as np
from h3_closure import ROOT, key, digest
from native_build import shared_object


@lru_cache(maxsize=1)
def load():
    src=Path(__file__).with_suffix('.cpp')
    sources=(src,ROOT/'pipeline/projector.cpp')
    flags=['-std=c++17','-O3','-ffp-contract=off','-shared','-fPIC']
    ident=key([flags,[digest(p) for p in sources]])[:14]
    output=ROOT/'.cache'/('libtransverse-'+ident+'.so')
    lib=ct.CDLL(str(shared_object(src,output,flags,stdlib=True)))
    lib.audit.argtypes=[ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_void_p]
    lib.audit.restype=ct.c_int
    return lib


def detect(vertices,triangles):
    v=np.ascontiguousarray(vertices,'f')
    if (v.ndim!=2 or v.shape[1]!=3 or triangles.ndim!=2 or triangles.shape[1]!=3
            or triangles.dtype.kind not in 'ui' or not len(triangles) or triangles.min()<0
            or triangles.max()>=len(v) or not np.isfinite(v).all()):
        raise ValueError('Invalid surface')
    f=np.ascontiguousarray(triangles,'i')
    marked=np.zeros(len(f),np.uint8)
    pairs=load().audit(len(f),v.ctypes.data,f.ctypes.data,marked.ctypes.data)
    if pairs<0:
        raise ValueError('Index missed a degenerate triangle')
    return pairs,marked.astype(bool)
