"""First-hit hemispherical light on exported triangles, independent of sensors."""
import ctypes as ct
import numpy as np
from .field import library
from .surface import normals


def visible(vertices,faces,span,*,rays=104,jobs=4,falloff=.48):
    if (span<=0 or not np.isfinite(span) or not np.isfinite(falloff) or falloff<=0 or
            not 1<=jobs<=16 or rays<max(jobs,6)):
        raise ValueError('Invalid hemisphere integration settings')
    v=np.ascontiguousarray(vertices,dtype='f')
    t=np.ascontiguousarray(faces,dtype='i')
    if (not len(t) or v.ndim!=2 or t.ndim!=2 or v.shape[1]!=3 or t.shape[1]!=3
            or t.min()<0 or t.max()>=len(v) or not np.isfinite(v).all()):
        raise ValueError('Invalid sky geometry')
    # Centre to keep the parallel coordinates in the same precision band.
    v=v-v.mean(0,dtype=float).astype('f')
    n=np.ascontiguousarray(normals(v,t),dtype='f')
    scale=min(128./span,1800./max(1.e-9,np.linalg.norm(np.ptp(v,axis=0))))
    result=np.zeros(len(v),'f')
    fn=library("visibility").visible
    fn.argtypes=[ct.c_void_p]*3+[ct.c_int]*4+[ct.c_float]*2+[ct.c_void_p]
    fn.restype=ct.c_int
    code=fn(v.ctypes.data,t.ctypes.data,n.ctypes.data,len(v),len(t),rays,jobs,scale,span*falloff,result.ctypes.data)
    if code or not np.isfinite(result).all():
        raise ValueError('Invalid illumination')
    return result

