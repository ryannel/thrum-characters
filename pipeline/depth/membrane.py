"""Least squares on an image with variable fidelity and open boundaries."""
from pathlib import Path
import ctypes
import numpy as np
from native_build import shared_object
from base import ROOT


def solve(data,weight,gradients,edges,*,initial=None,iterations=24,tol=1.e-5):
    """Minimise sum w*(z-data)^2 + sum c*(z[b]-z[a]-g)^2.

    Gradients and conductances are pairs of (horizontal, vertical) arrays
    on pixel edges. Each connected region should have a positive weight.
    """
    if data.ndim!=2:raise ValueError('Need scalar samples')
    h,w=data.shape
    d=np.ascontiguousarray(np.broadcast_to(weight,data.shape),'f')
    base=np.ascontiguousarray(initial if initial is not None else data,'f')
    z=np.zeros_like(base)
    rhs=np.ascontiguousarray((data-base)*d,'f')
    cs=[]
    for axis,g,c in zip((1,0),gradients,edges,strict=True):
        a,b=((np.s_[:,:-1],np.s_[:,1:]) if axis else (np.s_[:-1],np.s_[1:]))
        m=np.zeros((h,w),'f')
        m[a]=c
        flux=m[a]*(g-(base[b]-base[a]))
        rhs[a]-=flux
        rhs[b]+=flux
        cs.append(m)
    if z.shape!=(h,w) or not np.isfinite(rhs).all() or not np.isfinite(z).all() or min(d.min(),*(c.min() for c in cs))<0.:
        raise ValueError('Invalid screened Poisson problem')
    lib=shared_object(Path(__file__).with_suffix('.cpp'),ROOT/'.cache/libmembrane.so',
                       ['-std=c++17','-O3','-shared','-fPIC'],stdlib=True)
    integrate=ctypes.CDLL(str(lib)).membrane
    integrate.argtypes=[ctypes.c_int]*3+[ctypes.c_float]+[ctypes.c_void_p]*5
    integrate.restype=ctypes.c_int
    integrate(w,h,iterations,tol,*(f.ctypes.data for f in [d,*cs,rhs,z]))
    if not np.isfinite(z).all():raise ArithmeticError('Non-finite grid solve')
    return base+z

