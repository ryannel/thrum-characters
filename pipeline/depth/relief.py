"""Integrate measured camera normals with a screened range constraint.

The unknown is height on fixed pixel rays. The correction to input depth
has homogeneous Neumann boundary conditions on the rectangle. Invalid
edges contribute no slope change. All distances are in model units.
"""
from scipy.fft import dctn,idctn
import numpy as np
import cv2


def integrate(z,n,valid,pitch,length,*,edge_scale=None):
    if not (pitch>0 and length>0 and valid.any() and n.shape==z.shape+(3,)
            and z.shape==valid.shape and np.isfinite(z[valid]).all()):
        raise ValueError('Expected registered finite depths and normal directions')
    z=np.where(valid,z,0).astype('f')
    rhs=np.zeros_like(z)
    for axis,sign in ((1,-1),(0,1)):
        a,b=[(slice(None),s) if axis else (s,slice(None)) for s in (slice(None,-1),slice(1,None))]
        nz=.5*(n[a][...,2]+n[b][...,2])
        g=.5*sign*(n[a][...,1-axis]+n[b][...,1-axis])
        delta=z[b]-z[a]
        wt=valid[a]&valid[b]&(nz>0)
        # Keep the measured depth step where a single-valued slope fails.
        desired=g/np.maximum(nz,.1)/pitch
        confidence=np.minimum(nz/.25,1)
        if edge_scale is not None:
            confidence=confidence/(1+((desired-delta)/edge_scale)**4)
        flux=np.where(wt,(desired-delta)*confidence,0)
        rhs[a]-=flux
        rhs[b]+=flux
    def spectrum(k):
        return 4*np.sin(np.arange(k,dtype='f')*(np.pi/(2*k)))**2
    denom=spectrum(len(z))[:,None]+spectrum(z.shape[1])[None]+1/(length*pitch)**2
    correction=idctn(dctn(rhs,workers=3)/denom,workers=3)
    return np.where(valid,z+correction,0)


def mesh(z,mask,camera,stride=1):
    """Organised range surface. No triangles bridging holes in the mask."""
    y,x=np.nonzero(mask[::stride,::stride])
    v=camera.unproject(np.c_[x*stride,y*stride,z[y*stride,x*stride]])
    ids=np.full(mask[::stride,::stride].shape,-1,np.int32)
    ids[y,x]=np.arange(len(v))
    a,b,c,d=ids[:-1,:-1],ids[1:,:-1],ids[1:,1:],ids[:-1,1:]
    ok=(cv2.erode(mask.astype('uint8'),np.ones((stride+1,stride+1),'uint8'),anchor=(0,0))
        [::stride,::stride][:-1,:-1].astype(bool))
    return v,np.vstack([np.column_stack([i[ok] for i in triple]) for triple in [(a,b,c),(a,c,d)]])

