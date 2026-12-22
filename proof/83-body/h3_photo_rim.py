"""Fit only unsupported boundary vertices to the full photographic silhouette.

The measured vertices, mask, connected components, interior faces, and all
integer ray heights stay fixed. Preserve the prior edge ownership before
moving any point. A moved rim no longer lives on the half-pixel lattice.
"""
from dataclasses import replace
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image
from scipy import sparse
from scipy.sparse.linalg import spsolve
from h3_front_sensor import SOURCE, PHOTO
from h3 import digest
from sculpt.sequence import complete
from raster import sample


@lru_cache(maxsize=1)
def source():
    if digest(SOURCE)!=PHOTO:
        raise ValueError("Restore the approved photo")
    with Image.open(SOURCE) as image:
        return np.asarray(image.convert("RGB"))


def evidence(pixels):
    """Signed margin of the original warm and blue colour tests."""
    r,g,b=np.moveaxis(pixels.astype("f"),-1,0)
    warm=np.minimum(r-b-18.5,2*(r-g-6.5))
    blue=np.minimum(b-r-35.5,b-g-20.5)
    return np.maximum(warm,blue)


def crossings(view,model):
    """Recover the half-edge ownership installed by sculpt.sequence.rim_cells."""
    mask=view.foreground
    k=int(mask.sum())
    length=int((mask[:,:-1]!=mask[:,1:]).sum()+(mask[:-1]!=mask[1:]).sum())
    rim=slice(k,k+length)
    p=view.camera.project(model.xyz[rim])[:,:2]
    q=np.round(2*p)*.5
    dh=q[:,0]%1!=0
    if (len(q)!=length or not length or np.max(np.abs(q-p))>.001 or
            not np.all(dh!=(q[:,1]%1!=0))):
        raise ValueError("Expected the original half-pixel rim")
    x,y=q.astype(int).T
    step=np.column_stack([dh,~dh])*np.where(mask[y,x],1,-1)[:,None]
    ij=(q-step*.5).astype(int)
    a,b=ij.T
    i,j=(ij+step).T
    if not mask[b,a].all() or mask[j,i].any():
        raise ValueError("Wrong boundary owner")
    return rim,ij,step


def fractions(rgb,shape,ij,step,margin=.08):
    """Find the nearest colour transition between the two pixel centres.

    Extend the search by a quarter pixel to distinguish between rounding
    and a missed crossing. Preserve a small nondegenerate projected margin.
    """
    if not (0<margin<.5 and rgb.ndim==3 and rgb.shape[2]==3 and
            ij.shape==step.shape and np.all(np.abs(step).sum(axis=1)==1)):
        raise ValueError("Expected axial crossings and an RGB image")
    scale=np.array(rgb.shape[:2][::-1])/np.array(shape[::-1])
    intervals=32
    t=np.arange(-8,intervals+9)/intervals
    uv=((ij[:,None,:]+.5)+step[:,None,:]*t[None,:,None])*scale-.5
    field=evidence(sample(rgb,uv))
    a,b=field[:,:-1],field[:,1:]
    valid=(a>=0)&(b<0)
    k=np.argmin(np.where(valid,np.abs(.5*(t[:-1]+t[1:])-.5),5.),axis=1)
    i=np.arange(len(k))
    values=t[k]+(a[i,k]/np.maximum(a[i,k]-b[i,k],.001))/intervals
    # In a disagreement with the reference mask, preserve its topology.
    # An unbracketed transition is an inference. Record it explicitly.
    fallback=np.where(field[:,intervals//2+8]>=0,1.,0.)
    observed=valid.any(axis=1)
    t=np.where(observed,values,fallback)
    return np.clip(t,margin,1.-margin),dict(samples=len(i),unbracketed=int((~observed).sum()),
            nearEnd=int(((t<margin)|(t>1.-margin)).sum()),margin=margin)


def owner_gradients(view,z,ij):
    """Use the immediate interior edge derivatives, including one-sided edges."""
    x,y=ij.T
    _,n=complete(view)
    slope=[]
    for axis,(dx,dy) in enumerate(((1,0),(0,1))):
        derivatives=[]
        samples=[]
        for s in (-1,1):
            u,v=x+s*dx,y+s*dy
            good=view.foreground[v,u]
            derivatives.append(np.where(good,(z[v,u]-z[y,x])*s*view.camera.scale,0.))
            samples.append(good)
        count=np.sum(samples,axis=0)
        fallback=(-1 if axis==0 else 1)*n[y,x,axis]/np.maximum(.05,n[y,x,2])
        slope.append(np.where(count>0,np.sum(derivatives,axis=0)/np.maximum(count,1),fallback))
    return np.column_stack(slope)


def solve_heights(q,faces,k,gradients):
    """Fit the two slopes of each incident triangle, holding original vertices fixed.

    q = pixel X, pixel Y and camera height in pixels. The area weight is
    the projected triangle area. The tiny ridge anchors slivers to their
    axial extrapolations. All free vertices are outside the measured set.
    """
    if (k<1 or k>=len(q) or not len(faces) or faces.max()>=len(q) or
            gradients.shape!=(len(q)-k,2)):
        raise ValueError("Invalid fringe")
    pts=q[faces]
    r=pts[:,1,:2]-pts[:,0,:2]
    s=pts[:,2,:2]-pts[:,0,:2]
    det=r[:,0]*s[:,1]-s[:,0]*r[:,1]
    if not np.all(det<0):
        raise ValueError("Folded boundary")
    dx=np.column_stack([r[:,1]-s[:,1],s[:,1],-r[:,1]])/det[:,None]
    dy=np.column_stack([s[:,0]-r[:,0],-s[:,0],r[:,0]])/det[:,None]
    mat=np.stack([dx,dy],axis=1)
    free=faces>=k
    count=free.sum(axis=1)
    if not np.all((count>=1)&(count<=2)):
        raise ValueError("Expected a boundary with interior support")
    ids=faces.astype(np.int64)-k
    target=(gradients[np.maximum(ids,0)]*free[:,:,None]).sum(axis=1)/count[:,None]
    residual=target-np.einsum("ijk,ik->ij",mat,pts[:,:,2])
    weight=np.sqrt(-det)
    ii=np.broadcast_to(np.arange(2*len(faces)).reshape((-1,2,1)),mat.shape)
    jj=np.broadcast_to(ids[:,None,:],mat.shape)
    active=jj>=0
    a=sparse.coo_matrix(((mat*weight[:,None,None])[active],(ii[active],jj[active])),
                        shape=(2*len(faces),len(q)-k)).tocsr()
    b=(residual*weight[:,None]).ravel()
    delta=spsolve(a.T@a+sparse.eye(len(q)-k)*.001,a.T@b)
    if not np.isfinite(delta).all():
        raise ValueError("Non-finite fringe correction")
    return q[k:,2]+delta


def trace(view,mesh,rgb,*,fit=True):
    if (not np.array_equal(view.camera.R,np.eye(3)) or view.camera.offset[2]!=0. or
            view.foreground[[0,-1]].any() or view.foreground[:,[0,-1]].any()):
        raise ValueError("Expected the fixed frontal chart and a clear margin")
    rim,ij,step=crossings(view,mesh)
    t,info=fractions(rgb,view.z.shape,ij,step)
    k,l=rim.start,rim.stop
    xyz=mesh.xyz.copy()
    xy=ij+step*t[:,None]
    z=np.zeros(view.z.shape)
    z[view.foreground]=mesh.xyz[:k,2]
    x,y=ij.T
    heights=z[y,x]+(mesh.xyz[rim,2]-z[y,x])*2*t
    xyz[rim]=view.camera.unproject(np.column_stack([xy,heights])).astype("f")
    if fit:
        slopes=owner_gradients(view,z,ij)
        faces=mesh.faces[((mesh.faces>=k)&(mesh.faces<l)).any(axis=1)]
        q=view.camera.project(xyz[:l])
        q[:k,:2]=np.round(q[:k,:2])
        q[:,2]*=view.camera.scale
        xyz[rim,2]=(solve_heights(q,faces,k,slopes)/view.camera.scale).astype("f")
    return replace(mesh,xyz=xyz),info
