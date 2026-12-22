"""Infer a smooth opposite range where a frontal stamp has no counterview.

Use the same half-pixel contour as the hollow. Extend rim range harmonically
and use the torsion function of the silhouette for a rounded section. A disc
has a quadratic squared half-width, so this interpolation has a vertical
tangent at the rim. It never uses the depth of a central facial feature to
guess the shape of the opposite side.
"""
from dataclasses import dataclass
import cv2
import numpy as np
from scipy import ndimage as ndi, sparse
from scipy.sparse.linalg import spsolve
from h3_closure import paired, on_grid


@dataclass
class Dome:
    mid: np.ndarray
    radius: np.ndarray
    front: np.ndarray
    mask: np.ndarray
    scale: float


def smooth(a,sigma):
    return cv2.GaussianBlur(np.asarray(a,'d'),(0,0),sigma)


def harmonic(mask,front,scale):
    if (mask.shape!=front.shape or not mask.any() or mask.dtype!=bool or
            mask[[0,-1]].any() or mask[:,[0,-1]].any() or not scale>0):
        raise ValueError('A positive scale and a margin around the silhouette are required')
    idx=np.full_like(mask,-1,dtype='i')
    n=int(mask.sum())
    idx[mask]=np.arange(n)
    pairs=[]
    for dy,dx in ((1,0),(0,1)):
        j=idx[1:,1:]
        i=idx[1-dy:len(idx)-dy,1-dx:idx.shape[1]-dx]
        both=(i>=0)&(j>=0)
        pairs.append(np.array([i[both],j[both]]))
    i,j=np.hstack(pairs)
    a=sparse.csr_matrix((np.ones(len(i)),(i,j)),shape=(n,n))
    a=a+a.T
    degree=np.diff(a.indptr)
    # A missing neighbour terminates at the rim half a pixel away.
    rim=2.*(4-degree)
    b=np.column_stack([rim*front[mask],np.full(n,2./scale**2)])
    q=spsolve(sparse.diags(degree+rim,format='csc')-a,b,permc_spec='MMD_AT_PLUS_A')
    mid=np.zeros_like(front,float)
    r2=mid.copy()
    mid[mask]=q[:,0]
    r2[mask]=q[:,1]
    if not np.isfinite(q).all() or np.any(q[:,1]<=0):
        raise ValueError('Invalid harmonic chart')
    return Dome(mid,np.sqrt(r2),np.where(mask,front,0.),mask,scale)

def evidence(front,cam,dome,outer,seen,images,model):
    """Distinguish observations of the far surface from a truncated field."""
    region=seen & dome.mask & (outer<dome.front-1./cam.scale)
    xyz=front.xyz[:int(dome.mask.sum())][region[dome.mask]].copy()
    xyz[:,2]=outer[region]
    weights=np.zeros(len(xyz))
    for image in images[1:]:
        c=image.camera
        h,z=on_grid(c,model,image.z.shape)
        q=c.project(xyz)
        x,y=np.rint(q[:,:2]).astype(int).T
        valid=(x>=0)&(x<h.shape[1])&(y>=0)&(y<h.shape[0])
        x=x.clip(0,h.shape[1]-1)
        y=y.clip(0,h.shape[0]-1)
        visible=(h[y,x]>=0)&(np.abs(z[y,x]-q[:,2])<.006)
        reliable=valid&visible&image.valid[y,x]&image.domain[y,x]
        delta=np.where(reliable,image.z[y,x]-q[:,2],1.)
        w=1./(1.+(delta/.034)**2)
        weights+=np.where(reliable,w,0.)
    w=np.zeros_like(dome.radius)
    w[region]=np.clip(weights,0.,1.)
    return w


def posterior(dome,outer,seen,weight):
    """Estimate a rounded section and let the measured back replace it."""
    r=dome.radius
    m=dome.mask
    def mean(value,sigma,w):
        return smooth(w*value,sigma)/np.maximum(smooth(w,sigma),.000001)
    # Estimate depth at low frequency. Ears, eyes, lips and other local
    # features should not be recreated on the unobserved far surface.
    s=.018*dome.scale
    base=mean(dome.front-dome.mid,s,r)/np.maximum(mean(r,s,r),.003)
    bias=np.clip(.53+.60*base,.55,1.4)
    reference=dome.mid-r*bias
    valid=seen&m&(outer<dome.front-.001)
    radius=np.where(valid,dome.mid-outer,0.)
    # An unobserved field can still put a conservative limit on the
    # silhouette. Treat that separately from a depth observation.
    factor=np.clip(radius/np.maximum(r,.0001),.18,2.4)
    conf=np.where(valid,np.clip(1.7*weight,0.,1.),0.)
    conf=np.maximum(conf,np.where(valid&(outer>reference),.35,0.))
    band=r*np.clip(r/.024,0.,1.)
    amplitude=smooth(band*(conf*factor+(1.-conf)*bias),s*.41)
    guess=amplitude/np.maximum(smooth(band,s*.41),.000001)
    broad=dome.mid-r*guess
    # Preserve local relief wherever observed, suppress isolated steps
    # at mask edges and where the coarse field crosses into a limb.
    ratio=conf*np.clip((r-.005)/.032,0.,1.)
    dz=np.where(valid,outer-broad,0.)
    amount=ratio/(1.+(dz/.029)**2)
    result=broad+mean(dz,1.65,amount)*smooth(amount,2.5)
    result=np.minimum(result,dome.front-1./dome.scale)
    return np.where(m,result,0.)


def propose(front,cam,dome,model,images):
    seen,outer=paired.far_depth(cam,model,dome.mask.shape)
    weight=evidence(front,cam,dome,outer,seen,images,model)
    z=posterior(dome,outer,seen,weight)
    return paired.join(front,cam,dome.mask,z),dict(observed=int((weight>0).sum()),
                            total=int(dome.mask.sum()))
