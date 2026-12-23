"""Inspect a one-sample opening at the diagonal cut of two neighbouring surfaces.

A split mesh can still meet in projection. The photo must show a continuous
background path before a wider cut can be considered. No colour, depth,
normal or support arrays are filled by this operation.
"""
from dataclasses import dataclass

import numpy as np
from scipy import ndimage


@dataclass(frozen=True)
class Opening:
    origin: tuple
    step: tuple

    def local(self, xy):
        return (xy-self.origin)*self.step

    def centre(self, scale):
        return (np.asarray(self.origin)+.5+.5*np.asarray(self.step))*scale-.5


def contacts(mask):
    """Only isolated background samples with a single diagonal exit."""
    if mask.ndim!=2 or mask.dtype!=bool or min(mask.shape)<3 or mask[0,0]:
        raise ValueError("Check foreground and exterior")
    labels,_=ndimage.label(~mask)
    single=np.flatnonzero(np.bincount(labels.ravel())==1)
    y,x=np.nonzero(np.isin(labels,single)&~mask)
    for u,v in zip(x,y,strict=True):
        if not (0<u<mask.shape[1]-1 and 0<v<mask.shape[0]-1):
            continue
        part=labels[v-1:v+2,u-1:u+2]
        dy,dx=np.nonzero(part==labels[0,0])
        if len(dx)==1 and (part>0).sum()==2 and dx[0]!=1 and dy[0]!=1:
            yield Opening((int(u),int(v)),(int(dx[0])-1,int(dy[0])-1))


@dataclass(frozen=True)
class Evidence:
    background: np.ndarray
    sides: np.ndarray
    threshold: float
    maximum: float

    @property
    def clear(self):
        return self.threshold>0 and self.maximum<=self.threshold

    def distance(self, pixels):
        return np.linalg.norm(pixels-self.background,axis=-1)


def inspect(photo, gap, scale):
    """Compare the connecting path with the backing and both flanks.

    Sample relative to the body pitch. Test every original pixel removed
    by a proposed cut separately. A weak or clipped probe is inconclusive.
    """
    if (photo.ndim!=3 or photo.shape[2]!=3 or photo.dtype!=np.uint8 or
            not np.isfinite(scale) or scale<2.):
        raise ValueError("Expected a denser RGB camera")
    axis=np.array(gap.step)/np.sqrt(2.)
    across=axis*[-1.,1.]
    def line(l,t):
        xy=gap.centre(scale)+scale*(np.array(l)[...,None]*axis+np.array(t)[...,None]*across)
        if (xy<0).any() or (xy>np.array(photo.shape[1::-1])-1).any():
            raise ValueError("Clipped colour witness")
        # Work only in a local window of the original exposure.
        x0,y0=np.floor(xy.min(axis=0)).astype(int)
        x1,y1=np.ceil(xy.max(axis=0)).astype(int)+1
        data=photo[y0:y1,x0:x1,:].astype(float)
        return np.stack([ndimage.map_coordinates(chan,(xy-[x0,y0])[:,::-1].T,order=1)
                         for chan in np.moveaxis(data,-1,0)],axis=1)
    bg=np.median(line(7.,np.linspace(-.5,.5,5)),axis=0)
    sides=np.array([np.median(line(0.,k*np.linspace(2.,4.5,11)),axis=0) for k in (-1,1)])
    contrast=np.linalg.norm(sides-bg,axis=1).min()
    threshold=min(24.,.4*contrast) if contrast>=36. else 0.
    distance=np.linalg.norm(line(np.linspace(-.8,.8,2*int(np.ceil(scale*2))+1),0.)-bg,axis=1)
    return Evidence(bg,sides,float(threshold),float(distance.max()))

@dataclass
class Trim:
    xyz: np.ndarray
    faces: np.ndarray
    parent: np.ndarray
    fraction: np.ndarray
    cut: np.ndarray


def trim(camera, xyz, faces, gap, width, support):
    """Clip the local triangles to a tapered opening in screen space.

    Input is one cell previously split by contact.separate. Keep vertices
    and face indices in place. The two sides of the strip have independent
    heights. New points are intersections on the original 3D edges, shared
    across neighbouring faces. Do not cut through an outside cell edge.
    """
    if (not 0.<width<1. or support.shape!=(len(xyz),) or len(faces)==0 or
            not np.isfinite(xyz).all() or not np.isfinite(support).all()):
        raise ValueError("Check opening, surface and support")
    chart=camera.project(xyz)
    local=gap.local(chart[:,:2])
    if (local<-.001).any() or (local>1.001).any():
        raise ValueError("Expected one camera cell")
    delta=local[:,0]-local[:,1]
    bank=np.where(abs(delta)<.001,0,np.sign(delta))
    if (np.max(bank[faces],axis=1)*np.min(bank[faces],axis=1)<0).any():
        raise ValueError("Separate the diagonal before trimming it")
    zero=bank==0
    side=np.sign(bank[faces].sum(axis=1))
    if (side==0).any():
        raise ValueError("Empty triangle on the diagonal")
    both=[]
    for s in (-1,1):
        ids=np.unique(faces[side==s])
        both.append(ids[zero[ids]])
    a,b=both
    if (len(a)<2 or len(a)!=len(b) or np.intersect1d(a,b).size or
            np.max(abs(np.sort(local[a,0])-np.sort(local[b,0])))>.001):
        raise ValueError("Expected two independent, matched banks")
    position=local.sum(axis=1)-1.
    taper=1.-abs(position)
    phi=abs(delta)-width*taper
    if (np.any(phi[~zero]<=.0001) or np.any(phi[zero]>=-.0001) or np.any(support[zero]) or
            np.any(taper[zero]<.001) or
            np.any((position[faces].min(1)<-.001)&(position[faces].max(1)>.001))):
        raise ValueError("Cut would change adjacent or supported geometry")
    shared={}
    new=[]
    def crossing(i,j):
        i,j=sorted((int(i),int(j)))
        if (i,j) not in shared:
            shared[i,j]=len(xyz)+len(new)
            t=phi[i]/(phi[i]-phi[j])
            # Convert screen interpolation to a point on the world edge.
            q=1.-camera.inverse_distance*chart[[i,j],2]
            alpha=t*q[0]/((1.-t)*q[1]+t*q[0])
            new.append(xyz[i]+alpha*(xyz[j]-xyz[i]))
        return shared[i,j]
    first,rest,parents=[],[],[]
    for k,f in enumerate(faces):
        poly=[]
        for i,j in zip(f,np.roll(f,-1),strict=True):
            if phi[i]>0.:
                poly.append(i)
            if (phi[i]>0.)!=(phi[j]>0.):
                poly.append(crossing(i,j))
        if len(poly) not in (3,4):
            raise ValueError("Expected a visible portion of every face")
        first.append(poly[:3])
        if len(poly)==4:
            rest.append([poly[0],poly[2],poly[3]])
            parents.append(k)
    numbers=np.r_[np.arange(len(faces)),np.array(parents,dtype=int)]
    result=np.array(first+rest,dtype=faces.dtype)
    # Reuse the old diagonal slots. No original corner changes index.
    cut=np.flatnonzero(zero)
    if len(new)<len(cut):
        raise ValueError("Expected at least two cut intersections per bank")
    fresh=np.vstack([xyz,np.array(new)[len(cut):]])
    fresh[cut]=new[:len(cut)]
    slots=np.r_[cut,np.arange(len(xyz),len(fresh))]
    added=result>=len(xyz)
    result[added]=slots[result[added]-len(xyz)]
    p=camera.project(fresh)[:,:2]
    def area(t):
        A,B,C=p[t.T]
        u,v=(B-A).T
        r,s=(C-A).T
        return r*v-u*s
    # Compare areas against the original triangles before slot reuse.
    old=chart[faces,:2]
    u,v=(old[:,1]-old[:,0]).T
    r,s=(old[:,2]-old[:,0]).T
    before=r*v-u*s
    after=area(result)
    if (before<=0.).any() or (after<=0.).any():
        raise ValueError("Winding changed during trim")
    return Trim(fresh,result,numbers,after/before[numbers],cut)
