"""Preserve registered contour components during later surface integration.

An edge in one measurement determines only its screen-space perpendicular.
Nearby cameras contribute independent rank-one constraints. Propagate on
the actual connected mesh to avoid transmitting a lock across empty space.
"""
from dataclasses import dataclass
import numpy as np
from scipy.spatial import cKDTree
from .surface import average
from .fairing import smooth,iterations
from .occluding import rows_for


@dataclass
class Anchors:
    start: np.ndarray
    matrix: np.ndarray
    force: np.ndarray
    radius: float

    def project(self,v,axis,area,strength):
        # Linearize the same energy at every solve. A sequence of weak
        # projections is free to drift if the reference resets each time.
        if len(v)!=len(self.start) or strength<0:
            raise ValueError('Invalid constraint support')
        residual=self.force-np.einsum('ijk,ik->ij',self.matrix,v-self.start)
        weight=area*(strength/self.radius**2)
        return (weight*np.einsum('ijk,ij,ik->i',self.matrix,axis,axis),
                weight*np.einsum('ij,ij->i',residual,axis))


def accumulate(v,t,rows,radius,bias):
    if radius<=0. or not 0<=bias<=1.:
        raise ValueError('Invalid lock scale')
    tensor=np.zeros((len(v),9),'f')
    nearest=cKDTree(v)
    upper=np.triu_indices(3)
    for p,direction,gap,w in rows:
        if not len(w):continue
        axis=np.broadcast_to(direction,(len(p),3))
        record=np.column_stack([axis[:,upper[0]]*axis[:,upper[1]],axis*gap[:,None]*bias])
        # Do not constrain the wrong layer if a hit straddles a pixel.
        distance,ids=nearest.query(p)
        weight=w*np.exp(-.5*(distance/radius)**2)
        np.add.at(tensor,ids,record*weight[:,None])
    # Normalize unit line density by the expected mass in a Gaussian
    # strip. This keeps the weight comparable after subdivision.
    steps=iterations(v,t,radius)
    tensor=smooth(average(t,len(v)),tensor,steps)
    tri=v[t]
    area=.5*np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1).sum()
    tensor*=np.sqrt(2.*np.pi)*radius*len(v)/area
    matrix=np.empty((len(v),3,3),'f')
    matrix[:,upper[0],upper[1]]=tensor[:,:6]
    matrix[:,upper[1],upper[0]]=tensor[:,:6]
    return Anchors(v.copy(),matrix,tensor[:,6:],radius)


def bind(v,t,images,span,*,radius=.026,bias=0.,**options):
    rows,stats=rows_for(v,t,images,span,**options)
    return accumulate(np.float32(v),t,rows,radius*span,bias),stats
