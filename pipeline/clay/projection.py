"""Final tangent-plane fit at export resolution, with silhouette constraints."""
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from base import unit,ramp
from raster import raster, sample
from orbital import RINGS
from .project import normal_field,angular,visible
from .strain import operator,limit
from .volume import dot


def envelope(points,t,panels,span):
    """Distance to the front envelope in both profile cameras, in mm."""
    distance=np.full(len(points),np.inf)
    for name in ('left','right'):
        o=panels[name]
        cam=o.cam
        pos=cam.project(points)
        hit=raster(pos,t,o.w,o.h)[0]>=0
        sign=int(np.sign(cam.yaw))
        outer=o.w-1-hit[:,::-1].argmax(1) if sign>0 else hit.argmax(1)
        edge=np.interp(pos[:,1],np.arange(o.h),outer)
        distance=np.minimum(distance,sign*(edge-pos[:,0])/cam.scale)
    return ramp(.005,.055,distance/span)


def refine(points,t,panels,p,span):
    """Use a screen-aligned displacement on a surface finite-element basis.
    Constrain the apparent contour independently from the integrated gradients.
    """
    o=panels['front']
    if o.normal is None:
        return np.zeros_like(points),dict(faces=0)
    x,y,z=points.T/span
    window=ramp(-1.1,-.38,z)*ramp(1.05,.74,abs(x))*ramp(1.25,.84,y)*ramp(-1.85,-1.46,y)
    ids,remap=np.unique(t[(window[t]>0).any(1)],return_inverse=True)
    local=remap.reshape(-1,3)
    v=points[ids]
    G,mass=operator(v,local)
    a,b,c=v[local].transpose(1,0,2)
    area=np.cross(b-a,c-a)
    n=unit(area)
    size=np.linalg.norm(area,axis=1)*.5
    center=(a+b+c)/3
    pos=o.cam.project(center)
    _,_,zbuffer=raster(o.cam.project(points),t,o.w,o.h)
    good=visible(pos,zbuffer,o,n)
    if np.count_nonzero(good)<100:
        return np.zeros_like(points),dict(faces=0)
    if o.cam.roll:
        obs=normal_field(o,pos,n@o.cam.R.T,good)@o.cam.R
    else:
        obs=normal_field(o,pos,n,good)
    weight=good*ramp(.28,.65,n[:,2])*ramp(.18,.52,obs[:,2])*ramp(60,18,angular(obs,n))
    weight*=1-(1-o.confidence)*ramp(-.60,-1.02,center[:,1]/span)
    support=window[ids]*envelope(points,t,panels,span)[ids]
    # The clay inserts and the inner wet line have already been positioned.
    # Limit support by distance to their measured boundaries.
    from scipy.spatial import cKDTree
    from .lips import UPPER,LOWER
    loops=[p[top+bottom[-2:0:-1]] for top,bottom,_ in RINGS]+[p[UPPER+LOWER[-2:0:-1]]]
    for line in loops:
        sites=np.linspace(line,np.roll(line,-1,0),16,endpoint=False).reshape(-1,2)
        distance=cKDTree(sites).query(v[:,:2])[0]
        support*=ramp(.015,.058,distance/span)
    # Solve A d = b for the two orthonormal tangent directions per face.
    # The screen-normal coefficient of the captured plane is its Z component.
    goal=-dot(np.repeat(obs,2,axis=0),G@v)
    wt=np.repeat(weight*size,2)
    depth=np.repeat(obs[:,2],2)
    smooth=np.repeat(.18*size,2)
    stiffness=G.T@sparse.diags(smooth+wt*depth**2)@G
    load=G.T@(wt*goal*depth)
    stiff=mass*((.15+.7*(1-support))/(.065*span)**2+15*(1-support)**4)
    d=spsolve((stiffness+sparse.diags(stiff)).tocsc(),load)
    cap=.022*span
    displacement=np.zeros_like(v)
    displacement[:,2]=support*cap*np.tanh(d/cap)
    move,stats=limit(v,local,displacement,support==0)
    delta=np.zeros_like(points)
    delta[ids]=move
    return delta,dict(faces=int((weight>0).sum()),peakMm=float(abs(move).max()),
                      rmsMm=float(np.sqrt(np.mean(dot(move,move)))),strain=stats)
