"""Match dense observations along epipolar lines, correcting range only."""
import cv2
import numpy as np
from base import unit,ramp
from raster import sample,raster
from .relief import mesh
from .field import Screen


def blur(n,sigma):
    return cv2.GaussianBlur(np.float32(n),(0,0),sigma)


def project_grid(first,other,depth,mask):
    v,t=mesh(depth,mask,other)
    return raster(first.project(v),t,*mask.shape[::-1])[2]


def direct(first,other,z,mask,grid,normal,reference,span,*,scales=(.05,.026,.014,.008),
           step_penalty=.0014,bend=.42,regularity=.7,strength=.87,weight=.07,support=True,span_factor=4.):
    """Photometric refinement on the incoming sensor.

    For search only, predict the other sensor's supplied directions at
    candidate depths. Pool costs where the two observations are mutually
    visible, then spend the correction on a smooth physical grid.
    """
    base=z.copy()
    pitch=other.scale
    log=[]
    for ratio in scales:
        length=span*ratio
        stride=max(2,int(pitch*length*.32))
        sigma=pitch*length/stride
        v,t=mesh(base,mask,other,stride=min(2,stride))
        d=raster(first.project(v),t,*grid.shape[::-1])[2]
        sl=np.s_[::stride,::stride]
        active=mask[sl]
        j,i=np.nonzero(active)
        y,x=j*stride,i*stride
        points=np.c_[x,y,base[y,x]]
        a=first.project(other.unproject(points))
        points[:,2]+=1.
        vel=first.project(other.unproject(points))-a
        source=np.float32(unit(blur(normal,.28*length*first.scale))@first.R@other.R.T)
        target=unit(blur(reference,length*pitch*.28)[y,x]).astype('f')
        # Suppress occlusions, invalid support and grazing angles. The full
        # comparison still includes all measured pixels, including these.
        height=sample(d,a[:,:2])
        overlap=np.clip(1.-abs(height-a[:,2])/(length+.25),0.,1.)
        incidence=target@(other.R@first.R[2])
        confidence=np.float32(overlap*ramp(.04,.44,incidence)*ramp(.02,.25,target[:,2]))
        if support:
            frontdist=cv2.distanceTransform(np.uint8(grid),cv2.DIST_L2,5)
            confidence*=ramp(0,first.scale*length*2.,sample(frontdist,a[:,:2]))
        window=np.zeros(active.shape,'f')
        def pool(values,r):
            window[j,i]=np.float32(values)
            return blur(window,max(.6,sigma*r))[j,i]
        mass=pool(confidence,1.)
        best=np.full(len(j),np.inf,'f')
        move=np.zeros_like(best)
        uv,dir=np.float32(a[:,:2]),np.float32(vel[:,:2])
        for step in np.linspace(-span_factor,span_factor,21):
            amount=np.float32(step*length)
            pred=sample(source,uv+dir*amount)
            delta=np.maximum(0.,1.-np.einsum('ij,ij->i',pred,target))
            costs=pool(confidence*np.minimum(delta,.64),1.)/np.maximum(mass,.01)+step_penalty*step**2
            better=costs<best
            move[better]=amount
            best[better]=costs[better]
        # Smooth displacement but keep small-scale measured geometry.
        g=Screen(mask.shape,pitch,max(length*.66,3./pitch))
        mass=np.minimum(1.,mass)*confidence*stride**2*np.prod(g.factor)
        g.splat(np.c_[x,y],move,mass)
        field=g.solve(length*regularity,prior=weight,bend=bend,iterations=20)
        local=np.float32(strength*g.full(field))
        base[mask]+=local[mask]
        log.append(dict(step=ratio,matched=float(confidence.mean()),movement=np.percentile(abs(local[mask]),[50,95,100])))
    return base,log

