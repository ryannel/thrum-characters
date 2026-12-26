"""An elliptical local frame to match both profile commissures in one oral rig."""
from dataclasses import dataclass,asdict
import numpy as np
from scipy.optimize import least_squares
import cv2
from base import ramp

@dataclass(frozen=True)
class Chamber:
    center:tuple
    rx:float
    rz:float
    depth:float

    @classmethod
    def from_crowns(cls,anchor,points):
        x,y,z=(points-anchor).T
        rx=1.04*np.percentile(abs(x),99.5)
        front,back=np.percentile(-z,[.5,99.5])
        rz=(back-front)*.70
        depth=front+rz
        if not (17<rx<39 and 20<rz<50 and 1.<front<28):
            raise ValueError("Check dental frame and millimetre scale")
        return cls(tuple(np.asarray(anchor).tolist()),float(rx),float(rz),float(depth))

    def slide(self,p,angle,compression,inside=1.033):
        if not (-.44<=angle<=.44 and 0.<=compression<=.67):
            raise ValueError("Outside material range")
        q=p-self.center
        x,y,z=q.T
        ex,ez=x/self.rx,(z+self.depth)/self.rz
        r=np.hypot(ex,ez)
        a=np.arctan2(ex,ez)
        scale=self.rx/26.
        # Slide around the arch, taper off gently by the ear, throat and
        # cheekbone. Preserve depth at the posterior oral attachments.
        w=ramp(-47.,-13.,y/scale)*ramp(25.,9.,y/scale)*ramp(-56.,-24.,z/scale)*ramp(2.42,1.34,r)
        w*=ramp(.56,.88,r)
        k=np.sin(a)*ramp(2.,.96,np.abs(a))
        theta=a+angle*k*w
        distance=r-np.maximum(0.,r-inside)*w*compression*(.77+.23*k**2)
        out=p.copy()
        live=w>0.
        out[live,0]+=(self.rx*distance*np.sin(theta)-x)[live]
        out[live,2]+=(self.rz*distance*np.cos(theta)-z-self.depth)[live]
        return out

def corner(rgb,cam,pitch,anchor,sign):
    """Measure the rear end of the neutral lip seam on a true lateral portrait."""
    if abs(cam.R[2,0])<.9 or sign not in (-1,1) or pitch<=0:
        raise ValueError("Need a registered side view")
    origin=cam.project(anchor)[:2]
    step=.14
    x=np.arange(-49.,-6.,step)
    y=np.arange(-9.,11.,step)
    map=np.stack(np.meshgrid(x*sign,y),2)/pitch+origin
    if np.any((map<0)|(map>np.array(rgb.shape[1::-1])-1)):
        raise ValueError("Missing lip margin")
    red=cv2.remap(rgb[:,:,0],map.astype("f"),None,cv2.INTER_LINEAR)
    high=np.percentile(red,80.)
    positions=[]
    for f in [.47,.54,.60,.66]:
        _,labels,boxes,_=cv2.connectedComponentsWithStats((red<high*f).astype("u1"))
        candidates=[]
        for i,(a,b,w,h,m) in enumerate(boxes[1:],1):
            if a<2 or b<2 or b+h>=len(y) or m*step**2<.52 or w*step<1.6 or x[a]>-10.:continue
            u,v=np.where(labels==i)
            candidates.append([x[a],float(np.median(y[u[v<a+6]]))])
        if candidates:positions.append(min(candidates))
    if len(positions)<2:raise ValueError("No stable profile corner")
    pts=np.asarray(positions)
    if np.ptp(pts[:,0])>3.:raise ValueError("Unstable profile corner")
    return np.median(pts,axis=0)

def fit(chamber,contours,body,front,front_pitch,compression=.39,cap=.31):
    """Both sides share one angle. The frontal width competes with depth."""
    if len(contours)!=2:raise ValueError("Need opposite profiles")
    pos=np.array([body[j] for _,_,_,j,_ in contours])
    ref=front.project(pos)[:,0]
    def residual(q,original=False):
        trial=pos if original else chamber.slide(pos,q[0],compression)
        delta=(front.project(trial)[:,0]-ref)*front_pitch
        goals=[]
        for p,(lens,pitch,sign,j,key) in zip(trial,contours):
            predicted=sign*(lens.project(p)[0]-lens.project(np.asarray(chamber.center))[0])*pitch
            goals.append(predicted-key[0])
        return np.r_[goals,delta*1.25,q[0]*2.7]
    par=least_squares(residual,[0.],bounds=(-cap,cap))
    angle=float(par.x[0])
    return dict(angle=angle,compression=compression,chamber=asdict(chamber),
        observed=[k[-1].tolist() for k in contours],before=residual([0.],True).tolist(),after=residual([angle]).tolist())
