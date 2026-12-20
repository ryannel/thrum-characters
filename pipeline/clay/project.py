"""Orthographic cameras with one scale per view, plus visibility and contour samples."""
from dataclasses import dataclass
import numpy as np
import cv2
from scipy.optimize import least_squares
from scipy.ndimage import map_coordinates
from raster import interp, raster, sample
from base import unit,ramp
from .anchors import coordinates


def rotation(yaw,pitch):
    a,b=np.deg2rad([yaw,pitch])
    c,s,k,h=np.cos(a),np.sin(a),np.sin(b),np.cos(b)
    return np.array([[c,0,s],[s*k,h,-k*c],[-s*h,k,c*h]])


@dataclass
class Camera:
    x:float
    y:float
    scale:float
    yaw:float
    pitch:float
    roll:float=0.
    # Optional subject-space calibration, independent of the rigid camera.
    # Coordinates are (brow, crown, excess height) in reference model mm.
    vault:tuple|None=None

    def captured(self,v):
        if self.vault is None:
            return v
        low,high,delta=self.vault
        u=np.clip((v[...,1]-low)/(high-low),0.,1.)
        out=v.copy()
        out[...,1]+=delta*u*u*(3.-2.*u)
        return out

    def pull(self,v,vector,inverse=False):
        """Pull a measured covector back by J^T. For predicted normals
        use J^(-T) instead. J is diagonal in the neutral head axes."""
        if self.vault is None:
            return vector
        low,high,delta=self.vault
        u=np.clip((v[...,1]-low)/(high-low),0.,1.)
        derivative=1.+6.*delta/(high-low)*u*(1.-u)
        out=np.broadcast_to(vector,v.shape).copy()
        out[...,1]*=1./derivative if inverse else derivative
        return out

    def normals(self,v,n):
        return (n if self.vault is None else unit(self.pull(v,n,True)))@self.R.T

    @property
    def R(self):
        R=rotation(self.yaw,self.pitch)
        if self.roll:
            c,s=np.cos(np.deg2rad(self.roll)),np.sin(np.deg2rad(self.roll))
            R=np.array([[c,-s,0],[s,c,0],[0,0,1.]])@R
        return R

    def project(self,v):
        return ((self.captured(v)+[0,0,80])@self.R.T)*[self.scale,-self.scale,1.]+[self.x,self.y,0.]

    def as_array(self):
        a=[self.x,self.y,self.scale,self.yaw,self.pitch]
        # Preserve the five-parameter representation of the original studies.
        return np.array(a+[self.roll] if self.roll else a,float)


def outline(o,v,t,camera=None):
    """External contour only. Ignore eyes, cropped neck and the base of frame."""
    cam=camera or o.cam
    pos=cam.project(v)
    hit,bar,depth=raster(pos,t,o.w,o.h)
    contours,_=cv2.findContours((hit>=0).astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    xy=max(contours,key=cv2.contourArea)[:,0]
    x,y=xy.T
    i,j=t[hit[y,x]],bar[y,x]
    b=np.c_[1-j.sum(1),j]
    point=(b[...,None]*v[i]).sum(1)
    valid=((point[:,1]>-143)&(y<o.bottom-5)&(x>1)&(x<o.w-2)&(y>0))
    return xy[valid],point[valid],i[valid],b[valid],(pos,hit,bar,depth)


def correspondences(body,points):
    from conform import mirror
    sites=[(133,168),(135,6),(294,4),(317,2),(474,13),(493,14),(455,0),(496,17),(747,152)]
    for i,l,r in ((7191,291,61),(7086,327,98),(6805,263,33),(6841,362,133)):
        sites.extend([(i,l),(mirror()[i],r)])
    vertices,marks=np.asarray(sites).T
    return body[vertices],points[marks]


def calibrate(o,v,t,body=None):
    """Fit nuisance pose with robust contour residuals. Constrain scale and
    pitch to avoid using anisotropic projection to conceal shape errors."""
    yaw,pitch=o.angles
    initial=(v+[0,0,80])@rotation(yaw,pitch).T
    mid=initial[initial[:,1]>-72,0]
    rows=o.rows[o.rows<o.top+.66*o.height]
    left,right=o.lo[rows].min(),o.hi[rows].max()
    scale=(right-left)/np.ptp(mid)
    start=np.array([.5*(left+right-scale*(mid.max()+mid.min())),o.top+scale*initial[:,1].max(),scale,yaw,pitch])
    prior=np.array([.11*o.w,.1*o.h,.13*scale,8 if abs(yaw)!=180 else 2,7 if pitch else 3])
    marked=o.points is not None and body is not None
    if marked:
        landmarks,observed=correspondences(body,o.points)
    params=start.copy()
    for _ in range(5):
        _,p,*_=outline(o,v,t,Camera(*params))
        p=p[p[:,1]>-104][::3]
        def fun(q):
            xy=Camera(*q).project(p)[:,:2]
            residual=map_coordinates(o.sdf,xy.T[::-1],order=1,mode='nearest',output=float)
            terms=[(residual-.8)/scale,9*(q-start)/prior]
            if marked:
                diff=Camera(*q).project(landmarks)[:,:2]-observed
                # Equal aggregate authority for fixed correspondences and
                # the hundreds of apparent contour samples.
                terms.append(np.tile(diff.ravel()/scale,max(1,len(p)//diff.size)))
            return np.concatenate(terms)
        params=least_squares(fun,params,loss='soft_l1',f_scale=3,
                             bounds=(start-1.6*prior,start+1.6*prior),max_nfev=18).x
    return Camera(*params)


def cameras(panels,points,span,v,t,body=None):
    p,center,px=coordinates(points,span)
    front=panels['front']
    front.cam=Camera(*center,px,0.,0.,getattr(front,'frontal_roll',0.))
    # Use the distance from the vault to the nose tip to transfer scale, not
    # skull length. This leaves depth free and keeps a beard out of calibration.
    for name in ('left','right'):
        o=panels[name]
        sign=np.sign(o.angles[0])
        x=-o.lo if sign<0 else o.hi
        band=o.rows[(o.rows>o.top+.37*o.height)&(o.rows<o.top+.7*o.height)]
        nose=x[band].max()
        level=np.median(band[x[band]>=nose-1.5])
        front_top=(center[1]-front.top)/px
        scale=(level-o.top)/(front_top-p[4,1])
        o.cam=Camera(sign*(nose-scale*(v[:,2].max()+80)),o.top+scale*front_top,scale,*o.angles)
    for o in panels.values():
        if o.cam is None:
            o.cam=calibrate(o,v,t,body)
    return p


def angular(n1,n2):
    return np.degrees(np.arccos(np.clip(np.einsum('ij,ij->i',n1,n2),-1,1)))


def visible(pos,depth,o,n):
    x,y,z=pos.T
    return ((n[:,2]>.34)&(x>0)&(x<o.w-1)&(y>0)&(y<o.bottom-4)&
            (sample(o.sdf,pos[:,:2])>4)&(sample(depth,pos[:,:2])<z+1.5))


def normal_field(o,pos,n,vis):
    raw=unit(sample(o.normal,pos[:,:2]))
    if not hasattr(o,'signs'):
        score=lambda s:float(np.median((raw[vis]*s*n[vis]).sum(1)))
        options=[(1,1,1),(-1,1,1),(1,-1,1),(-1,-1,1)]
        best=max(options,key=score)
        o.signs=best if score(best)>score(options[0])+.024 else options[0]
    return raw*o.signs
