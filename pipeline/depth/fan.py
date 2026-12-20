"""An overlapping pair of orthographic scans on one continuous ray grid."""
from dataclasses import dataclass
import numpy as np
from scipy import ndimage as ndi
from depth.relief import mesh
from raster import raster,interp
from depth.relief import integrate
from base import unit
import cv2


@dataclass(frozen=True)
class Fan:
    """At the two ends the grid looks along the respective camera rays.
    Between them the rays turn gradually. This retains both outer silhouettes
    without flattening either onto a plane seen edge-on by the other.
    """
    axes: np.ndarray
    pivot: np.ndarray
    radius: float
    slope: float
    pitch: float
    origin: np.ndarray

    @classmethod
    def between(cls,first,second,pivot,radius,pitch):
        a,b=first.R[2],second.R[2]
        if not (0<a@b<1-1.e-8 and radius>0 and pitch>0):
            raise ValueError('Expected overlapping cameras with distinct directions')
        z=(a+b)/np.linalg.norm(a+b)
        x=(b-a)/np.linalg.norm(b-a)
        axes=np.stack([x,np.cross(z,x),z])
        return cls(axes,np.asarray(pivot),radius,(x@b)/(z@b),pitch,np.ceil([2*radius*pitch]*2))

    def project(self,v):
        x,y,z=((v-self.pivot)@self.axes.T).T
        den=1.+self.slope*z/self.radius
        if np.any(den<=0):
            raise ValueError('A point lies beyond the ray convergence plane')
        u=x/den
        u=np.where(abs(u)<=self.radius,u,x-np.sign(x)*self.slope*z)
        return np.c_[self.origin[0]+u*self.pitch,self.origin[1]-y*self.pitch,z]

    def unproject(self,q):
        u=(q[:,0]-self.origin[0])/self.pitch
        y=(self.origin[1]-q[:,1])/self.pitch
        z=q[:,2]
        x=u+np.clip(u/self.radius,-1.,1.)*self.slope*z
        return np.c_[x,y,z]@self.axes+self.pivot

    def depth(self,v,t):
        w,h=np.int32(2*self.origin+[1,1+self.radius*self.pitch])
        hit,_,d=raster(self.project(v),t,w,h)
        return d,hit>=0

    def observe(self,v,t,n,camera):
        w,h=np.int32(2*self.origin+[1,1+self.radius*self.pitch])
        hit,bar,z=raster(self.project(v),t,w,h)
        mask=hit>=0
        directions=np.zeros((h,w,3),'f')
        directions[mask]=interp(n,t,hit[mask],bar[mask])@camera.R@self.axes.T
        return z,mask,directions

    def fuse(self,first,second,feather):
        a,ma,na=self.observe(*first)
        b,mb,nb=self.observe(*second)
        sigma=feather*self.pitch
        # The best supported scan is the one looking directly at the
        # surface. A neighbourhood vote avoids double-stamping fine detail.
        def reliability(m,n,cam):
            sense=self.axes@cam.R[2]
            facing=np.clip(n@np.float32(sense),0,1)
            dist=cv2.distanceTransform(m.astype('uint8'),cv2.DIST_L2,5)
            return m*(.05+facing**2)*np.minimum(1,dist/sigma)
        def blur(data,length):
            return cv2.GaussianBlur(np.float32(data),(0,0),length)
        ra=blur(reliability(ma,na,first[-1]),sigma*.55)
        rb=blur(reliability(mb,nb,second[-1]),sigma*.55)
        # Prefer the portrait in the overlap unless the oblique offers
        # stronger incidence or the first scan runs out of support.
        u=(np.arange(a.shape[1])-self.origin[0])/self.pitch
        trust=rb/np.maximum(ra+rb,1.e-6)
        fade=np.clip((trust-.49)/.26,0.,1.)
        fade=fade**2*(3.-2.*fade)
        side=np.clip(u/feather,0.,1.)
        w=blur(fade*side,sigma*.32)
        # Only expose new rays on the turning side. Taper between crop
        # limits at the base instead of making a step in the shoulders.
        valid=np.where(u[None,:]<0,ma,mb)
        valid&=ma|mb
        w=np.where(ma,np.where(mb,w,0.),1.)
        z=np.where(valid,a*(1-w)+b*w,0.).astype('f')
        # Convert the two camera normals to slopes in the varying ray
        # basis. Integrate over short distances, preserving depth at folds.
        n=unit(na*(1-w[...,None])+nb*w[...,None])
        k=np.clip(u/self.radius,-1.,1.)*self.slope
        scale=1.+z*(np.abs(u)<self.radius)*self.slope/self.radius
        nz=n[...,2]+k*n[...,0]
        field=np.stack([scale*n[...,0],n[...,1],nz],axis=2).astype('f')
        z=integrate(z,field,valid,self.pitch,feather*.54,edge_scale=feather*.10)
        v,t=mesh(z,valid,self)
        return v,t,w[valid],(ma,mb)

    def join(self,original,addition,feather):
        a,ma=self.depth(*original)
        b,mb=self.depth(*addition)
        # Keep the first view until approaching its outgoing edge. Use only
        # actual hits, even if the second scan is cropped short.
        sigma=feather*self.pitch
        side=np.arange(ma.shape[1])>=self.origin[0]
        # Use the outgoing rim only. The crown and bottom crop must not
        # cause the second view to overwrite the central face.
        edge=ma.shape[1]-1-np.argmax(ma[:,::-1],axis=1)
        edge=ndi.gaussian_filter1d(edge.astype(float),sigma*.52)
        dist=edge[:,None]-np.arange(ma.shape[1])
        band=np.clip((3.5*sigma-dist)/(3*sigma),0,1)
        w=band**2*(3-2*band)
        w=np.where(mb,np.where(ma,w,side*1.),0.)
        valid=ma|(mb&side)
        z=np.where(valid,a*(1-w)+b*w,0.)
        v,t=mesh(z,valid,self)
        return v,t,w[valid],(ma,mb)

