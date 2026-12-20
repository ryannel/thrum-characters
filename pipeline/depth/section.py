"""Common sections for a pair of finite or parallel cameras.

The ray families share planes through their two centres of projection,
including a centre at infinity for parallel rays. Calibration and search
use this coordinate only. Both observations stay on the raw sensor grids.
"""
from dataclasses import dataclass
import numpy as np
from .camera import Camera


@dataclass(frozen=True)
class Portrait(Camera):
    center: np.ndarray
    inverse_distance: float

    def __post_init__(self):
        super().__post_init__()
        center=np.array(self.center,dtype=float)
        if center.shape!=(2,) or not np.isfinite(center).all() or not np.isfinite(self.inverse_distance) or self.inverse_distance<0:
            raise ValueError('Invalid portrait intrinsics')
        center.setflags(write=False)
        object.__setattr__(self,'center',center)

    @property
    def origin(self):
        return super().unproject(np.r_[self.center,self.offset[2]])

    def unproject(self,xyz):
        xy=np.asarray(xyz,float)
        z=xy[...,2:]-self.offset[2]
        x=(xy[...,:2]-self.center)*[1.,-1.]/self.scale
        return self.origin+np.concatenate((x*(1-self.inverse_distance*z),z),axis=-1)@self.R

    def project(self,v):
        q=(np.asarray(v)-self.origin)@self.R.T
        xy=self.center+q[...,:2]*[self.scale,-self.scale]/(1.-self.inverse_distance*q[...,2:])
        return np.concatenate((xy,q[...,2:]+self.offset[2]),axis=-1)

    def resample(self,factor,origin=(0.,0.)):
        c=super().resample(factor,origin)
        return Portrait(c.R,c.scale,c.offset,factor*(self.center+.5)-.5-origin,self.inverse_distance)

    def record(self):
        return dict(**super().record(),center=self.center.tolist(),inverse_distance=float(self.inverse_distance))


@dataclass(frozen=True)
class Sensor(Portrait):
    """Off-axis pinhole with one global vertical/horizontal focal ratio.

    Individual frames can be fitted into a sheet with different pixel
    aspect ratios. The lens operates in the untouched native pixel grid.
    The two focal lengths never depend on position, object or depth.
    """
    aspect: float

    def __post_init__(self):
        super().__post_init__()
        if not np.isfinite(self.aspect) or self.aspect <= 0:
            raise ValueError("Positive sensor aspect required")

    @property
    def origin(self):
        scale = np.array([self.scale, -self.scale * self.aspect, 1.0])
        return (np.r_[self.center - self.offset[:2], 0.0] / scale) @ self.R

    def project(self, v):
        q = super().project(v)
        q[..., 1] = self.center[1] + (q[..., 1] - self.center[1]) * self.aspect
        return q

    def unproject(self, xyz):
        q = np.array(xyz, dtype=float, copy=True)
        q[..., 1] = self.center[1] + (q[..., 1] - self.center[1]) / self.aspect
        return super().unproject(q)

    def resample(self, factor, origin=(0.0, 0.0)):
        c = super().resample(factor, origin)
        return Sensor(c.R, c.scale, c.offset, c.center, c.inverse_distance, self.aspect)

    def record(self):
        return dict(**super().record(), aspect=float(self.aspect))


class Section:
    """Rectify *rays* about a common 3D origin, never the evidence.

    Each virtual image plane goes through the origin and looks along
    the line from that origin to its true pinhole. This also covers a
    parallel camera by putting its focus at infinity. A plane through
    both foci cuts the two sensors at the same section height.
    """
    def __init__(self,front,other):
        self.f,self.c=front,other
        self.origin=front.origin if isinstance(front,Portrait) else front.unproject(front.offset)
        self.pitch=[front.scale,other.scale]
        self.off=[cam.project(self.origin) for cam in (front,other)]
        self.lens=[getattr(cam,'inverse_distance',0.) for cam in (front,other)]
        self.k=self.lens[0]
        self.ray=[]
        self.center=[]
        for i,cam in enumerate((front,other)):
            r=self.off[i][:2]
            if self.lens[i]:
                r=cam.center
            self.center.append(r)
            offset=cam.unproject(np.r_[r,cam.offset[2]])-self.origin
            self.ray.append(cam.R[2]+self.lens[i]*offset)
        self.focus=[np.linalg.norm(r) for r in self.ray]
        self.axes=[r/d for r,d in zip(self.ray,self.focus)]
        self.vk=[ki/d for ki,d in zip(self.lens,self.focus)]
        a,b=self.axes
        self.sin=s=np.linalg.norm(np.cross(a,b))
        self.cos=c=a@b
        if not (s>1.e-5 and c>0):
            raise ValueError('Need overlapping views with a transverse baseline')
        self.x=(b-a*c)/s
        self.u=(b*c-a)/s
        self.down=np.cross(b,a)/s
        if self.down@front.R[1]>0:self.down=-self.down
        ka,kb=self.vk
        self.factor=[(ka*c-kb)/s,(ka-kb*c)/s]
        self.basis=[]
        self.projectors=[]
        self.lateral=[]
        self.shear=[]
        for i,(cam,ax) in enumerate(((front,self.x),(other,self.u))):
            basis=np.stack([ax,self.down])
            # Homography between the plane at the common origin and this
            # sensor, in millimetres. Use homogeneous division only here.
            orient=basis@cam.R.T
            offset=(self.off[i][:2]-self.center[i])*[1.,-1.]/cam.scale
            den=1.-self.lens[i]*(self.off[i][2]-cam.offset[2])
            self.shear.append(orient[:,2])
            self.lateral.append(cam.R[2]@self.axes[i])
            mat=np.vstack([np.column_stack((orient[:,:2],-self.lens[i]*orient[:,2])),
                           np.r_[offset,1.]*den])
            self.projectors.append((mat,np.linalg.inv(mat)))
            self.basis.append((cam.R[:2]@basis.T)*np.array([[1.],[-1.]]))

    @staticmethod
    def _project(mat,x,y):
        w=x*mat[0,2]+y*mat[1,2]+mat[2,2]
        return tuple((x*mat[0,j]+y*mat[1,j]+mat[2,j])/w for j in (0,1))

    def position(self,xy,i):
        p=(xy-self.center[i])*[1.,-1.]/self.pitch[i]
        x,y=self._project(self.projectors[i][1],p[...,0],p[...,1])
        return x,y/(1.+self.factor[i]*x)

    def pixels(self,x,height,i):
        v=height*(1.+self.factor[i]*x)
        return (np.stack(self._project(self.projectors[i][0],x,v),axis=-1)*
                [self.pitch[i],-self.pitch[i]]+self.center[i])

    def _offset(self,x,i,height):
        sign=self.shear[i]
        if max(abs(sign))<1.e-10:return 0.
        return sign[0]*x+sign[1]*height*(1.+self.factor[i]*x)

    def opposite(self,x,z,i,height=0.):
        """Other sensor's transverse position at a specified range."""
        off=self._offset(x,i,height)
        d=(z-self.off[i][2]-off)/(self.lateral[i]-self.vk[i]*off)
        y=x*(1.-self.vk[i]*d)
        s=self.sin*(1-2*i)
        return (self.cos*y-s*d)/(1.-self.vk[1-i]*(s*y+self.cos*d))

    def virtual(self,x,u,i):
        ka,kb=self.vk
        a=self.sin+self.cos*(ka*x-kb*u)+ka*kb*self.sin*x*u
        if i==0:return (x*(self.cos+kb*self.sin*u)-u)/a
        return (x*(1.+ka*self.sin*u)-self.cos*u)/a

    def range(self,x,u,i,height=0.):
        """Depth in either view from a common point's two widths."""
        off=self._offset(x if i==0 else u,i,height)
        return self.off[i][2]+off+self.virtual(x,u,i)*(self.lateral[i]-self.vk[i]*off)

    def limit(self,target,mask):
        return Outline(self,target,mask)


class Outline:
    """Outer transverse envelope in the common section coordinate.

    The minimum in the second view and maximum in the first are upper
    bounds on range in the other camera. Never infer a rim from a crop.
    """
    def __init__(self,pair,target,mask):
        import cv2
        self.pair=pair
        self.target=target
        self.frame=mask.shape[::-1]
        self.projector=(pair.f,pair.c)[target]
        self.cam=(pair.c,pair.f)[target]
        self.scale=self.projector.scale*pair.sin
        self.sign=1-2*target
        curves,_=cv2.findContours(np.uint8(mask),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
        samples=[]
        for curve in curves:
            p=curve.reshape(-1,2).astype(float)
            step=np.roll(p,-1,axis=0)-p
            samples.append((p[:,None,:]+step[:,None,:]*(np.arange(12)[None,:,None]/12)).reshape(-1,2))
        xy=np.vstack(samples)
        u,v=pair.position(xy,target)
        self.density=4*pair.pitch[target]
        self.v0=v.min()
        self.v1=v.max()
        i=np.rint((v-self.v0)*self.density).astype(int)
        roof=np.full(i.max()+1,-np.inf)
        np.maximum.at(roof,i,u*self.sign)
        ok=np.isfinite(roof)
        self.roof=np.interp(np.arange(len(roof)),np.flatnonzero(ok),roof[ok])
        floor=np.full(len(roof),np.inf)
        np.minimum.at(floor,i,u*self.sign)
        self.floor=np.interp(np.arange(len(roof)),np.flatnonzero(ok),floor[ok])

    def extent(self,v,*,near=True):
        c=np.maximum(0,(v-self.v0)*self.density)
        i=np.minimum(c.astype(int),len(self.roof)-2)
        border=self.roof if near else self.floor
        return self.sign*(border[i]+np.minimum(1,c-i)*(border[i+1]-border[i]))

    def bounds(self,xy):
        p=self.pair
        s,v=p.position(xy,1-self.target)
        def bound(frontmost):
            limit=self.extent(v,near=frontmost)
            return p.range(limit,s,1,v) if self.target==0 else p.range(s,limit,0,v)
        return bound(False),bound(True),v

    def at(self,x,y,z):
        j=self.target
        pair=self.pair
        s,v=pair.position(np.stack((x,y),axis=-1),1-j)
        m=self.extent(v)
        cap=pair.range(m,s,1,v) if j==0 else pair.range(s,m,0,v)
        pixel=pair.pixels(pair.opposite(s,z,1-j,v),v,j)
        return cap-z,v*self.projector.scale,pixel


def screen_depth(cam,z):
    """Affine screen-space depth with the same order as physical range."""
    k=getattr(cam,'inverse_distance',0.)
    if not k:return z
    p=np.asarray(z)-float(cam.offset[2])
    w=1.-k*p
    if np.any(w<=0.):raise ValueError('Geometry behind the pinhole')
    return p/w


def outward(pixels,tri):
    """Faces with counter-clockwise winding in a y-up viewport."""
    keep=np.empty(len(tri),bool)
    for start in range(0,len(tri),120000):
        part=tri[start:start+120000]
        a,b,c=pixels[part.T,:2]
        u,v=b-a,c-a
        keep[start:start+len(part)]=u[:,0]*v[:,1]<u[:,1]*v[:,0]
    return keep


def raster_camera(cam,pixels,tri,w,h,*,exterior_only=False):
    """Z-buffer using the same homogeneous division as the pinhole viewer.

    Screen barycentrics interpolate reciprocal eye distance. Return true
    axial depth and perspective-correct weights for the vertex attributes.
    """
    from raster import raster
    if exterior_only:
        use=np.flatnonzero(outward(pixels,tri))
        hit,bc,d=raster_camera(cam,pixels,tri[use],w,h)
        occupied=hit>=0
        hit[occupied]=use[hit[occupied]]
        return hit,bc,d
    k=getattr(cam,'inverse_distance',0.)
    if not k:return raster(pixels,tri,w,h)
    pos=np.array(pixels,dtype='f',copy=True)
    pos[:,2]=screen_depth(cam,pixels[:,2])
    hit,bar,d=raster(pos,tri,w,h)
    kk=np.float32(k)
    for start in range(0,h,128):
        r=slice(start,start+128)
        good=hit[r]>=0
        if not good.any():continue
        idx=hit[r][good]
        dep=d[r][good]
        factor=1./(1.+kk*dep)
        # Match the per-vertex reciprocal W calculation, including both
        # original triangle winding and back-facing projected surfaces.
        bar[r][good]*=(1.+kk*pos[tri[idx,1:],2])*factor[:,None]
        d[r][good]=np.float32(cam.offset[2])+dep*factor
    return hit,bar,d

