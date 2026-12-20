"""Cumulative visibility constraints, independent of anatomy.

Each accepted view freezes all existing first hits and all its measured
background. Missing *foreground* is still available to a later scan.
Coordinates of all vertices are in the first camera's pixel/depth frame.
"""
from dataclasses import dataclass
import numpy as np
from .section import raster_camera,screen_depth
from depth.rays import digest


@dataclass(frozen=True)
class Lock:
    name:str
    camera:object
    depth:np.ndarray
    gaps:np.ndarray

    def record(self):
        return dict(view=self.name,camera=self.camera.record(),shape=self.depth.shape,
                    measuredHits=int((self.depth>-9999).sum()),gaps=int(self.gaps.sum()),
                    depth=digest(self.depth),openMask=digest(self.gaps))

    def permits(self,world):
        """Conservative search guide at pixel centres. Final gate is rasterized."""
        u=self.camera.project(world)
        h,w=self.depth.shape
        x,y=np.rint(u[:,:2]).astype(int).T
        inside=(x>=0)&(x<w)&(y>=0)&(y<h)
        j,i=y[inside],x[inside]
        ok=~inside
        ok[inside]=self.gaps[j,i]|(u[inside,2]<self.depth[j,i])
        return ok


class History:
    def __init__(self,front):
        self.front=front
        self.locks=[]

    def project(self,q,cam):
        if cam is self.front:
            return q
        return cam.project(self.front.unproject(q))

    def accept(self,name,cam,q,t,domain,*,complete=False):
        if any(lock.name==name for lock in self.locks):
            raise ValueError('Already committed this view')
        if domain.dtype!=bool or domain.ndim!=2:
            raise ValueError('Expected boolean domain')
        hit,_,depth=raster_camera(cam,self.project(q,cam),t,*domain.shape[::-1])
        gaps=(hit<0)&domain
        if complete and gaps.any():
            raise ValueError('An incomplete view cannot be sealed as complete')
        depth.setflags(write=False)
        gaps.setflags(write=False)
        self.locks.append(Lock(name,cam,depth,gaps))

    def constrain(self,world):
        """Report how much each successive view reduces the candidate set."""
        permitted=np.ones(len(world),bool)
        trace={}
        for lock in self.locks:
            permitted&=lock.permits(world)
            trace[lock.name]=int(permitted.sum())
        return permitted,trace

    def seek(self,cam,pixels,values,offsets):
        """Closest surviving sample along each new ray, never a 2D warp.

        Offsets are signed physical distances. An empty intersection remains
        unresolved. Do not assume concave silhouettes yield a single interval.
        """
        pixels=np.asarray(pixels,float)
        values=np.asarray(values,float)
        if pixels.shape!=(len(values),2) or not np.isfinite(values).all():
            raise ValueError('Invalid proposal')
        result=np.full(values.shape,np.nan)
        for offset in sorted(offsets,key=abs):
            index=np.flatnonzero(~np.isfinite(result))
            if not len(index):
                break
            candidate=values[index]+offset
            world=cam.unproject(np.c_[pixels[index],candidate])
            allowed,_=self.constrain(world)
            result[index[allowed]]=candidate[allowed]
        return result

    def clip(self,extra,faces,*,single_pass=False):
        """Remove triangles that would violate earlier observations.

        Retest hidden layers when a violating triangle is removed. Removal
        cannot introduce a nearer hit in any previously checked view.
        """
        removed={}
        for lock in self.locks:
            projected=self.project(extra,lock.camera)
            n=len(faces)
            if single_pass:
                faces=faces[~rejected(projected,faces,lock)]
            while len(faces):
                hit,_,d=raster_camera(lock.camera,projected,faces,*lock.depth.shape[::-1])
                bad=(hit>=0)&~lock.gaps&(d>=lock.depth)
                if not bad.any():
                    break
                keep=np.ones(len(faces),bool)
                keep[hit[bad]]=False
                faces=faces[keep]
            removed[lock.name]=n-len(faces)
        return faces,removed

    def verify(self,q,t):
        report={}
        for lock in self.locks:
            hit,_,z=raster_camera(lock.camera,self.project(q,lock.camera),t,*lock.depth.shape[::-1])
            violations=(z!=lock.depth)&~lock.gaps
            report[lock.name]=dict(changed=int(violations.sum()),
                                   filled=int(((hit>=0)&lock.gaps).sum()))
            if violations.any():
                raise ValueError(f'Changed prior view {lock.name} {report[lock.name]}')
        return report


def rejected(projected,faces,lock):
    """Same test as repeated nearest-hit clipping, one pass for all layers."""
    import ctypes
    from pathlib import Path
    from base import ROOT
    from native_build import shared_object
    pos=np.ascontiguousarray(projected,'f')
    tri=np.ascontiguousarray(faces,'i')
    if pos.ndim!=2 or pos.shape[1]!=3 or tri.ndim!=2 or tri.shape[1]!=3:
        raise ValueError('Expected vertices and triangles')
    if len(tri) and (tri.min()<0 or tri.max()>=len(pos)):
        raise ValueError('Bad triangle index')
    if not np.isfinite(pos).all():raise ValueError('Non-finite projection')
    lib=shared_object(Path(__file__).with_name('shadow.cpp'),ROOT/'.cache/libshadow.so',
                      ['-std=c++17','-O3','-shared','-fPIC'],stdlib=True)
    mask=ctypes.CDLL(str(lib)).shadow
    mask.argtypes=[ctypes.c_int]*3+[ctypes.c_void_p]*5
    mask.restype=None
    h,w=lock.depth.shape
    reject=np.zeros(len(tri),bool)
    depth=lock.depth
    if getattr(lock.camera,'inverse_distance',0.):
        # Perspective-correct depth is monotone in reciprocal distance.
        # Keep background below every finite candidate, even with a long lens.
        pos=pos.copy()
        pos[:,2]=screen_depth(lock.camera,pos[:,2])
        depth=np.where(depth>-9999,screen_depth(lock.camera,depth),-np.inf)
    entries=(pos,tri,np.ascontiguousarray(depth,'f'),np.ascontiguousarray(lock.gaps,bool),reject)
    mask(w,h,len(tri),*(x.ctypes.data for x in entries))
    return reject

