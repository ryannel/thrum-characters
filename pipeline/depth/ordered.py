"""Calibrated stereo association. Rectification is for search only.

Use the actual first and second cameras to constrain displacements to rays.
Keep low-confidence intervals separate from correspondences. No geometry
update, resampling of the evidence or mask changes in the scoring path.
"""
from pathlib import Path
import ctypes
import cv2
import numpy as np
from native_build import shared_object
from base import unit,ROOT
from raster import sample
from concurrent.futures import ThreadPoolExecutor


def _native():
    lib=shared_object(Path(__file__).with_suffix('.cpp'),ROOT/'.cache/libordered.so',
                      ['-std=c++17','-O3','-shared','-fPIC'],stdlib=True)
    obj=ctypes.CDLL(str(lib)).line
    obj.argtypes=[ctypes.c_int]*2+[ctypes.c_void_p]*2+[ctypes.c_float]*4+[ctypes.c_void_p]*4
    obj.restype=ctypes.c_float
    return obj


def ordered(first,second,za,zb,na,nb,ma,mb,span,*,pitch,skip=.105,slope=.16,
            prior=.12,gap=.008,workers=4):
    """Align the two lists of directions along each common section.

    The section axis is orthogonal to the two cameras. The horizontal
    coordinate of either sensor is measured towards the second camera.
    For a shared arc du/dx equals (N dot view B)/(N dot view A).
    """
    line=_native()
    a,b=first.R[2],second.R[2]
    sine=np.linalg.norm(np.cross(a,b))
    cosine=a@b
    if not (sine>1e-5 and cosine>0 and pitch>0 and span>0):
        raise ValueError('A finite, adjacent stereo baseline is required')
    from .section import Section
    section=Section(first,second)
    ua,ub=0,1
    def extents(cam,u,m):
        y,x=np.nonzero(m)
        p,v=section.position(np.c_[x,y],u)
        p*=pitch
        v*=pitch
        return np.array([p.min(),p.max(),v.min(),v.max()])
    A,B=extents(first,ua,ma),extents(second,ub,mb)
    y0=int(np.floor(max(A[2],B[2])))
    y1=int(np.ceil(min(A[3],B[3])))
    if y0>=y1:
        raise ValueError('No common field')
    def form(cam,u,e,z,n,m):
        x0,x1=int(np.floor(e[0])),int(np.ceil(e[1]))
        y,x=np.mgrid[y0:y1+1,x0:x1+1]
        xy=section.pixels(x/pitch,y/pitch,u).astype('f')
        mask=sample(np.uint8(m),xy,cv2.INTER_NEAREST)>0
        mask&=(xy[...,0]>=0)&(xy[...,1]>=0)&(xy[...,0]<z.shape[1])&(xy[...,1]<z.shape[0])
        sigma=max(.3,cam.scale/pitch*.52)
        smooth=unit(cv2.GaussianBlur(np.float32(n*m[...,None]),(0,0),sigma))
        normal=unit(sample(smooth,xy))@cam.R
        depth=np.float32(sample(z,xy))
        return dict(xy=xy,mask=mask,normal=normal,depth=depth,x=x,lo=x0,y0=y0,
                    z=np.zeros_like(depth),w=np.zeros_like(depth))
    fa=form(first,ua,A,za,na,ma)
    fb=form(second,ub,B,zb,nb,mb)

    def desc(e,i):
        n=e['normal']
        coord=e['x']/pitch
        h=(np.arange(len(coord))[:,None]+y0)/pitch
        other=section.opposite(coord,e['depth'],i,h)
        x,u=(coord,other) if i==0 else (other,coord)
        def velocity(axial,t,j):
            y=h*(1.+section.factor[j]*t)
            nz=n@section.axes[j]-section.vk[j]*((n@axial)*t+(n@section.down)*y)
            return nz/(1.-section.vk[j]*section.virtual(x,u,j))
        return np.ascontiguousarray(np.dstack((n,velocity(section.x,x,0),
                                             velocity(section.u,u,1),other*pitch)),np.float32)
    da,db=desc(fa,0),desc(fb,1)

    def process(i):
        ia=np.flatnonzero(fa['mask'][i])
        ib=np.flatnonzero(fb['mask'][i])
        if not len(ia) or not len(ib):
            return 0.
        j,k=ia[0],ib[0]
        m,n=ia[-1]-j+1,ib[-1]-k+1
        left,right=da[i,j:j+m],db[i,k:k+n]
        startA,startB=j+fa['lo'],k+fb['lo']
        left[:,-1]-=startB
        right[:,-1]-=startA
        val=lambda e,k,j,n:e[k][i,j:j+n]
        ta,tb=val(fa,'z',j,m),val(fb,'z',k,n)
        wa,wb=val(fa,'w',j,m),val(fb,'w',k,n)
        cost=line(m,n,left.ctypes.data,right.ctypes.data,1./(span*prior*sine*pitch),
                  slope,skip,span*gap*pitch,ta.ctypes.data,tb.ctypes.data,wa.ctypes.data,wb.ctypes.data)
        ta[:]=section.range(fa['x'][i,j:j+m]/pitch,(ta+startB)/pitch,0,(y0+i)/pitch)
        tb[:]=section.range((tb+startA)/pitch,fb['x'][i,k:k+n]/pitch,1,(y0+i)/pitch)
        return cost

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(process,range(len(da))))
    return [(e['xy'],e['z'],e['w'],e['mask']) for e in (fa,fb)]

