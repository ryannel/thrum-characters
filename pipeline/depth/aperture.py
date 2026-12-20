"""Recover openings that can be closed by displacement along locked rays."""
import cv2
import numpy as np
from scipy import ndimage as ndi
from raster import sample

from .coverage import occupancy
from .occlusion import Shadow
from .section import raster_camera


def holes(p,sol,outer=False,grid=4):
    q,t,n=sol
    uv=np.float32(p.c.project(p.f.unproject(q)))
    inside=cv2.erode(np.uint8(p.domain),np.ones((3,3),'uint8'))>0
    hit,_,d=raster_camera(p.c,uv,t,p.w,p.h)
    y,x=np.nonzero((p.domain if outer else inside)&(hit<0))
    native=np.stack([x,y],axis=-1).astype(float)
    if grid==1:return native
    occ=occupancy(uv,t,p.w,p.h,grid)
    y,x=np.nonzero(inside&(occ<(1<<(grid*grid))-1))
    i,k=np.nonzero(((occ[y,x,None]>>np.arange(grid*grid))&1)==0)
    return np.vstack([native,np.stack([x[i]+((k%grid+.5)/grid-.5),y[i]+((k//grid+.5)/grid-.5)],axis=-1)])

def peaks(p,sol,z,xy,*,reach=1.6,target=.0,cell=.32,soft=.001):
    """Sample all front cells along a calibrated ray. Z in the near sensor
    must remain strictly behind the piecewise-linear front."""
    q,t,_=sol
    cast=Shadow(p.f,p.sa,q,t[:len(p.tri)])
    depth=sample(z,xy)
    center=np.c_[xy,depth]
    steps=np.arange(-reach*p.span,reach*p.span,cell/(p.section.sin*p.f.scale))
    a=p.f.project(p.c.unproject(center))
    b=p.f.project(p.c.unproject(center+[0.,0.,1.]))
    # Front projection follows a line when the other camera's depth changes.
    delta=(b-a)
    k=getattr(p.f,'inverse_distance',0.)
    loc=[]
    for group in np.array_split(np.arange(len(xy)),max(1,len(xy)//48)):
        if not len(group):continue
        origin=a[group]
        motion=delta[group]
        ranges=origin[:,None,2]+motion[:,None,2]*steps[None]
        factor=(1.-k*(b[group,2:3]-p.f.offset[2]))/(1.-k*(ranges-p.f.offset[2]))
        pix=origin[:,None,:2]+motion[:,None,:2]*(steps[None]*factor)[:,:,None]
        i,j=np.floor(pix).astype('i').transpose(2,0,1)
        u=pix[:,:,0]-i;v=pix[:,:,1]-j
        eq=cast.planes[j.clip(0,cast.h-1),i.clip(0,cast.w-1),np.int32(u>v)]
        height=eq[:,:,0]+u*eq[:,:,1]+v*eq[:,:,2]
        if k:
            height=p.f.offset[2]+np.divide(height,1+k*height,out=np.full_like(height,-np.inf),where=np.isfinite(height)&((1+k*height)>0))
        height=np.where(np.isfinite(height)&(j>=0)&(i>=0)&(i<cast.w)&(j<cast.h),height,-np.inf)
        free=height-ranges
        cost=np.abs(free-target)+soft*abs(steps)[None]
        best=np.argmin(cost,axis=1)
        idx=np.arange(len(group))
        loc.append(np.c_[pix[idx,best],free[idx,best],steps[best],free.max(1),height[idx,best]])
    return np.vstack(loc)

def cover(p,sol,z,*,outer=False,grid=4,**kw):
    xy=holes(p,sol,outer,grid)
    print('opening count',len(xy))
    if not len(xy):return None
    s=peaks(p,sol,z,xy,**kw)
    print('gap',np.percentile(s[:,2],[0,20,50,80,95,100]))
    return xy,s

def envelope(p,q,z,sol,*,outer=False,padding=.06,max_z=1.5,width=1.4,reach=1.6,target=.0,cell=.1,soft=.001,
             threshold=2.,use_curve=True,strict=False,slope=.0):
    data=cover(p,sol,z,outer=outer,grid=4,cell=cell,reach=reach,target=target,soft=soft)
    if data is None:return q
    xy,loc=data
    up=np.maximum(0.,-loc[:,2]+padding)
    use=(up>0.)&(up<max_z)&(loc[:,4]<=threshold)
    pts=loc[use,:2]
    dz=up[use]
    if not len(pts):return q
    shifts=np.zeros_like(p.grid,dtype='f')
    j,i=np.floor(pts).astype(int).T
    for u,v in [(0,0),(1,1),(1,0),(0,1)]:
        k=(pts[:,0]-j>pts[:,1]-i) if u>v else ((pts[:,0]-j<=pts[:,1]-i) if u<v else slice(None))
        np.maximum.at(shifts,(i[k]+v,j[k]+u),dz[k])
    field=ndi.maximum_filter(shifts,3)
    broad=cv2.GaussianBlur(field,(0,0),width)
    bump=np.maximum(shifts,broad)
    if slope:
        m=bump>0.
        ramp=np.minimum(1.,np.maximum(.0,cv2.GaussianBlur(np.float32(shifts>0.),(0,0),width)*slope))
        bump=broad+(bump-broad)*ramp
    out=q.copy()
    idx=np.flatnonzero(bump[p.y,p.x]>0.)
    out[idx,2]+=bump[p.y[idx],p.x[idx]]
    if strict:
        uv=p.c.project(p.f.unproject(out[idx]))
        D=cv2.distanceTransform(np.uint8(~p.domain),cv2.DIST_L2,5)
        miss=sample(D,uv[:,:2])
        clip=idx[miss>.55]
        out[clip,2]=q[clip,2]
    print('envelope',len(pts),np.percentile(dz,[10,50,90,100]),len(idx))
    return out

