"""Two fixed image planes linked by the common axis of a camera turn."""
import numpy as np
from scipy import ndimage as ndi
import cv2
from base import unit,ramp
from raster import raster,sample
from .rays import smooth_image
from .relief import mesh,integrate
from .section import raster_camera


class Bounds:
    """Maximum range along each incoming ray from the first silhouette.

    Increasing range projects along one constant direction on the locked
    sensor. Transverse image position is invariant. Sample the full mask
    perimeter in that basis. Concavities still need a later visibility test.
    """
    def __init__(self,front,other,mask):
        d=(front.R@other.R[2])[:2]*[1,-1]*front.scale
        length=np.linalg.norm(d)
        if length<1.e-5:raise ValueError('No transverse baseline')
        self.scale=length
        self.along=d/length
        self.across=np.array([-d[1],d[0]])/length
        self.cam,self.projector=other,front
        self.frame=mask.shape[::-1]
        contours,_=cv2.findContours(np.uint8(mask),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
        samples=[]
        for contour in contours:
            p=contour.reshape(-1,2).astype(float)
            step=np.roll(p,-1,axis=0)-p
            samples.append((p[:,None,:]+step[:,None,:]*(np.arange(12)[None,:,None]/12)).reshape(-1,2))
        xy=np.vstack(samples)
        u,v=xy@self.along,xy@self.across
        self.lo=np.floor(v.min())
        self.hi=np.ceil(v.max())
        idx=np.rint((v-self.lo)*4).astype(int)
        roof=np.full(int(idx.max())+1,-np.inf)
        np.maximum.at(roof,idx,u)
        ok=np.isfinite(roof)
        self.roof=np.interp(np.arange(len(roof)),np.flatnonzero(ok),roof[ok])

    def coordinates(self,xy):
        return xy@self.along,xy@self.across

    def extent(self,v):
        c=np.maximum(0,(v-self.lo)*4)
        i=np.minimum(c.astype(int),len(self.roof)-2)
        return self.roof[i]+np.minimum(1,c-i)*(self.roof[i+1]-self.roof[i])

    def at(self,x,y,z):
        pixel=self.projector.project(self.cam.unproject(np.stack((x,y,z),-1)))[...,:2]
        u,v=self.coordinates(pixel)
        return (self.extent(v)-u)/self.scale,v,pixel


def complete(values,valid,mask):
    """Fill only absent support needed for a boundary triangle."""
    missing=mask&~valid
    if not missing.any():return values.copy()
    dst=values.copy()
    idx=ndi.distance_transform_edt(~valid,return_distances=False,return_indices=True)
    dst[missing]=values[tuple(idx[:,missing])]
    return dst


def fit_extent(depth,mask,limit,span,pad=0.):
    """Move along rays to impose the observed transverse support."""
    y,x=np.nonzero(mask)
    z=depth[mask]
    space,v,xy=limit.at(x,y,z)
    # A rim outside the frame is not constrained by a captured edge.
    on=np.all((xy>=0)&(xy<np.array(limit.frame)),axis=1)
    v0=np.floor(v.min())
    k=v-v0
    j=np.rint(k).astype(int)
    lengths=np.full(j.max()+1,np.inf)
    np.minimum.at(lengths,j[on],space[on])
    valid=np.isfinite(lengths)
    err=np.interp(np.arange(len(lengths)),np.flatnonzero(valid),lengths[valid])
    smoothed=ndi.gaussian_filter1d(err,max(1.,limit.projector.scale*span*.018))
    shift=np.interp(k,np.arange(len(err)),smoothed)
    # Spend the change gradually towards the turning rim.
    slack=np.maximum(0,space-shift)*limit.scale/limit.projector.scale
    delta=np.exp(-.5*(slack/(span*.34))**2)*shift
    dz=np.where(on,np.minimum(space-pad/limit.scale,delta),0.)
    out=depth.copy()
    out[y,x]=z+dz
    return out


def inverse(front,other,z,mask,shape):
    v,t=mesh(z,mask,other)
    return raster_camera(front,front.project(v),t,*shape)[2]


def attach(front,other,q,z,mask,frame,span):
    """Resolve both sides from the same occlusion hierarchy."""
    d=inverse(front,other,z,mask,frame)
    y,x=q[:,1].astype(int),q[:,0].astype(int)
    a=np.zeros_like(d)
    a[y,x]=q[:,2]
    grid=np.zeros_like(a,bool)
    grid[y,x]=True
    known=(d>-9999)&grid
    # Extend the range difference into the sector only visible in front.
    indices=ndi.distance_transform_edt(~known,return_distances=False,return_indices=True)
    delta=smooth_image(d-a,known,span*front.scale*.025)
    i,j=indices[:,y,x]
    r=np.hypot(y-i,x-j)
    yx=np.where(known[y,x],d[y,x],a[y,x]+delta[i,j]*np.exp(-.5*(r/(front.scale*span*.18))**2))
    ans=q.copy()
    ans[:,2]=yx
    return ans


def breaks(q,t,front,*,orphan_support=True,limit=12.):
    # Missing rays are filled from the continuous surface in the other view.
    span=np.ptp(q[t,2],axis=1)
    split=span>limit/front.scale
    if not orphan_support:return split
    incidence=np.bincount(t[~split].ravel(),minlength=len(q))
    orphan=np.where(incidence==0)[0]
    if len(orphan):
        best=np.full(len(q),np.inf)
        np.minimum.at(best,t[split],span[split,None])
        keep=np.any((best[t]==span[:,None])&(incidence[t]==0),axis=1)
        split[keep]=False
    return split


def finish(q,t,colors,front,other,z,mask,normal,split,*,clip=True,frame=None,padding=1.1,njoin=None,zjoin=None,occlusion=0.,capture=False,ruled=False,settle=None,border=.0,back=0.,recess=0.):
    """Continue the second range surface only where it was occluded."""
    from .authority import curtain
    from .breaks import extend_far_edge
    from .locks import History
    w,h=mask.shape[::-1]
    uv=other.project(front.unproject(q))
    retained=t[~split]
    hit,bar,shared=raster_camera(other,uv,retained,w,h)
    reach=2*max(w,h)/other.scale
    ceiling=curtain(q,t,front,other,(w,h),reach,frame,cuts=t[split] if ruled else None)
    if split.any() and not ruled:
        release=raster_camera(other,uv,t[split],w,h)[2]
        ceiling=np.maximum(ceiling,release)
    miss=(shared<-9999)&mask
    supported=(ceiling>-9999)
    exterior=miss&~supported
    if exterior.any():
        y,x=np.nonzero(exterior)
        p=front.project(other.unproject(np.c_[x,y,z[y,x]]))
        exterior[y,x]=np.any((p[:,:2]<0)|(p[:,:2]>np.asarray(frame)-1),axis=1)
    fresh=miss&(supported|exterior)
    if occlusion:
        # A visible hit in this view may be a background layer uncovered
        # by a cut in the *foreground* sheet. Depth order, not coverage,
        # decides whether the new measurement is needed.
        available=mask & ~miss & (np.minimum(ceiling,z)>shared+occlusion/other.scale)
        fresh|=available
    adjacent=cv2.dilate(np.uint8(fresh),np.ones((5,5),'uint8'))>0
    use=adjacent&mask&((shared>-9999)|supported|exterior)
    upper=np.maximum(shared,ceiling)
    tangent=np.linalg.norm(front.R[:2]@other.R[2])
    cap=upper-padding/(front.scale*tangent)
    reference=z
    if njoin is not None:
        from .transition import continue_normals
        normal=continue_normals(q,retained,colors,front,other,normal,fresh,hit,bar,**njoin)
    if zjoin is not None:
        from .transition import band
        reference=band(shared>-9999,fresh,z,shared,other.scale,ceiling=np.where(exterior,z+reach,cap),**zjoin)
    zb=np.where(exterior,reference,np.minimum(reference,cap))
    if border:
        v,tri,codes=apron(other,zb,normal,use,mask,border)
    else:
        v,tri=mesh(zb,use,other)
        codes=normal[use]
    extra=np.float32(front.project(v))
    if back:
        cover=use&~fresh&(shared>-9999)
        zb[cover]=np.minimum(zb[cover],shared[cover]-back/other.scale)
    if capture:return fresh,upper,use,zb,shared,ceiling,normal
    q,t,n=extend_far_edge(q,t,colors,split,recess=recess/front.scale)
    before=len(tri)
    if clip:
        for i in [2,1]:
            history=History(front)
            factor=np.float32([i,i,1])
            shape=(np.array(frame)-1)*i+1
            history.accept(str(i),front,q*factor,t,np.zeros(shape[::-1],bool))
            if i==2 and settle is not None:
                extra=retreat(front,other,history,use,zb,extra,tri,fresh=fresh,**settle)
            tri,_=history.clip(extra*factor,tri,single_pass=True)
            del history
    ids,inv=np.unique(tri.ravel(),return_inverse=True)
    b=codes[ids]@other.R@front.R.T
    rgb=np.uint8(np.rint(np.clip(127.5+b*[-127.5,127.5,127.5],0,255)))
    return (np.vstack([q,extra[ids]]),np.vstack([t,(inv.reshape(-1,3)+len(q)).astype('uint32')]),
            np.vstack([n,rgb])),dict(shared=int((mask&~miss).sum()),new=int(fresh.sum()),
                                      clipped=before-len(tri),split=int(split.sum()))


def backfill(pair,q,master,other_mask,grid,span):
    """Project the common surface back to the original rays. Extend only
    the portions of the first observation hidden from the second camera.
    """
    f,c=pair.f,pair.c
    d=inverse(f,c,master,other_mask,grid.shape[::-1])
    y,x=q[:,1].astype(int),q[:,0].astype(int)
    bounds=pair.limit(1,other_mask)
    lo,hi,v=bounds.bounds(q[:,:2])
    a=np.zeros_like(d)
    a[y,x]=q[:,2]
    known=(d>-9999)&grid
    dist,indices=ndi.distance_transform_edt(~known,return_indices=True)
    i,j=indices[:,y,x]
    r=dist[y,x]
    outside=~known[y,x]
    side=(pair.basis[0][:,0])
    far=((x-j)*side[0]+(y-i)*side[1])>0
    candidate=d[i,j]
    # Use the first scan elsewhere. Extend a broad correction inwards
    # to meet the silhouette of the second, to avoid a hard join.
    sigma=span*f.scale*.036
    offset=smooth_image(d-a,known,sigma)
    alt=q[:,2]+offset[i,j]*np.exp(-.5*(r/(span*f.scale*.18))**2)
    blend=ramp(.0,sigma,r)
    trial=np.where(far,candidate,candidate*(1-blend)+alt*blend)
    out=q.copy()
    out[:,2]=np.minimum(hi,np.maximum(lo,trial))
    return out



def retreat(front,other,history,use,zb,extra,tri,*,fresh=None,attempts=7,radius=2.,amount=.28,selective=False):
    """Where the two visibility constraints conflict, look farther down
    the NEW ray for a compatible surface. Keep testing the actual faces."""
    from .locks import rejected
    scale=front.scale*np.linalg.norm(np.cross(front.R[2],other.R[2]))
    lock=history.locks[0]
    factor=np.float32([2.,2.,1.])
    y,x=np.nonzero(use)
    depth=zb[y,x].copy()
    b=extra.copy()
    uv=other.project(front.unproject(extra))
    samples=np.int32(np.rint(uv[:,:2]))
    x,y=samples.T
    depth=uv[:,2].astype('f')
    offset=np.zeros(len(y),'f')
    target=np.zeros_like(zb,'f')
    for j in range(attempts):
        bad=rejected(b*factor,tri,lock)
        if not bad.any():break
        print('retreat',j,int(bad.sum()))
        idx=np.unique(tri[bad])
        if selective:
            proj=other.project(front.unproject(b))
            uncovered=fresh&(raster(proj,tri[~bad],*use.shape[::-1])[0]<0)
            near=cv2.dilate(np.uint8(uncovered),np.ones((3,3),'uint8'))>0
            idx=idx[near[y[idx],x[idx]]]
            if not len(idx):break
        target[y[idx],x[idx]]+=np.float32(amount/scale)
        den=cv2.dilate(target,np.ones((3,3),'uint8'))
        near=cv2.GaussianBlur(den,(0,0),radius)
        offset=np.maximum(offset,np.maximum(near[y,x],target[y,x]))
        changed=np.flatnonzero(offset>0.)
        points=np.c_[uv[changed,:2],depth[changed]-offset[changed]]
        b[changed]=np.float32(front.project(other.unproject(points)))
    return b



def apron(cam,z,normal,use,domain,amount):
    """Supply a fraction of a pixel of support to boundary samples.
    Do not include an additional pixel centre or extrapolate measurements."""
    skirt=(cv2.dilate(np.uint8(use),np.ones((3,3),'uint8'))>0)&~domain
    whole=use|skirt
    pos,tri=mesh(z,whole,cam)
    rgb=normal[whole]
    x,y=np.nonzero(skirt)[::-1]
    if not len(y):return pos,tri,rgb
    selector=skirt[whole]
    a=np.zeros((len(x),2));mass=np.zeros(len(y))
    nz=np.zeros(len(x));nc=np.zeros((len(y),3))
    for k in [-1,0,1]:
        for l in [-1,0,1]:
            if k or l:
                i=(y+k).clip(0,len(use)-1)
                j=(x+l).clip(0,use.shape[1]-1)
                m=use[i,j]
                weight=m/(k*k+l*l)
                mass+=weight
                a+=weight[:,None]*np.column_stack([j,i])
                nz+=weight*z[i,j]
                nc+=weight[:,None]*normal[i,j]
    xy=a/mass[:,None]*(1.-amount)+amount*np.c_[x,y]
    pos[selector]=cam.unproject(np.c_[xy,nz/mass])
    rgb[selector]=nc/mass[:,None]
    return pos,tri,rgb

