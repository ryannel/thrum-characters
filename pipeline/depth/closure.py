"""Close measured oblique sensor openings while respecting the first silhouette.

All edits are on rays with fixed image coordinates. At a depth discontinuity
the footprint of a pixel can expose a different layer from its centre. Check
the projected triangles themselves, including the interiors between samples.
"""
import cv2
import numpy as np
from scipy import ndimage as ndi

from base import unit
from raster import sample
from .aperture import holes
from .contacts import grids
from .extension import pack
from .footprint import uncovered
from .occlusion import Shadow


def _split(f):
    a,b,c=f.transpose(1,0,2)
    u,v,w=(a+b)*.5,(b+c)*.5,(c+a)*.5
    return np.concatenate([np.stack(k,axis=1) for k in [(a,u,w),(u,b,v),(w,v,c),(u,v,w)]])


def _cells(p,xy,ring):
    """Only request interior cells adjacent to an actual missing sample."""
    pix=np.unique(np.floor(xy).astype('i'),axis=0)
    if ring:
        offsets=np.mgrid[-ring:ring+1,-ring:ring+1].reshape(2,-1).T
        pix=np.unique((pix[:,None]+offsets[None]).reshape(-1,2),axis=0)
    pix=pix[(pix[:,0]>=0)&(pix[:,1]>=0)&(pix[:,0]<p.w-1)&(pix[:,1]<p.h-1)]
    cells=pix[:,None,:]+np.array([[0,0],[1,0],[1,1],[0,1]])[None,:,:]
    cells=cells[p.domain[cells[...,1],cells[...,0]].all(1)]
    return cells[:,[[0,2,1],[0,3,2]]].reshape(-1,3,2).astype(float)


def _patch(p,mesh,z,xy,*,plane=False):
    """Subdivide the measured sensor only where whole faces fail the front lock.

    Use a tangent sampled at each face centre for the final subpixel pass.
    Interpolating across a foreground step would create a spurious wall.
    Each offset is shared by the three vertices, preserving the local plane.
    """
    if not len(xy):return mesh
    q,t,n=mesh
    shadow=Shadow(p.f,p.sa,q,t[:len(p.tri)])
    cells=_cells(p,xy,int(plane))
    max_range,steps,levels=(.45,145,5) if plane else (.15,80,4)
    h=.04/(p.section.sin*p.f.scale)
    step=np.geomspace(h,max_range*p.span,steps)
    offsets=np.r_[0,np.c_[-step,step].ravel()]
    additions=[]
    for level in range(levels):
        if not len(cells):break
        remaining=[]
        for start in range(0,len(cells),4096):
            f=cells[start:start+4096]
            v=f.reshape(-1,2)
            if plane:
                center=f.mean(axis=1)
                vn=sample(p.normalb,center)
                d=sample(z,center)
                k=getattr(p.c,'inverse_distance',0.)
                incidence=vn[:,2].copy()
                if k:
                    ray=(center-p.c.center)*[-1.,1.]*k/p.c.scale
                    incidence+=np.sum(vn[:,:2]*ray,axis=1)
                slope=vn[:,:2]*[-1.,1.]*(1.-k*(d-p.c.offset[2]))[:,None]
                slope/=np.maximum(.3,incidence[:,None])*p.c.scale
                depth=(d[:,None]+np.sum((f-center[:,None,:])*slope[:,None,:],axis=2)).ravel()
            else:
                depth=sample(z,v)
            sensor=np.column_stack([v,depth]).reshape(-1,3,3)
            faces=np.int32(np.arange(3*len(f)).reshape(-1,3))
            for dz in offsets:
                if not len(sensor):break
                trial=sensor.reshape(-1,3)+[0.,0.,dz]
                pos=np.float32(p.f.project(p.c.unproject(trial)))
                bad=shadow.test(pos,faces[:len(sensor)])
                if not bad.all():
                    additions.append(pos.reshape(-1,3,3)[~bad])
                sensor=sensor[bad]
            if len(sensor):remaining.append(sensor[:,:,:2])
        if not remaining:break
        cells=_split(np.concatenate(remaining))
    if not additions:return mesh
    # Weld identical samples without ever collapsing separate layers.
    extra,faces=np.unique(np.vstack(additions).reshape(-1,3),axis=0,return_inverse=True)
    pixels=p.c.project(p.f.unproject(extra))[:,:2]
    raw=sample(p.normalb,pixels)@p.c.R@p.f.R.T
    rgb=np.uint8(np.rint(np.clip(127.5+raw*[-127.5,127.5,127.5],0,255)))
    return pack(mesh,(extra,np.uint32(faces.reshape(-1,3)),rgb))


def _supported_layer(p,q,z,xy):
    """Where the original range jumps, follow the foreground to its last sample.

    Only consider a measured discontinuity that projects close to an opening.
    Multiple candidate boundaries compete by directional agreement. The
    original image columns, rows, and normals are identical in either event.
    """
    if not len(xy):return q
    v=sample(z,xy)
    r=p.f.project(p.c.unproject(np.c_[xy,v]))
    mark=np.zeros_like(p.grid,dtype='uint8')
    x,y=np.rint(r[:,:2]).astype(int).T
    good=(x>=0)&(y>=0)&(x<p.sa[0])&(y<p.sa[1])
    mark[y[good],x[good]]=1
    s=max(1,round(p.span*p.f.scale*.012))
    active=cv2.dilate(mark,np.ones((2*s+1,2*s+1),'uint8'))>0
    a=grids(p,q)
    raw=grids(p,p.original)
    good=p.mask&p.oa.valid&(abs(raw)<p.span*4)
    h,w=a.shape
    outside=cv2.distanceTransform(np.uint8(~p.domain),cv2.DIST_L2,5)
    score=np.zeros_like(a)
    out=a.copy()
    threshold=.18*p.span
    reach=max(1,round(p.span*p.f.scale*.016))
    for dx,dy in [(0,1),(0,-1),(-1,0),(1,0)]:
        other=np.roll(a,(-dy,-dx),(0,1))
        jump=good&np.roll(good,(-dy,-dx),(0,1))&(a-other>threshold)
        if dx:jump[:,0 if dx<0 else -1]=False
        if dy:jump[0 if dy<0 else -1]=False
        y,x=np.nonzero(jump)
        k=np.arange(0,reach+2)
        i=(y[:,None]+k*dy).clip(0,h-1)
        j=(x[:,None]+k*dx).clip(0,w-1)
        ok=np.any(active[i,j],axis=1)
        i=i[ok];j=j[ok];x=x[ok];y=y[ok]
        if not len(x):continue
        jumps=-np.diff(raw[i,j],axis=1)
        descent=jumps.argmax(1)
        support=(jumps.max(1)>.5*threshold)&good[i,j].all(1)
        row,col=np.nonzero(support[:,None]&(k>0)&(k<=descent[:,None]+1))
        if not len(row):continue
        X,Y=j[row,col],i[row,col]
        current=a[Y,X]
        src=a[y[row],x[row]]
        d=raw[Y,X]-raw[y[row],x[row]]
        normal=unit(p.normala[Y,X])
        nprior=unit(p.normala[y[row],x[row]])
        mismatch=np.sum((normal-nprior)**2,1)
        proj=normal@p.f.R@p.c.R.T
        before=p.c.project(p.f.unproject(np.c_[X,Y,current]))
        err=np.sqrt(np.sum((unit(sample(p.normalb,before[:,:2]))-proj)**2,axis=1))
        support=np.maximum(0.,1.-mismatch/.47)
        evidence=((col<=descent[row])|(normal[:,2]<.15))&((err>.15)|(normal[:,2]<.1))
        low=np.full_like(src,np.inf)
        proposal=src.copy()
        goal=src+np.clip(d,-col*3./p.f.scale,col*3./p.f.scale)
        for frac in np.linspace(-1,1,13):
            cand=goal+frac*p.span*.004
            uv=p.c.project(p.f.unproject(np.c_[X,Y,cand]))
            dp=uv[:,2]-sample(z,uv[:,:2])
            dn=unit(sample(p.normalb,uv[:,:2]))-proj
            cost=np.sum(dn*dn,axis=1)+.10*np.minimum(2.,(dp/(.065*p.span))**2)
            cost+=np.maximum(0.,sample(outside,uv[:,:2])-.25)
            best=cost<low
            proposal[best]=cand[best]
            low[best]=cost[best]
        value=np.minimum(err,1.)**2+.6*support-low
        use=(src-current>threshold)&evidence&(mismatch<.47)&(value>score[Y,X])
        score[Y[use],X[use]]=value[use]
        out[Y[use],X[use]]=proposal[use]
    ans=q.copy()
    ans[:,2]=out[p.y,p.x]
    return ans


def _lift(p,sol,z,xy,*,edge=.55,radius=.2,width=1.):
    """Choose one compatible displacement for all four corners and the centre.

    In a pinhole camera the projected 2D motion is rational in range. Evaluate
    it directly against the two triangles of each foreground cell. Uncovered
    space outside the first outline is never a feasible solution.
    """
    a,t,n=sol
    q=a[:len(p.x)]
    if not len(xy):return q
    reach,sampling,pad,soft,limit=.45,.08,.001*p.span,.015,.035
    pitch=p.f.scale
    tangent=p.section.sin*pitch
    steps=np.arange(-reach*p.span,reach*p.span,sampling/tangent)
    offsets=np.float32([[-1,-1],[-1,1],[1,1],[1,-1],[0,0]])*radius
    cast=Shadow(p.f,p.sa,a,t[:len(p.tri)])
    k=getattr(p.f,"inverse_distance",0.)
    shifts=np.zeros_like(p.grid,dtype='f')
    support=np.zeros_like(shifts)
    for xp in np.array_split(xy,max(1,len(xy)//24)):
        base=sample(z,xp)
        pos=xp[:,None]+offsets
        rays=np.dstack((pos,np.broadcast_to(base[:,None],pos.shape[:2])))
        origin=p.f.project(p.c.unproject(rays))
        delta=p.f.project(p.c.unproject(rays+[0.,0.,1.]))-origin
        ranges=origin[:,:,2,None]+delta[:,:,2,None]*steps
        factor=(1.-k*(origin[:,:,2,None]+delta[:,:,2,None]-p.f.offset[2]))/(1.-k*(ranges-p.f.offset[2]))
        points=origin[:,:,None,:2]+delta[:,:,None,:2]*(steps*factor)[...,None]
        i,j=np.floor(points).astype('i').transpose(3,0,1,2)
        u=points[...,0]-i;v=points[...,1]-j
        eq=cast.planes[j.clip(0,cast.h-1),i.clip(0,cast.w-1),np.int32(u>v)]
        height=eq[...,0]+u*eq[...,1]+v*eq[...,2]
        if k:
            height=p.f.offset[2]+np.divide(height,1+k*height,out=np.full_like(height,-np.inf),where=np.isfinite(height)&((1+k*height)>0))
        free=np.where(np.isfinite(height)&(j>=0)&(i>=0)&(i<cast.w)&(j<cast.h),height-ranges,-np.inf)
        need=np.maximum(0.,pad-free).max(1)
        cost=need+soft*abs(steps)[None]
        pick=cost.argmin(1)
        rows=np.arange(len(xp))
        req=need[rows,pick]
        good=np.isfinite(req)&(req>0)&(req<limit*p.span)
        loc=points[rows[good],:,pick[good]].reshape(-1,2)
        depth=np.repeat(req[good],len(offsets))
        x,y=np.floor(loc).astype(int).T
        for dx,dy in [(0,0),(1,1),(0,1),(1,0)]:
            use=np.ones(len(x),bool) if dx==dy else ((loc[:,0]-x>loc[:,1]-y)==(dx>dy))
            np.maximum.at(shifts,(y[use]+dy,x[use]+dx),depth[use])
    bump=cv2.GaussianBlur(ndi.maximum_filter(shifts,3),(0,0),width)
    field=np.maximum(bump,shifts)
    out=q.copy()
    idx=np.flatnonzero(field[p.y,p.x]>0.)
    # Every proposed displacement may be outside the accepted shadow.
    # An empty set has no projected samples for cv2.remap.
    if not len(idx):
        return out
    out[idx,2]+=field[p.y[idx],p.x[idx]]
    uv=p.c.project(p.f.unproject(out[idx]))
    D=cv2.distanceTransform(np.uint8(~p.domain),cv2.DIST_L2,5)
    miss=sample(D,uv[:,:2])
    clip=idx[miss>edge]
    if len(clip):
        # Use the remaining feasible fraction, even when the full step
        # would exceed the boundary of the other camera.
        lo=np.zeros(len(clip),'f')
        hi=np.ones_like(lo)
        proposal=out[clip]-q[clip]
        for _ in range(10):
            mid=.5*(lo+hi)
            uv=p.c.project(p.f.unproject(q[clip]+mid[:,None]*proposal))
            legal=sample(D,uv[:,:2])<=edge
            lo[legal]=mid[legal]
            hi[~legal]=mid[~legal]
        out[clip,2]=q[clip,2]+lo*proposal[:,2]
    return out

def close(p,q,z,mesh,rebuild):
    """Detect continuous openings, refine only their support and re-test the lock."""
    screen=np.float32(p.c.project(p.f.unproject(mesh[0])))
    pts,_=uncovered(screen,mesh[1],p.domain)
    if not len(pts):return q,mesh
    raw=_patch(p,mesh,z,holes(p,mesh))
    remaining=holes(p,raw)
    updated=_supported_layer(p,q,z,remaining)
    if not np.array_equal(updated,q):
        q=updated
        mesh=rebuild(p,q,z)
        raw=_patch(p,mesh,z,holes(p,mesh))
        remaining=holes(p,raw)
    probes=np.vstack([remaining,pts])
    updated=_lift(p,raw,z,probes)
    if not np.array_equal(updated,q):
        q=updated
        mesh=rebuild(p,q,z)
    probes=np.vstack([holes(p,mesh),pts])
    return q,_patch(p,mesh,z,probes,plane=True)

