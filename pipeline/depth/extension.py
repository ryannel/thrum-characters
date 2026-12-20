"""Triangulate newly visible samples under the continuous front constraint."""
import cv2
import numpy as np

from raster import interp
from .turn import apron
from .section import raster_camera
from .relief import mesh
from .coverage import occupancy
from .transition import continue_normals,band


def layer(p,z,q,sp,*,frontier=.04,ring=2,margin=.0,rim=True,reach=1.6,quiet=False,subpixel=False,overlap=False,flow=None):
    """Build the still-open part of the second surface. Allow a new ray
    at its source range before testing the first projection."""
    uv=p.c.project(p.f.unproject(q))
    retained=p.tri[~sp]
    hit,bar,shared=raster_camera(p.c,uv,retained,p.w,p.h)
    # Negative sign means the old surface lies behind the new observation.
    fresh=p.domain&(shared+frontier<z)
    if not quiet: print('front coverage',np.sum(shared>-9999),'fresh',fresh.sum(),
                         'add',np.sum(fresh&(shared>-9999)),'excess',np.sum(p.domain&(shared-frontier>z)))
    need=fresh
    if subpixel:
        from depth.coverage import occupancy
        need=fresh|(p.domain&(occupancy(uv,retained,p.w,p.h)<65535))
    support=cv2.dilate(np.uint8(need),np.ones((ring*2+1,ring*2+1),'uint8')).astype(bool)&p.domain
    n=continue_normals(q,retained,p.n,p.f,p.c,p.normalb,fresh,hit,bar,length=reach,limit=.72,overlap=overlap)
    shape=z.copy()
    shape[support&~fresh]=z[support&~fresh]-margin
    if flow:
        from depth.transition import band
        visible=(hit>=0)&~fresh
        shape=band(visible,fresh,shape,shared,p.c.scale,**flow)
    if rim:v,tri,codes=apron(p.c,shape,n,support,p.domain,.25)
    else:v,tri=mesh(shape,support,p.c);codes=n[support]
    extra=np.float32(p.f.project(v))
    raw=codes@p.c.R@p.f.R.T
    rgb=np.uint8(np.rint(np.clip(127.5+raw*np.float32([-127.5,127.5,127.5]),0,255)))
    return extra,tri,rgb

def pack(base,patch):
    q,t,n=base
    e,f,c=patch
    ids,inv=np.unique(f.ravel(),return_inverse=True)
    return (np.vstack([q,e[ids]]),np.vstack([t,(inv.reshape(-1,3)+len(q)).astype('uint32')]),
            np.vstack([n,c[ids]]))

def solve(p,base,patch,z,sp,*,passes=8,radius=2.,step=.08,maxstep=12.,hard=.4,scale_guard=.15,
          taper=1.,margin=.05,nstep=15,masking=1,timeout=0.,first=0.,sides=False,goal='bound',grow=0.):
    from depth.occlusion import Shadow
    test=Shadow(p.f,p.sa,*base[:2])
    e,t,n=patch
    if not len(t):return base,patch
    uv=p.c.project(p.f.unproject(e))
    x,y=np.int32(np.rint(uv[:,:2])).T
    h,w=z.shape
    scale=p.section.sin*p.f.scale
    motion=np.zeros(len(e),'f')
    floor=motion.copy()
    projected=e.copy()
    offsets=np.geomspace(step/scale,maxstep/scale,nstep)
    if masking:
        old=occupancy(p.c.project(p.f.unproject(base[0])),base[1],w,h)
        need=p.domain&(old<65535)
        if masking>1:need=cv2.dilate(np.uint8(need),np.ones((2*masking-1,)*2,'uint8'))>0
        target=np.any(need[y[t],x[t]],axis=1)
    else:target=np.ones(len(t),bool)
    def vertices(faces):
        ids,k=np.unique(faces.ravel(),return_inverse=True)
        return ids,k.reshape(-1,3)
    def project(ids,value):
        ray=uv[ids].copy()
        ray[:,2]-=value
        return np.float32(p.f.project(p.c.unproject(ray)))
    for r in range(passes):
        bad=test.test(projected,t)
        work=t[bad&target]
        if not len(work):break
        goals=np.zeros(len(work),'f')
        good=np.zeros(len(work),bool)
        for k in offsets:
            ix=np.flatnonzero(~good)
            if not len(ix):break
            ids,tri=vertices(work[ix])
            depth=motion[ids]+k
            change=~test.test(project(ids,depth),tri)
            goals[ix[change]]=k
            good[ix[change]]=True
        print('sweep',r,bad.sum(),len(work),good.sum(),np.percentile(goals,[0,50,95,100]))
        a=np.zeros(len(e),'f')
        np.maximum.at(a,work,goals[:,None])
        use=a>0
        if not use.any():break
        floor[use]=np.maximum(floor[use],motion[use]+a[use]+margin/scale)
        field=np.zeros_like(z,'f')
        np.maximum.at(field,(y,x),floor)
        border=int(np.ceil(radius*taper))
        if border:field=cv2.dilate(field,np.ones((border*2+1,)*2,'uint8'))
        bump=cv2.GaussianBlur(field,(0,0),radius)[y,x] if radius else field[y,x]
        motion=np.maximum(motion, (1.-hard)*bump+hard*np.maximum(bump,floor))
        motion=np.minimum(motion,maxstep*1.35/scale)
        ids=np.flatnonzero(motion!=0.)
        projected[ids]=project(ids,motion[ids])
    bad=test.test(projected,t)
    print('motion',np.percentile(motion,[25,50,75,95,99,100]),'clipped',bad.sum(),'required',np.sum(bad&target))
    return base,(projected,t[~bad],n)

def expose(p,base,patch,*,sub=4):
    q,t,n=pack(base,patch)
    xyz=np.float32(p.c.project(p.f.unproject(q)))
    grid=occupancy(xyz,t,p.w,p.h,sub)
    h,b,d=raster_camera(p.c,xyz,t,p.w,p.h)
    holes=(grid<(1<<(sub**2))-1)|(h<0)
    full=cv2.erode(np.uint8(p.domain),np.ones((3,3),'uint8'))>0
    return holes&full,holes&p.domain,h,d

def seal(p,base,patch,original,z,*,maxstep=70.,baseline=0.,nstep=36,both=True,multi=2.,tol=.04,
         margin=0.,sub=4,smooth=0,debug=True,recover=True,lower=.0,bias=0.,guard=1,minimum=.05):
    """Use only the original captured surface around an uncovered sample.
    Measure remaining freedom on each ray independently without moving XY."""
    e,t,n=patch
    x0,t0,n0=original
    inside,holes,hit,d=expose(p,base,patch)
    start=inside if guard else holes
    print('open',inside.sum(),holes.sum())
    if not start.any():return patch
    from depth.occlusion import Shadow
    test=Shadow(p.f,p.sa,*base[:2])
    seen=cv2.dilate(np.uint8(start),np.ones((3,3),'uint8'))>0
    uv=p.c.project(p.f.unproject(x0))
    x,y=np.int32(np.rint(uv[:,:2])).T
    needs=np.all(seen[y[t0],x[t0]],axis=1)
    target=t0[needs]
    target=target[test.test(e,target)]
    if not len(target):return patch
    ids,inv=np.unique(target.ravel(),return_inverse=True)
    faces=inv.reshape(-1,3)
    print('candidates',len(faces))
    xyz=uv[ids].copy()
    old=p.c.project(p.f.unproject(e[ids]))[:,2]
    tan=p.section.sin*p.f.scale
    first=xyz[:,2].copy()
    xyz[:,2]+=baseline*(old-first)
    if bias:xyz[:,2]-=bias/tan
    def proj(u,m):
        pts=u.copy()
        pts[:,2]+=m
        return np.float32(p.f.project(p.c.unproject(pts)))
    starts=np.zeros(len(faces),'f')
    near=test.test(proj(xyz,0.),faces)
    best=~near
    for amount in np.geomspace(minimum/tan,maxstep/tan,nstep):
        for off in ((-amount,amount) if both else (-amount,)):
            if not (~best).any():break
            ok=~test.test(proj(xyz,off),faces[~best])
            valid=np.flatnonzero(~best)[ok]
            starts[valid]=off
            best[valid]=True
    if debug:print('rescued',best.sum(),'available',(starts[best]==0).sum(),'positive',(starts>0).sum(),
                    np.percentile(starts,[0,20,50,80,100]))
    if not best.any():return patch
    def addleg(points,extra,codes,pieces):
        return np.vstack([points,extra]),np.vstack([t,len(points)+pieces]),np.vstack([n,codes])
    if not recover:
        return addleg(e,proj(xyz,0.),n0[ids],faces[~near])
    # Choose the least movement satisfying every incident triangle. If two
    # directions disagree at an occlusion, prefer the smaller displacement.
    def update(a,f,d):
        neg=np.zeros(len(a),'f');pos=neg.copy()
        np.minimum.at(neg,f,d[:,None])
        np.maximum.at(pos,f,d[:,None])
        u=np.where((neg!=0)&(pos!=0),np.where(pos<abs(neg),pos,neg),pos+neg)
        return a+u
    offsets=update(np.zeros(len(ids),'f'),faces,starts)
    goal=proj(xyz,offsets)
    valid=~test.test(goal,faces)
    print('shared legal',valid.sum(),len(valid))
    # Occultation cuts may have no continuous solution in this component.
    # Split coverage by connected regions of compatible travel.
    parts=[goal];tri=[faces[valid]];codes=[n0[ids]]
    if multi:
        spare=best&~valid
        for sign in (-1,1):
            for jump in np.unique(starts[spare&(starts*sign>=0)]):
                subset=faces[spare&(starts==jump)]
                i,k=np.unique(subset.ravel(),return_inverse=True)
                b=proj(xyz[i],jump)
                f=k.reshape(-1,3)
                ok=~test.test(b,f)
                tri.append(f[ok]+sum(len(u) for u in parts));parts.append(b);codes.append(n0[ids[i]])
                if jump==0:spare[starts==0]=False
    return addleg(e,np.vstack(parts),np.vstack(codes),np.vstack(tri))

def repair(p,base,patch,z,sp,*,params,**kwargs):
    base,projected=solve(p,base,patch,z,sp,**params)
    return base,seal(p,base,projected,patch,z,**kwargs)

def stitch(p,mesh,*,length=2.2,limit=.65,extrapolate=True,overlap=True,damp=1.,src='measured',smooth=0.):
    q,t,n=mesh
    nt=len(p.tri)
    ids=np.unique(t[nt:].ravel())
    uv=p.c.project(p.f.unproject(q))
    hit,bar,d=raster_camera(p.c,uv,t,p.w,p.h)
    fresh=(hit>=nt)&p.domain
    seen=(hit>=0)&(hit<nt)&p.domain
    edge=seen&cv2.dilate(np.uint8(fresh),np.ones((3,3),'uint8')).astype(bool)
    a=np.zeros_like(p.normalb)
    b=p.normalb
    C=np.float32([-127.5,127.5,127.5])
    a[edge]=((interp(n,t,hit[edge],bar[edge])-127.5)/C)@p.f.R@p.c.R.T
    if smooth:
        m=cv2.GaussianBlur(np.float32(edge),(0,0),smooth)
        r=cv2.GaussianBlur((a-b)*np.float32(edge[:,:,None]),(0,0),smooth)
        a[edge]=b[edge]+r[edge]/np.maximum(1.e-6,m[edge,None])
    r=band(seen,fresh,b,a,p.c.scale,length=length,limit=limit)
    if overlap:
        r[edge]=a[edge]
    pix=uv[ids,:2]
    u,v=np.int32(np.rint(pix)).T
    use=(fresh|edge)[v,u]
    val=r[v[use],u[use]]@p.c.R@p.f.R.T
    n=n.copy()
    rgb=np.round(np.clip(127.5+val*C,0.,255.))
    n[ids[use]]=np.uint8(np.rint(rgb*damp+(1.-damp)*n[ids[use]]))
    return q,t,n

