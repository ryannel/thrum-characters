"""Integrate visible normal evidence on a single shared triangle graph.

A vertex has one position and one accumulated normal for *all* cameras.
Local uncertainty affects inference. It never changes evaluation support.
"""
import numpy as np
import cv2
from scipy import sparse
from scipy.sparse.linalg import cg
from base import unit
from raster import sample
from ..section import raster_camera
from .surface import graph, average, normals


def scalar(a,b):
    return np.einsum("ij,ij->i",a,b)


def at_scale(exposure, pitch):
    """Band-limit measured samples before downsampling to a working mesh scale."""
    cam = exposure.camera
    h,w = exposure.z.shape
    scale = min(1., 1./(pitch*cam.scale))
    rows,cols = round(h*scale),round(w*scale)
    if min(rows,cols)<3:
        raise ValueError("Too few samples for the requested working resolution")
    def shrink(a):
        return cv2.resize(np.float32(a),(cols,rows),interpolation=cv2.INTER_AREA)
    use = exposure.valid & exposure.domain
    m = shrink(use)
    depth = shrink(np.where(use,exposure.z,0.)) / np.maximum(m,.001)
    normal = shrink(np.where(use[...,None],exposure.normal,0.))
    length = np.linalg.norm(normal,axis=2)
    normal /= np.maximum(length,.001)[...,None]
    return depth,normal,m,length,np.float32([cols/w,rows/h])


def observations(v,t,exposures,guide,actual,pitch,span,*,power=9,layers=None):
    """Prefer broadside, unoccluded views and downweight inconsistent depth.

    Use a smooth guide for sensor choice. A tiny local crease must not rotate
    the dominant camera back and forth along adjacent vertices.
    """
    for index,e in enumerate(exposures):
        cam=e.camera
        depth,n,valid,length,ratio=at_scale(e, pitch)
        h,w=depth.shape
        pos=cam.project(v).astype("f")
        coord=(pos[:,:2]+.5)*ratio-.5
        large=guide@np.float32(cam.R[2])
        small=actual@np.float32(cam.R[2])
        ok=((large>0) & (small>-.15) & (coord[:,0]>=0) & (coord[:,0]<=w-1) &
            (coord[:,1]>=0) & (coord[:,1]<=h-1))
        if not np.any(ok):
            continue
        # Depth buffer from the candidate itself, including occluders. Use
        # pixel centres of a true camera resample for perspective-correct depth.
        scale=min(1., max(.35,2.0/(cam.scale*pitch)))
        if scale<1.:
            buf=cam.resample(scale)
            screen=buf.project(v).astype("f")
        else:
            buf, screen=cam,pos
        size=np.maximum(3,np.rint(np.array(e.z.shape[::-1])*scale)).astype(int)
        hit,bc,d=raster_camera(buf,screen,t,*size)
        if layers is not None:
            from .layer_support import consistency
            # Use the z-buffer grid for the comparison, then sample the
            # confidence with the same coordinates as the visibility test.
            dref,_,measured,_,_=at_scale(e,1./buf.scale)
            trust=consistency(dref,d,(hit>=0)&(measured>.5),span,buf.scale,**layers)
        del hit,bc
        ids=np.flatnonzero(ok)
        gap=sample(d,screen[ids,:2],cv2.INTER_NEAREST) - screen[ids,2]
        ids=ids[(gap<2.0*pitch)&(gap>-2.0*pitch)]
        if len(ids)==0:
            continue
        xy=coord[ids]
        rel=sample(valid,xy)
        density=sample(length,xy)
        local=unit(sample(n,xy))
        direction=local @ np.float32(cam.R)
        dz=sample(depth,xy)-pos[ids,2]
        incidence=np.maximum(0.,large[ids])
        # Do not gate on a named feature or on its residual in the scoreboard.
        wgt=(e.gain * incidence**power * np.clip(.45+.65*small[ids],0.,1.)
             * np.clip(local[:,2]*1.6,0.,1.) * np.clip(2*rel-1.,0.,1.)
             * np.clip(1.25*density,0.,1.) / (1. + (dz/(span*.16))**2))
        if layers is not None:wgt*=sample(trust,screen[ids,:2])
        advance=dz * incidence
        yield index,ids,wgt.astype("f"),direction.astype("f"),advance.astype("f")


def collect(v,t,exposures,guide,actual,pitch,span,*,power=9):
    count=len(v)
    n=np.zeros_like(v)
    weight=np.zeros(count,"f")
    motion=np.zeros_like(weight)
    peak=np.zeros_like(weight)
    source=np.full(count,-1,"i")
    for number,ids,w,d,dz in observations(v,t,exposures,guide,actual,pitch,span,power=power):
        weight[ids]+=w
        n[ids]+=w[:,None]*d
        motion[ids]+=w*dz
        wins=w>peak[ids]
        source[ids[wins]]=number
        peak[ids[wins]]=w[wins]
    den=np.maximum(weight,.00001)
    return unit(n),weight,motion/den,source,peak/den


def gradient(v,tri,guide,target,*,screen):
    """Sparse least squares for a scalar displacement on each guide ray.

    Let the endpoints of an edge slide on the smooth outward field. Its
    vector must be perpendicular to the shared observed normal. The weak
    screen fixes the integration constant and retains low frequency shape.
    """
    g=graph(tri,len(v))
    row=np.repeat(np.arange(len(v),dtype="i"),np.diff(g.indptr))
    col=g.indices
    rhs=np.zeros(len(v),"f")
    for a in range(0,len(row),100000):
        i,j=row[a:a+100000],col[a:a+100000]
        u=v[j]-v[i]
        n=unit(target[i]+target[j])
        co=scalar(n,.5*(guide[i]+guide[j]))
        desired=scalar(n,u)/np.maximum(.3,co)
        h=np.sqrt(scalar(u,u))*1.6
        np.add.at(rhs,i,np.clip(desired,-h,h))
    deg=np.diff(g.indptr).astype("f")
    penalty=deg*screen
    # Use the same first-order operator both ways around an edge.
    mat=sparse.diags(deg+penalty,format="csr",dtype="f")-g
    return mat,rhs,penalty


def guarded_update(v,tri,delta):
    """Backtrack locally at a sign change. Never delete folded faces.

    An isolated failed triangle used to halve just its three vertices.
    That transfers a large gradient into the next triangle on a fine mesh.
    Taper the step over a neighbourhood, then back off globally if necessary.
    Every accepted proposal passes the full orientation test unchanged.
    """
    if not np.isfinite(delta).all():
        raise ValueError("Invalid vertex update")
    step=delta.copy()
    a_matrix=None
    for iteration in range(25):
        proposed=v+step
        bad=[]
        for start in range(0,len(tri),120000):
            f=tri[start:start+120000]
            a,b,c=v[f.T]
            na=np.cross(b-a,c-a)
            a,b,c=proposed[f.T]
            nb=np.cross(b-a,c-a)
            failed=scalar(na,nb)<=.12*scalar(na,na)
            if np.any(failed):bad.append(f[failed])
        if not bad:return proposed
        if iteration>=9:
            step*=.5
            continue
        if a_matrix is None:
            a_matrix=average(tri,len(v))
        weight=np.zeros(len(v),"f")
        weight[np.vstack(bad).ravel()]=1.
        for _ in range(5):
            weight=np.maximum(weight,a_matrix@weight)
        step*=(1.-.55*np.sqrt(weight))[:,None]
    raise ValueError("No orientation-preserving update")


def refine(v,t,exposures,span,spacing,*,falloff=.075,steps=2,power=9,
           bias=.16,slope=.9,smooth=12,verbose=False,fem=True):
    """Integrate observed gradients while retaining the broad silhouette."""
    v=np.ascontiguousarray(v,"f")
    t=np.ascontiguousarray(t,"i")
    m=average(t,len(v))
    screen=.25*(spacing/(falloff*span))**2
    for _ in range(steps):
        actual=normals(v,t)
        guide=actual.copy()
        for i in range(smooth):
            guide = m @ guide
        guide=unit(guide)
        observed,weight,dz,source,pure=collect(v,t,exposures,guide,actual,spacing,span,power=power)
        trust=slope*weight/(weight+.04)
        matching=scalar(observed,guide)
        trust*=np.clip((matching+.2)*2.,0.,1.)
        target=unit(guide+trust[:,None]*(observed-guide))
        if fem:
            mat,rhs,penalty=elements(v,t,guide,target,falloff*span)
        else:
            mat,rhs,penalty=gradient(v,t,guide,target,screen=screen)
        bound=span*.06
        prior=np.clip(dz,-bound,bound)*bias*trust
        x,code=cg(mat,rhs+prior*penalty,M=sparse.diags(1./mat.diagonal(),format="csr"),rtol=0.0003,maxiter=180)
        if code<0 or not np.isfinite(x).all():
            raise ValueError("Unstable normal integration")
        x=bound*np.tanh(x/bound)
        if verbose:
            print("Integrate",code,"travel",np.round(np.percentile(x,[1,50,99]),3),
                  "unseen",np.sum(source<0),"confidence",np.round(np.percentile(pure,[5,50,95]),3))
        v=guarded_update(v,t,x[:,None]*guide)
    return v


def elements(v,t,guide,target,length):
    """Integrate the normal over actual triangle area.

    An edge-only sum can imprint the directions of the extraction lattice on
    a smooth cheek. Integrate the squared tangential gradient on each face.
    The screen is in world units so subdivision does not change its strength.
    """
    parts=np.empty((len(t),3),"f")
    mass=np.zeros(len(v),"f")
    rhs=np.zeros(len(v),"f")
    for start in range(0,len(t),80000):
        faces=t[start:start+80000]
        a,b,c=faces.T
        p,q,r=v[a],v[b],v[c]
        up=np.cross(q-p,r-p)
        size=np.maximum(np.linalg.norm(up,axis=1),length*length*1.e-10)
        unit_up=up/size[:,None]
        d=unit(guide[a]+guide[b]+guide[c])
        n=unit(target[a]+target[b]+target[c])
        strength=np.maximum(.35,scalar(n,d))
        # Basis gradients are normal cross opposite edge, divided by twice
        # triangle area. The area cancels in the load vector.
        rot=np.cross(n,unit_up)/strength[:,None]
        pos=p,q,r
        for k in range(3):
            i=(k+1)%3
            j=(k+2)%3
            side=pos[j]-pos[i]
            w=.5*scalar(pos[i]-pos[k],pos[j]-pos[k])/size
            parts[start:start+len(faces),i]=w
            np.add.at(rhs,faces[:,k],-.5*scalar(rot,side))
            np.add.at(mass,faces[:,k],size/(6.*length**2))
    ids=np.ascontiguousarray(t,"i")
    a=sparse.coo_matrix((parts.ravel(),(ids.ravel(),np.roll(ids,-1,axis=1).ravel())),
                        shape=(len(v),len(v))).tocsr()
    w=a+a.T
    return sparse.diags(np.asarray(w.sum(axis=1)).ravel()+mass,format="csr")-w,rhs,mass

