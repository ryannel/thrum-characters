"""Directional measurements of a single displaced surface on fixed cameras.

Each pixel yields a first-hit point. Normal gradients measure motion ACROSS
a ridge in the sensor, never along it. Range gives a separate point-plane
equation. Both share one continuous field in world coordinates. No residual
ever moves an image, a reference mask or a camera.
"""
import numpy as np
import cv2
from base import unit,ramp
from .surface import normals
from .normal_fit import scalar
from .outline import constraints
from .match import raster_normals
from .envelope import interpolate
from .occluding import rows_for


def differential(c,q):
    """Jacobian of the two pixel coordinates and the inverse depth ray."""
    k=getattr(c,'inverse_distance',0.)
    aspect=getattr(c,'aspect',1.)
    basis=c.R
    ray=np.broadcast_to(basis[2],q.shape).copy()
    f=c.scale/(1.-k*(q[:,2]-c.offset[2]))
    u=f[:,None]*basis[0]
    v=-aspect*f[:,None]*basis[1]
    if k:
        x,y=((q[:,:2]-c.center)*[k/c.scale,-k/(aspect*c.scale)]).T
        u+=f[:,None]*x[:,None]*basis[2]
        v-=aspect*f[:,None]*y[:,None]*basis[2]
        ray-=x[:,None]*basis[0]+y[:,None]*basis[1]
    return np.float32(u),np.float32(v),np.float32(ray)


def lowpass(image,use,sigma):
    def blur(a):
        return cv2.GaussianBlur(np.float32(a),(0,0),sigma)
    num=blur(np.where(use[...,None],image,0.))
    return num/np.maximum(blur(use),1.e-5)[...,None]


def structure(current,target,mask,sigma,ids):
    """Normal displacement perpendicular to the dominant image gradient.

    A scalar constraint, even at a corner. Neighbours contribute their
    other independent directions in the local tensor solve.
    """
    a=lowpass(current,mask,sigma)
    b=lowpass(target,mask,sigma)
    mean=(a+b)*.5
    x=cv2.Sobel(mean,cv2.CV_32F,1,0,scale=.125)[ids]
    y=cv2.Sobel(mean,cv2.CV_32F,0,1,scale=.125)[ids]
    theta=.5*np.arctan2(2.*scalar(x,y),scalar(x,x)-scalar(y,y))
    du,dv=np.cos(theta),np.sin(theta)
    g=x*du[:,None]+y*dv[:,None]
    error=a[ids]-b[ids]
    energy=scalar(g,g)
    value=scalar(error,g)/np.maximum(1.e-10,energy)
    coherence=error-g*value[:,None]
    wt=energy/(energy+(.06/sigma)**2)
    wt/=1.+scalar(coherence,coherence)/(.32**2)
    return du,dv,value,wt


def measurements(v,t,n,e,span,*,exterior,pitch,stride,radius,sigma,
                 limit,depth,features,margin,outlier,projection):
    c,domain,sdf,reference,goal,valid,_=constraints(e,pitch*span)
    model,seen,d=raster_normals(c,domain.shape[::-1],v,t,n,exterior_only=exterior)
    use=domain&seen&(valid>.55)
    size=span*c.scale
    s=max(1,int(round(stride*size)))
    y,x=(np.array(np.where(use[s//2::s,s//2::s]))*s+s//2)
    if not len(x):return [],{}
    ids=y,x
    q=np.stack((x,y,d[ids]),1)
    p=c.unproject(q)
    u,w,ray=differential(c,q)
    a=model[ids]@np.float32(c.R)
    b=goal[ids]@np.float32(c.R)
    dz=reference[ids]-d[ids]
    cosine=scalar(a,unit(ray))
    support=ramp(.015,.51,cosine)*ramp(-.26,.32,scalar(a,b))
    support*=ramp(.0,margin,sdf[ids]/size) if margin else 1.
    support/=np.sqrt(1.+(dz/(outlier*span))**2)
    area=s*s/np.maximum(np.linalg.norm(np.cross(u,w),axis=1),1.e-6)
    weight=area*support/(np.sqrt(2.*np.pi)*radius*span)
    rows=[]
    def add(direction,value,score):
        keep=np.isfinite(value)&(score>1.e-5)
        step=limit*span
        val=step*np.tanh(value[keep]/step)
        rows.append((np.float32(p[keep]),direction[keep],val,score[keep]*weight[keep]))
    if features:
        dx,dy,gap,quality=structure(model,goal,use,max(.8,sigma*size),ids)
        axis=u*dx[:,None]+w*dy[:,None]
        length=np.maximum(1.e-8,np.linalg.norm(axis,axis=1))
        value=gap/length
        add(axis/length[:,None],value,features*quality/(1.+(value/(span*limit*2.))**2))
    if depth:
        axis=unit((1.-projection)*a+projection*b)
        add(axis,dz*scalar(axis,ray),depth*ramp(.04,.44,scalar(axis,unit(ray))))
    return rows,dict(count=len(x),mass=float(weight.sum()))


def fit(v,t,images,span,*,pitch=.008,stride=.026,radius=.088,sigma=.026,
        penalty=.16,anchor=2.,poles=.24,oblique=.38,depth=.31,
        features=1.,margin=.086,limit=.041,outlier=.135,projection=.36,
        exterior=False,edges=None,edge_weight=1.):
    if min(stride,radius,pitch,sigma,limit,outlier,penalty,span)<=0.:
        raise ValueError('Nonpositive fitting scale')
    n=normals(v,t)
    if edges:
        rows,summary=rows_for(v,t,images,span,exterior=exterior,**edges)
        rows=[(p,a,d,w*edge_weight) for p,a,d,w in rows]
    else:rows,summary=[],{}
    stats={}
    for i,e in enumerate(images):
        terms,stats[e.name]=measurements(v,t,n,e,span,exterior=exterior,
            pitch=pitch,stride=stride,radius=radius,sigma=sigma,limit=limit,
            depth=depth,features=features,margin=margin,outlier=outlier,projection=projection)
        along=np.max(np.abs(e.camera.R[2]@images[0].camera.R.T))
        gain=e.gain*(anchor if i==0 else 1.)*(1. if e.silhouette else poles)
        gain*=oblique+(1.-oblique)*ramp(.76,.97,along)
        rows.extend((p,a,d,w*gain) for p,a,d,w in terms)
    shift=interpolate(v,rows,radius*span,penalty) if rows else np.zeros_like(v)
    return shift,dict(images=stats,contours=summary)

