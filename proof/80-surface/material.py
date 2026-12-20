"""Cross-scale deformation of a single connected skin.

The coarse exterior is a geometric prior. It never replaces an observation.
Its only effect is a weighted displacement on the fine mesh. In particular
there is no cut or join between charts, and no blending of normal textures.
"""
import numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter,map_coordinates
from base import unit,ramp
from depth.shell.normal_fit import scalar
from depth.shell.surface import average,normals
from depth.shell.fairing import smooth,iterations
from depth.shell.field_axis import field_axis
from relief_field import rotate_field


def dispersion(v,t,radius,samples=2.3):
    """Cancellation of oriented area inside the same physical aperture."""
    low=v.min(0)
    width=v.max(0)-low
    step=max(radius/samples,float(width.max())/170)
    shape=np.ceil(width/step).astype(int)+3
    field=np.zeros((*shape,4),'f')
    xyz=(v-low)/step+1
    for start in range(0,len(t),120000):
        tri=t[start:start+120000]
        a,b,c=xyz[tri.T]
        face=np.cross(b-a,c-a)
        mid=(a+b+c)/3
        base=mid.astype(np.int32)
        frac=mid-base
        data=np.column_stack([face,np.linalg.norm(face,axis=1)])
        for sign in np.ndindex(2,2,2):
            weight=np.prod(np.where(sign,frac,1.-frac),axis=1)
            np.add.at(field,tuple((base+sign).T),data*weight[:,None])
    axis=np.zeros((len(v),4),'f')
    for k in range(4):
        blurred=gaussian_filter(field[...,k],radius/step,mode='constant')
        axis[:,k]=map_coordinates(blurred,xyz.T,order=1,mode='nearest')
    return np.clip(1.-np.linalg.norm(axis[:,:3],axis=1)/np.maximum(1.e-12,axis[:,3]),0.,1.)


def transfer(v,t,images,span,*,guide,aperture=.127,low=.09,high=.37,blur=.021,
        patch=.024,clip=.046,reach=.048,align=1.,turn=1.1,width=.4,stiffness=.15,
        weight=.96,window=.253,primary=.96,observation=0.,ring=18):
    """A local moving plane provides position and orientation observations."""
    u,f=guide
    if not (0<low<high and min(clip,reach,aperture,patch,blur,span)>0.):
        raise ValueError("Invalid scale for transfer")
    n=normals(v,t)
    g=average(t,len(v))
    graph=iterations(v,t,span*blur)
    # Opposite sides of a thin object count as conflicting area here even
    # when each of them is nearly flat intrinsically.
    curvature=ramp(low,high,dispersion(v,t,aperture*span))
    if primary:
        broad=field_axis(v,t,span*window)
        curve=broad@images[0].camera.R[2]
        curvature*=1.-primary*ramp(.36,.79,curve)
    carrier=smooth(g,curvature,graph)
    if observation:
        from bend_prior import evidence
        support,seen,wrong=evidence(v,t,n,images,span,pitch=.009,low=11.,high=31.)
        carrier*=1.-observation*(1.-ramp(.019,.28,smooth(g,wrong,graph)))
    active=np.flatnonzero(carrier>.001)
    if not len(active):
        return np.zeros_like(v),dict(areas=0)
    tn=normals(u,f)
    index=cKDTree(u)
    amount=np.zeros(len(v),'f')
    direction=n.copy()
    scale=span*patch
    for i in range(0,len(active),54000):
        j=active[i:i+54000]
        dist,neighbors=index.query(v[j],k=ring)
        angle=tn[neighbors]
        c=np.einsum('ijk,ik->ij',angle,n[j])
        w=np.exp(-.5*(dist**2-dist[:,:1]**2)/scale**2)
        w*=np.maximum(.01,ramp(-.64,.56,c))
        w/=np.maximum(1.e-12,np.sum(w,axis=1))[:,None]
        direction[j]=unit(np.einsum('ij,ijk->ik',w,angle))
        offset=np.einsum('ijk,ijk->ij',u[neighbors]-v[j,None,:],angle)
        amount[j]=np.einsum('ij,ij->i',w,offset)
    amount=align*(span*clip)*np.tanh(amount/(span*clip))*carrier
    x=np.float32(v)
    # A single screened Poisson integration for orientation AND position.
    # No motion in the absence of an error in the field.
    dx,stats=rotate_field(x,t,n,direction,carrier*weight,amount,direction,span,
                          reach,clip,stiffness=stiffness,turn=turn,width=width)
    stats.update(areas=len(active),strong=int((carrier>.5).sum()))
    return dx,stats

