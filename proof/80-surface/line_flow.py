"""Remove unsupported changes *along* creases, preserving the fold across them.

In a neighbourhood of a smooth ridge the measured directions occupy a
plane. Its orthogonal complement is the tangent of the ridge. A notch or
a second unsupported bend contributes a component outside that plane.
Use a continuous inverse tensor rather than taking an eigenvector at
repeated eigenvalues. Integrate small rotations on the connected mesh.
"""
import numpy as np
from scipy.ndimage import gaussian_filter,map_coordinates
from base import unit,ramp
from depth.shell.surface import normals
from depth.shell.field_axis import field_axis
from relief_field import rotate_field
from bend_prior import evidence


def moments(v,t,radius,*,samples=2.3):
    low=v.min(0)
    width=v.max(0)-low
    step=max(radius/samples,float(width.max())/132.)
    shape=np.ceil(width/step).astype(int)+3
    field=np.zeros((*shape,9),'f')
    xyz=(v-low)/step+1
    i,j=np.triu_indices(3)
    for start in range(0,len(t),120000):
        tri=t[start:start+120000]
        a,b,c=xyz[tri.T]
        face=np.cross(b-a,c-a)
        mid=(a+b+c)/3
        base=mid.astype(np.int32)
        frac=mid-base
        data=np.column_stack([face,face[:,i]*unit(face)[:,j]])
        for sign in np.ndindex(2,2,2):
            weight=np.prod(np.where(sign,frac,1.-frac),axis=1)
            np.add.at(field,tuple((base+sign).T),data*weight[:,None])
    axis=np.zeros((len(v),9),'f')
    for k in range(9):
        blurred=gaussian_filter(field[...,k],radius/step,mode='constant')
        axis[:,k]=map_coordinates(blurred,xyz.T,order=1,mode='nearest')
    norm=np.maximum(1.e-12,axis[:,[3,6,8]].sum(1))
    mean=axis[:,:3]/norm[:,None]
    tensor=np.zeros((len(v),3,3),'f')
    tensor[:,i,j]=tensor[:,j,i]=axis[:,3:]/norm[:,None]
    return mean,tensor


def filtered(n,mean,tensor,*,cut=.054,prior=.28,strength=1.):
    if cut<=0. or not 0<=prior<=1 or not 0<=strength<=2:
        raise ValueError("Invalid normal integration")
    diff=n-mean
    # Roll off high-variance components of the residual. Where there is
    # no preferred direction this amounts to isotropic normal diffusion.
    A=tensor/cut+np.eye(3,dtype='f')
    along=np.linalg.solve(A,diff[...,None])[...,0]
    return unit(n-strength*(along+prior*(diff-along)))


def smooth(v,t,images,span,*,radius=.103,reach=.119,cut=.071,prior=.30,
           strength=1.13,clip=.048,weight=1.,stiffness=.105,turn=1.52,width=.18,
           window=.249,front=1.,begin=.051,end=.25,protect=.48,
           pitch=.009,low=11.,high=32.,observed=True):
    x=np.float32(v)
    n=normals(x,t)
    mean,tensor=moments(x,t,span*radius)
    target=filtered(n,mean,tensor,cut=cut,prior=prior,strength=strength)
    carrier=field_axis(x,t,span*window)
    mask=ramp(begin,end,1.-np.linalg.norm(mean,axis=1))
    mask*=1.-front*ramp(.36,.79,carrier@images[0].camera.R[2])
    if observed:
        supported,seen,wrong=evidence(x,t,n,images,span,pitch=pitch,low=low,high=high)
        from depth.shell.surface import average
        from depth.shell.fairing import smooth as diffuse,iterations
        g=average(t,len(v))
        good,dispute=diffuse(g,np.stack([supported,wrong],1),
                             iterations(v,t,span*radius*.35)).T
        mask*=ramp(.012,.19,dispute)*(1.-protect*ramp(.19,.78,good))
    dx,stats=rotate_field(x,t,n,target,mask*weight,np.zeros(len(v),'f'),n,span,reach,clip,
                         stiffness=stiffness,turn=turn,width=width)
    stats["material"]=int((mask>.15).sum())
    return dx,stats

