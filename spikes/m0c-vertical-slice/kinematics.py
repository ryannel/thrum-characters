"""Portable FK, analytical leg IK and local twist distribution, independent of the takes."""
from functools import lru_cache
import numpy as np
from foundation import CACHE, PARENT, NAMES, norm, unit, Rotation
from body.motion import between, along, rx, ry, rz, rotate, FINGERS

@lru_cache(maxsize=1)
def bind():
    return np.load(CACHE/'source.npz')['bind']

def locrot(trans):
    """Pose rotations relative to each parent, expressed in world bind axes."""
    r=trans[...,:3,:3]
    res=r.copy()
    res[...,1:,:,:]=r[...,PARENT[1:len(trans[0]) if trans.ndim==4 else len(trans)],:,:].swapaxes(-2,-1)@r[...,1:,:,:]
    return res

def transforms(local,origin):
    """Rotate about the shared bind pivots. Children follow their anatomical parent."""
    j=bind()[:,:3,3]
    out=np.tile(np.eye(4),(len(local),1,1))
    for k,R in enumerate(local):
        if k:
            parent=out[PARENT[k]]
            R=parent[:3,:3]@R
            at=parent[:3,:3]@j[k]+parent[:3,3]
        else:
            at=origin
        out[k,:3,:3]=R
        out[k,:3,3]=at-R@j[k]
    return out

def distribute(local):
    for base in (0,32):
        for i,k,u in ((7,29,.47),(8,31,.5),(25,34,.45),(26,36,.50)):
            local[base+k]=between(local[base+i].T,np.eye(3),u)
        for k,u in ((32,.34),(33,.72)):
            local[base+k]=between(np.eye(3),local[base+9],u)
    return local

def skin(v,w,T):
    M=(w@T[:,:3].reshape(-1,12)).reshape(-1,3,4)
    return np.einsum('ijk,ik->ij',M[:,:,:3],v)+M[:,:,3]

def restpose():
    return np.tile(np.eye(3),(70,1,1))

def leg(local,base,hip,ankle,sole):
    sign=1 if base==0 else -1
    j=bind()[:,:3,3]
    top,km,ft=j[base+25:base+28]
    th,ca=km-top,ft-km
    a,b=norm(th),norm(ca)
    start=hip+local[0]@(top-j[0])
    d=ankle-start
    r=norm(d)
    if r>a+b+1.e-6:
        raise ValueError(f'Foot beyond reach by {(r-a-b)*1000:.2f} mm')
    u=unit(d)
    pole=np.array([.093*sign,0.,1.])
    fwd=unit(pole-(u@pole)*u)
    t=(a*a-b*b+r*r)/(2*r)
    knee=u*t+fwd*np.sqrt(max(0.,a*a-t*t))
    # Use one plane for both hinge axes, even for near-horizontal thighs.
    def frame(axis,side):
        y=-unit(axis)
        z=unit(np.cross(side,y))
        return np.stack((np.cross(y,z),y,z),axis=-1)
    lateral=np.cross(-u,fwd)
    static=np.cross(-th,-ca)
    femur=frame(knee,lateral)@frame(th,static).T
    tibia=frame(d-knee,lateral)@frame(ca,static).T
    local[base+25]=local[0].T@femur
    local[base+26]=femur.T@tibia
    local[base+27]=tibia.T@sole

def arm(local,base,abd,swing,elbow,roll,curl,lift=0,protract=0,supinate=0):
    """Angles in degrees. Swing and lift live in chest space."""
    side=1 if base==0 else -1
    j=bind()[base:,:3,3]
    palm=j[13]-j[22]
    shoulder=ry(-side*protract)@rz(side*lift)
    upper=rz(side*abd)@rx(-swing)
    fore=upper@rx(-elbow)
    R=upper@along(j[8]-j[7]).T
    A=fore@along(j[9]-j[8],palm).T
    local[base+6]=shoulder
    local[base+7]=shoulder.T@R
    local[base+8]=R.T@A
    local[base+9]=A.T@fore@ry(-side*roll)@rz(side*supinate)@along(j[9]-j[8],palm).T
    for i,ratio in enumerate((.36,.86,1.,1.08,1.15)):
        axis=side*(j[9]-j[16]) if i==0 else -side*palm
        for n,bend in enumerate((28.,49.,25.)):
            local[base+10+3*i+n]=rotate(axis,ratio*bend*curl)
