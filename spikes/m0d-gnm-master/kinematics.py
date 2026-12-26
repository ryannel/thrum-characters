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

def skin(v,w,T):
    M=(w@T[:,:3].reshape(-1,12)).reshape(-1,3,4)
    return np.einsum('ijk,ik->ij',M[:,:,:3],v)+M[:,:,3]

def restpose():
    return np.tile(np.eye(3),(89,1,1))

def leg(local,base,hip,ankle,sole):
    base=60 if base==0 else 56
    sign=1 if base==60 else -1
    j=bind()[:,:3,3]
    top,km,ft=j[base:base+3]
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
    local[base]=local[0].T@femur
    local[base+1]=femur.T@tibia
    local[base+2]=tibia.T@sole

def arm(local,base,abd,swing,elbow,roll,curl,lift=0,protract=0,supinate=0):
    side=1 if base==0 else -1
    i=32 if base==0 else 8
    j=bind()[i:,:3,3]
    palm=j[8]-j[20]
    shoulder=ry(-side*protract)@rz(side*lift)
    upper=rz(side*abd)@rx(-swing)
    fore=upper@rx(-elbow)
    R=upper@along(j[2]-j[1]).T
    A=fore@along(j[3]-j[2]).T
    local[i]=shoulder
    local[i+1]=shoulder.T@R
    local[i+2]=R.T@A
    local[i+3]=A.T@fore@ry(-side*roll)@rz(side*supinate)@along(j[3]-j[2]).T
    for f in range(1,5):
        for n,bend in enumerate((25,43,22)):
            local[i+5+4*f+n]=rotate(-side*palm,bend*curl)
def distribute(L):
    J=bind()[:,:3,3]
    for b,i in zip((56,60,57,61,9,33,10,34),range(64,88,3)):
        axis=unit(J[b+1]-J[b])
        upper=b in (56,60,9,33)
        q=Rotation.from_matrix(L[b if upper else b+1]).as_quat(canonical=True)
        theta=np.degrees(2*np.arctan2(axis@q[:3],q[3]))
        for r in range(3):L[i+r]=rotate(axis,theta*((r+1)*.25-upper))
    return L
