"""An orthographic pose drawing for one H3 exposure, with no identity reference.

Use just the stock HM08, its joint pivots and the bundled skin weights.
The signed sheet is loaded separately by the capture script. Neither
this mesh nor its normals can enter the sculpt.
"""
import numpy as np
from scipy.spatial.transform import Rotation

from h3_body import Camera, orbit, VIEWS, Surface
import base
from raster import raster, interp

def frame(d,e):
    y=base.unit(np.array(d))
    z=base.unit(np.cross(y,e))
    return np.array([y,np.cross(z,y),z]).T


def plane(a,forward=0.):
    return base.unit(np.array([np.sin(np.radians(a)),-np.cos(np.radians(a)),forward]))


def place(a,b,u,D,aim,old):
    r=frame(D,aim)@frame(b-a,old).T
    return (r,u-r@a),u+r@(b-a)


def transforms(j,arm=30.,fore=32.,hand=26.):
    """Straighten the two forearms, show both palms and separate all digits."""
    transforms={name:(np.eye(3),np.zeros(3)) for name in j}
    for side,sg in [('Left',1),('Right',-1)]:
        def point(k):
            return j[side+k][0]
        a,b,c=point('Arm'),point('ForeArm'),point('Hand')
        across=point('HandIndex1')-point('HandPinky1')
        outward=np.array([sg,0,0])
        transforms[side+'Arm'],u=place(a,b,a,plane(sg*arm),plane(sg*fore,.10),c-b)
        transforms[side+'ForeArm'],wrist=place(b,c,u,plane(sg*fore,.10),outward,across)
        transforms[side+'Elbow'],_=place(b,c,u,plane(sg*fore,.10),-plane(sg*arm),a-b)
        palm,_=place(c,point('HandMiddle1'),wrist,plane(sg*hand,.04),outward,across)
        transforms[side+'Hand']=palm
        for finger,spread in [('Thumb',53),('Index',14),('Middle',3),('Ring',-8),('Pinky',-22)]:
            k=side+'Hand'+finger
            joint=j[k+'1'][0]
            current=palm[0]@joint+palm[1]
            for i in [1,2,3]:
                bone=k+str(i)
                f,t,_=j[bone]
                direction=plane(sg*(hand+spread),(.20 if finger=='Thumb' else -.02)+.08*(i-1))
                transforms[bone],current=place(f,t,current,direction,outward,across)
    return transforms


def deform(v,j,w,pose):
    """Dual quaternion skinning with a progressive forearm twist.

    Rotating the entire forearm into the palm orientation distorts the
    elbow. Divide the forearm weights between the elbow and wrist frames.
    """
    # A few stock finger vertices also have tiny weights from the
    # opposite hand. Don't move a finger from the other arm.
    w=w.copy()
    for col,name in enumerate(j):
        if name.startswith(('LeftHand','RightHand')):
            w[v[:,0]*(1 if name.startswith('Left') else -1)<0,col]=0
    for side in ('Left','Right'):
        k=side+'ForeArm'
        b,c,_=j[k]
        amount=base.ramp(.03,.93,(v-b)@(c-b)/np.sum((c-b)**2))
        col=list(j).index(k)
        w=np.column_stack([w,w[:,col]*(1.-amount)])
        w[:,col]*=amount
    order=[*j,"LeftElbow","RightElbow"]
    rr,tt=map(np.stack,zip(*(pose[key] for key in order)))
    q=Rotation.from_matrix(rr).as_quat(canonical=True)
    if np.any((w.T@w>1.e-8)&(q@q.T<0)):
        raise ValueError("Align quaternion signs before blending")
    t=np.column_stack([np.array(tt),np.zeros(len(tt))])
    def mul(a,b):
        av,aw=a[:,:3],a[:,3:]
        bv,bw=b[:,:3],b[:,3:]
        return np.column_stack([aw*bv+bw*av+np.cross(av,bv),aw*bw-(av*bv).sum(1,keepdims=True)])
    wr=w@q
    m=np.linalg.norm(wr,axis=1,keepdims=True)
    if np.min(m)<1.e-6:
        raise ValueError("Missing or opposing bone weights")
    wd=(w@mul(t,q))/m
    rot=wr/m
    offset=mul(wd,rot*[-1,-1,-1,1])[:,:3]
    return Rotation.from_quat(rot).apply(v)+offset
