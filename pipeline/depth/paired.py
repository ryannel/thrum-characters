"""Relative level-view registration from symmetric landmark pairs.

Inputs are grouped as horizontal pairs. Each horizontal comparison cancels
the unknown mean depth of that pair. A level turn preserves distances along
the vertical axis after roll removal. Absolute horizontal translation still
requires a depth gauge, supplied separately at the paired sites.
"""
import numpy as np
from scipy.spatial.transform import Rotation
from .camera import Camera


def widths(first,points,pixels,anchor_depth,side):
    a,b=np.asarray(points,float),np.asarray(pixels,float)
    if a.ndim!=3 or a.shape[1:]!=(2,2) or a.shape!=b.shape or len(a)<3 or side not in (-1,1):
        raise ValueError('Expected corresponding pairs in camera order and a turn direction')
    depth=np.asarray(anchor_depth,float)
    if depth.shape!=a.shape[:2] or not all(np.isfinite(q).all() for q in (a,b,depth)):
        raise ValueError('Expected finite points and gauge samples')

    def describe(q):
        d=q[:,1]-q[:,0]
        if np.any(d[:,0]<=0):
            raise ValueError('Ambiguous pair order')
        angle=np.median(np.arctan2(d[:,1],d[:,0]))
        axis=np.array([np.cos(angle),np.sin(angle)])
        return angle,d@axis,q.mean(1)@[-axis[1],axis[0]]

    alpha,da,ya=describe(a)
    beta,db,yb=describe(b)
    # Use long vertical baselines. Do not divide by tiny eye-to-eye height differences.
    lengths=ya[:,None]-ya
    keep=lengths>.5*np.ptp(ya)
    if not keep.any():
        raise ValueError('Height is unobservable')
    ratio=np.median((yb[:,None]-yb)[keep]/lengths[keep])
    cosine=np.median(db/da)/ratio
    if not 0<cosine<1:
        raise ValueError('No foreshortening for this turn')
    theta=side*np.arccos(cosine)
    R=Rotation.from_euler('ZYZ',[-beta,-theta,alpha]).as_matrix()@first.R
    pitch=first.scale*ratio
    v=first.unproject(np.dstack((a,depth)))
    predicted=(v@R.T)[...,:2]*[pitch,-pitch]
    xy=np.median((b-predicted).mean(1),axis=0)
    return Camera(R,pitch,np.r_[xy,0.]),dict(yaw=float(np.degrees(theta)),
        roll=np.degrees([alpha,beta]),pitch=pitch,widths=da/first.scale,
        projected=db/pitch,pairCosines=db/da/ratio)



def correct(first,second,z,mask,xy,target,controls,length):
    """Estimate a smooth range correction using only stereo parallax.
    The original grid stays fixed. Existing profile contacts act as
    zero-motion observations. Isolated disparities have bounded influence.
    """
    import cv2
    from scipy.spatial.distance import cdist
    from raster import sample
    xy=np.asarray(xy,float)
    world=first.unproject(np.c_[xy,sample(z,xy)])
    parallax=(second.R@first.R[2])[:2]*[1,-1]
    strength=np.linalg.norm(parallax)
    if strength<1.e-5:
        raise ValueError('Stereo baseline vanishes')
    delta=(target-second.project(world)[:,:2])/second.scale
    dz=delta@parallax/strength**2
    orth=np.linalg.norm(delta-dz[:,None]*parallax,axis=1)
    sites=np.vstack([xy,controls])
    rhs=np.r_[dz,np.zeros(len(controls))]
    weight=strength**2/(1.+(orth/(.12*length))**2+(dz/length)**2)
    confidence=np.r_[weight,np.full(len(controls),4.)]
    def kernel(q):
        return np.exp(-cdist(q,sites,'sqeuclidean')/(2.*(length*first.scale)**2))
    alpha=np.linalg.solve(kernel(sites)+np.diag(.06/confidence),rhs)
    h,w=z.shape
    m,n=np.maximum(3,np.ceil(np.array(z.shape)*6/(length*first.scale)).astype(int))
    y,x=np.mgrid[:m,:n]
    q=np.c_[x.ravel()+.5,y.ravel()+.5]*[w/n,h/m]-.5
    change=cv2.resize((kernel(q)@alpha).reshape(m,n),(w,h),interpolation=cv2.INTER_CUBIC)
    result=z.copy()
    result[mask]+=change[mask]
    return result,dict(requested=dz,crossRay=orth,applied=sample(change,xy),weight=weight,
                       profileShift=sample(change,controls) if len(controls) else [])


def supported_turn(first,points,pixels,anchor_depth,side,mask,other_mask):
    """Refine the epipolar direction using a shared, uncropped silhouette support.

    For a rigid turn the component along the common axis is independent
    of both depths. Its minimum (or maximum) must also agree in the two
    silhouettes. Use only a boundary that is clear of the sensor edge.
    The rotation about the common axis still comes from paired widths.
    """
    import cv2
    from scipy.optimize import least_squares
    seed,stats=widths(first,points,pixels,anchor_depth,side)
    xy,uv=(np.asarray(q,float) for q in (points,pixels))

    def hull(mask):
        curves,_=cv2.findContours(np.uint8(mask),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        return cv2.convexHull(np.vstack(curves)).reshape(-1,2).astype(float)

    def axis(t):
        return np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])

    def extremes(q,t):
        v=q@axis(t)[:,1]
        return np.array([v.min(),v.max()])

    alpha,beta=np.deg2rad(stats['roll'])
    a,b=hull(mask),hull(other_mask)

    def clear(q,t,m):
        v=q@axis(t)[:,1]
        border=np.any((q<=1)|(q>=np.array(m.shape[::-1])-2),axis=1)
        if not border.any():
            return np.ones(2,bool)
        return np.min(abs(extremes(q,t)[:,None]-v[border]),axis=1)>2

    use=clear(a,alpha,mask)&clear(b,beta,other_mask)
    if not use.any():
        return seed,dict(stats,support=[])
    start=np.array([alpha,beta,seed.scale/first.scale])

    def prediction(p):
        t,r,k=p
        offset=extremes(b,r)[use]-extremes(a,t)[use]*k
        delta=k*(xy@axis(t)[:,1])-uv@axis(r)[:,1]+np.mean(offset)
        return delta,offset

    def residual(p):
        delta,offset=prediction(p)
        return np.r_[delta.ravel(),offset-np.mean(offset)]

    # Estimate noise from residuals after removing the uncertain offset.
    err=prediction(start)[0]
    noise=max(1.,np.median(np.abs(err-np.median(err))))
    fit=least_squares(residual,start,loss='soft_l1',f_scale=noise,
                      bounds=([-np.pi/2,-np.pi/2,0],[np.pi/2,np.pi/2,np.inf]))
    alpha,beta,ratio=fit.x
    da,db=(np.diff(q,axis=1)[:,0]@axis(t)[:,0] for q,t in ((xy,alpha),(uv,beta)))
    cosine=np.median(db/da)/ratio
    if not fit.success or not 0<cosine<1 or np.any(da<=0) or np.any(db<=0):
        raise ValueError('Inconsistent epipolar directions')
    theta=side*np.arccos(cosine)
    R=Rotation.from_euler('ZYZ',[-beta,-theta,alpha]).as_matrix()@first.R
    scale=first.scale*ratio
    v=first.unproject(np.dstack((xy,anchor_depth)))
    free=(uv-(v@R.T)[...,:2]*[scale,-scale])@axis(beta)[:,0]
    delta,offset=prediction(fit.x)
    vertical=np.mean(offset)+ratio*(first.offset[:2]@axis(alpha)[:,1])
    trans=axis(beta)@np.array([np.median(free.mean(1)),vertical])
    cam=Camera(R,scale,np.r_[trans,0.])
    return cam,dict(yaw=float(np.degrees(theta)),roll=np.degrees([alpha,beta]),
                    pitch=scale,widths=da/first.scale,projected=db/scale,pairCosines=db/da/ratio,
                    support=np.flatnonzero(use),before=err,across=delta,supportOffsets=offset,
                    noisePx=noise,seed=seed.record())

