"""Camera calibration from paired anchors, normal features and global support."""
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from .camera import Camera
from .section import Portrait,Section
from .paired import widths
from raster import sample
import cv2


def features(first,second,z,na,nb,ma,mb,span):
    """Mutual descriptors on camera normals in the same world frame."""
    def detect(n,m,axis):
        raw=np.uint8(np.clip(127.5+(n@axis)*127.5,0,255))
        detector=cv2.SIFT_create(nfeatures=6000,contrastThreshold=.01,edgeThreshold=14)
        mask=cv2.erode(np.uint8(m),np.ones((7,7),'uint8'))*255
        kp,desc=detector.detectAndCompute(raw,mask)
        if desc is None:return None,None
        idx=[i for i,k in enumerate(kp) if k.size>4]
        if len(idx)<2:return None,None
        k=np.array([(*kp[i].pt,kp[i].size,kp[i].angle) for i in idx])
        s=desc[idx]
        return k,np.sqrt(s/np.maximum(np.sum(s,axis=1,keepdims=True),1.e-6))

    results=[]
    # Only use a provisional range to cull implausibly distant matches.
    # No point on a candidate surface contributes to the calibration.
    for axis in first.R:
        a,d=detect(na,ma,first.R@axis)
        b,e=detect(nb,mb,second.R@axis)
        if a is None or b is None:continue
        uv=second.project(first.unproject(np.c_[a[:,:2],sample(z,a[:,:2])]))
        margin=second.scale*span
        allowed=(abs(uv[:,0,None]-b[:,0])<margin*.35)&(abs(uv[:,1,None]-b[:,1])<margin*.14)
        allowed&=(abs((a[:,3,None]-b[:,3]+180)%360-180)<48)
        allowed&=(abs(np.log(b[:,2]/a[:,2,None]/(second.scale/first.scale)))<.7)
        bf=cv2.BFMatcher()
        forward=bf.knnMatch(d,e,k=2,mask=np.uint8(allowed))
        back=bf.knnMatch(e,d,k=2,mask=np.uint8(allowed.T))
        for i,pair in enumerate(forward):
            if len(pair)!=2:continue
            u,v=pair
            j=u.trainIdx
            if len(back[j])!=2:continue
            q,r=back[j]
            if q.trainIdx!=i:continue
            score=u.distance/max(.001,min(v.distance,r.distance))
            if score<.8 and u.distance<.55:
                results.append([*a[i,:2],*b[j,:2],score,u.distance])
    return np.array(sorted(results)).reshape(-1,6)


def support(mask):
    curves,_=cv2.findContours(np.uint8(mask),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    return cv2.convexHull(np.vstack(curves)).reshape(-1,2).astype(float)


def axes(deg,sign):
    t=np.deg2rad(deg)
    return np.array([[sign*np.cos(t),-np.sin(t)],[sign*np.sin(t),np.cos(t)]])


def calibrate(first,base,points,pixels,anchor_depth,ma,mb,matches,span,*,model='perspective'):
    """One lens for the whole portrait. Derive orientation, scale and mounting.

    Repeated pairs constrain yaw. Their ranges set a translation gauge.
    The minimum common section height fixes transverse translation. Estimate
    the remaining parameters from correspondences in both images.
    """
    side=np.sign(base.R[2]@first.R[0])
    seed,pair=widths(first,points,pixels,anchor_depth,side)
    size=ma.shape[::-1]
    center=(np.array(size)-1.)*.5
    aa=points.reshape(-1,2)
    bb=pixels.reshape(-1,2)
    A,B=support(ma),support(mb)
    da=points[:,1]-points[:,0]
    db=pixels[:,1]-pixels[:,0]
    depth=anchor_depth-first.offset[2]

    def optics(p):
        alpha,beta,ratio=p[:3]
        k=(p[3]/span) if len(p)>3 else 0.
        f=Portrait(first.R,first.scale,first.offset,center,k)
        ax=axes(alpha,side)
        bx=axes(beta,side)
        stretch=1-k*depth.mean(1)
        cosine=np.median((db@bx[:,0])/(da@ax[:,0])/stretch)/ratio
        theta=np.arccos(np.clip(cosine,1.e-4,.9999))
        r=Rotation.from_euler('ZYZ',np.deg2rad([-beta,-side*np.rad2deg(theta),alpha])).as_matrix()@f.R
        scale=ratio*f.scale
        v=f.unproject(np.dstack((points,anchor_depth)))
        xy=(v-f.origin)@r[:2].T*[scale,-scale]
        du=np.median(((pixels-xy)@bx[:,0]).mean(1))
        # Equate the highest section tangent in both views. Since each
        # sensor expression is linear-fractional the extreme is on its hull.
        a=(A-center)@ax
        b=B@bx
        g=k/(f.scale*np.sin(theta))
        top=np.min(a[:,1]/(1.+a[:,0]*g*np.cos(theta)))
        dv=np.min(b[:,1]-top*(ratio+(b[:,0]-du)*g))
        off=bx@np.array([du,dv])-(r[:2]@f.origin)*[scale,-scale]
        z=base.offset[2]+(base.R[2]-r[2])@[0,0,-span]
        camera=Camera(r,scale,np.r_[off,z])
        return Section(f,camera),np.rad2deg(theta)*side

    def residual(p,x,y):
        q,_=optics(p)
        return (q.position(x,0)[1]-q.position(y,1)[1])*q.c.scale

    def constraints(p,x,y):
        e=residual(p,x,y)
        if 'full' not in model:return e
        q,_=optics(p)
        posA,posB=q.position(A,0)[1],q.position(B,1)[1]
        return np.r_[e,5.*(np.max(posA)-np.max(posB))*q.c.scale]

    # Keep whole blocks of the image out of the calibration. The split
    # never depends on residuals or on a candidate.
    block=np.floor(matches[:,:2]/(span*first.scale*.09)).astype(int)
    withheld=(block[:,0]+3*block[:,1])%4==0
    use=~withheld
    a=np.vstack([aa,matches[use,:2]])
    b=np.vstack([bb,matches[use,2:4]])
    start=np.r_[pair['roll'],seed.scale/first.scale]
    lo=np.r_[start[:2]-20.,start[2]*.9]
    hi=np.r_[start[:2]+20.,start[2]*1.1]
    if 'perspective' in model and use.sum()>=len(aa):
        start=np.r_[start,.02]
        lo=np.r_[lo,0.]
        hi=np.r_[hi,.12]
    noise=max(1.,seed.scale*span*.006)
    solve=least_squares(constraints,start,bounds=(lo,hi),args=(a,b),loss='soft_l1',f_scale=noise)
    if not solve.success:raise ValueError('Camera fit did not converge')
    q,yaw=optics(solve.x)
    validation=residual(solve.x,matches[withheld,:2],matches[withheld,2:4])
    return q,dict(yaw=yaw,roll=solve.x[:2],ratio=solve.x[2],inverse=q.k,
                  first=q.f.record(),second=q.c.record(),anchors=residual(solve.x,aa,bb),
                  matches=matches,withheld=withheld,validation=validation,
                  train=solve.fun,noise=noise)

