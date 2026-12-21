"""Screen a proposed angle from bilateral spans and projected direction.

Use the front alone for scale. This is a different estimator on the same
predicted joints, not another sensor. No requested angle enters the fit.
"""
import numpy as np


def bilateral(front, observed):
    a,b=(np.asarray(v,dtype=float)[:,:2] for v in (front,observed))
    if a.shape!=(63,2) or b.shape!=a.shape or not np.isfinite([a,b]).all():
        raise ValueError("Check pose convention")
    # Shoulder to ankle gives the vertical foreshortening. Assuming equal
    # depth for each joint pair makes the unknown scale drop out.
    def height(v):
        return (v[13:15,1]-v[5:7,1]).mean()
    if min(height(a),height(b))<=0:
        raise ValueError("Use upright cameras")
    scale=height(b)/height(a)
    m,n=np.array([(5,6),(7,8),(62,41)]).T
    width=a[m,0]-a[n,0]
    if (np.abs(width)<.05*height(a)).any():
        raise ValueError("Horizontal baseline too small")
    # X = cos(yaw)/cos(pitch), Y = sin(yaw)*tan(pitch)
    ratios=(b[m]-b[n])/(width*scale)[:,None]
    ratios[:,1]-=(a[m,1]-a[n,1])/width
    x,y=np.median(ratios,axis=0)
    nose=(b[0,0]-b[3:5,0].mean())/height(b)
    feet=(b[[15,18],0].mean()-b[13:15,0].mean())/height(b)
    signs=[np.sign(value) for value in (nose,feet) if abs(value)>.015]
    counts=dict(nose=round(float(nose),4),feet=round(float(feet),4),
                spread=round(float(np.max(np.linalg.norm(ratios-[x,y],axis=1))),4))
    if not signs or len(set(signs))!=1:
        return dict(counts,yaw=None,pitch=None,status="In line" if not signs else "Head and feet differ")
    # Solve y²(1-u) = u(1-x²+x²u), u=sin²(pitch). The positive
    # root can be evaluated stably for profiles where x tends to zero.
    k=1-x*x+y*y
    root=np.sqrt(k*k+4*x*x*y*y)
    u=(2*y*y/max(1e-12,root+k) if k>=0 else (root-k)/(2*x*x))
    yaw=-signs[0]*np.arccos(np.clip(x*np.sqrt(max(0,1-u)),-1.,1.))
    if abs(np.sin(yaw))<.2:
        return dict(counts,yaw=None,pitch=None,status="Elevation ambiguous")
    pitch=np.arctan(y/np.sin(yaw))
    return dict(counts,yaw=round(float(np.degrees(yaw)),1),pitch=round(float(np.degrees(pitch)),1),
                status="Check limb pose" if counts["spread"]>.15 else "Measured")


def assess(frame, front):
    result=bilateral(front["joints"],frame["joints"])
    yaw,pitch=frame["camera"]["target"]
    if result["yaw"] is not None:
        error=abs((result["yaw"]-yaw+180)%360-180)
        if error>90:
            result["status"]="Wrong direction"
        elif error>8 or abs(result["pitch"]-pitch)>8:
            result["status"]="Off target"
    return result


def rotation_check(front, observation):
    """Detect a profile head above a frontal torso, or its converse.

    Compare fractional spans in a single photo using the same front for
    scale. A rigid turn reduces all lateral baselines in the same proportion.
    Occlusion can fool the detector, so this is a reason to inspect the shot.
    """
    def spans(points):
        p = np.asarray(points,dtype=float)
        if p.shape!=(63,3) or not np.isfinite(p).all():
            raise ValueError("Check pose convention")
        return p[[1,3,5,7,62],0]-p[[2,4,6,8,41],0]
    reference = spans(front)
    if (np.abs(reference)<1e-6).any():
        raise ValueError("Need a frontal landmark baseline")
    ratios = spans(observation)/reference
    head = float(np.mean(ratios[:2]))
    body = float(np.median(ratios[2:]))
    result = ("Head only" if abs(head)<.45 and abs(body)>.75 else
              "Body only" if abs(body)<.45 and abs(head)>.75 else
              "Check rotation" if abs(head-body)>.3 else "Consistent spans")
    return dict(head=round(head,3),body=round(body,3),status=result)


def range_axes(pointmap,pose):
    """Estimate tilt from visible 3D surface points, independent of the target.

    At extreme profile the wrists can occupy the same image location. A
    predicted point on a nearer arm also cannot stand for an occluded joint.
    No azimuth is reported if the separation is implausible.
    """
    h,w,_=pointmap.shape
    xy=np.rint(pose[:,:2]*[w,h]).astype(int)
    if xy.shape!=(63,2):
        raise ValueError("Check pose convention")
    points={}
    for k in (5,6,13,14,62,41):
        x,y=xy[k]
        if not (2<=x<w-2 and 2<=y<h-2):
            return None
        samples=pointmap[y-2:y+3,x-2:x+3].reshape(-1,3)
        valid=samples[np.isfinite(samples).all(1)&(samples[:,2]>0)]
        if len(valid)<13:
            return None
        points[k]=np.median(valid,axis=0)*[1,-1,-1]
    up=(points[5]+points[6]-points[13]-points[14])*.5
    length=np.linalg.norm(up)
    if length<.1 or up[1]<=0 or abs(up[0])>.2*length:
        return None
    pitch=np.arctan2(up[2],up[1])
    dx,dy,dz=points[62]-points[41]
    span=np.linalg.norm([dx,dy,dz])/length
    yaw=np.arctan2(dz*np.cos(pitch)-dy*np.sin(pitch),dx)
    return dict(pitch=round(float(np.degrees(pitch)),1),
                yaw=round(float(np.degrees(yaw)),1) if .35<span<.85 else None,
                wristSpan=round(float(span),4))
