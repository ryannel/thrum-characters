"""Fit a common rigid pose to the paired dental arches in a sparse capture.

A front stretch supplies lateral correspondences along both cutting edges.
Changing individual crowns to imitate head roll would change the bite.
Keep the fitted lip origin fixed. The same transform is applied to the two
arches and both gingivae before fitting contacts and solving the jaw.
"""
import numpy as np
from scipy.optimize import least_squares


def apply(points,seat):
    if not seat:return points
    c,s=np.cos(seat['rollRad']),np.sin(seat['rollRad'])
    return points@np.array([[c,s,0.],[-s,c,0.],[0.,0.,1.]])+[0.,seat['liftMm'],0.]


def frame(record):
    """Estimate roll outside the changing oral aperture, without using lips."""
    points=np.asarray(record.get('landmarks',[]))
    if points.ndim!=2 or len(points)<455 or points.shape[1]<2:return
    # Compare both sides of the temporal cheek at several heights.
    vectors=points[[454,323,397],:2]-points[[234,93,172],:2]
    if not np.isfinite(vectors).all() or np.any(vectors[:,0]<=0.):return
    return float(np.median(vectors[:,1]/vectors[:,0]))


def residual(x,delta,pitch,noise):
    """Measure an offset and inclination across the anterior arch.

    Fit each row separately. Several adjacent columns describe one tooth.
    Require evidence on both sides of the centre and into both canines.
    The absolute elevation of the moving lower row is never transferred.
    """
    inside=abs(x)<2.5*pitch
    x,d=x[inside],delta[inside]
    if len(x)<20 or not np.isfinite(x+d).all() or np.any(np.diff(x)<.4):return
    for side in (-1,1):
        a=side*x
        if min(np.sum((a>0)&(a<pitch)),np.sum(a>pitch))<4:return
    def err(z):return z[0]+x*z[1]-d
    sol=least_squares(err,[np.median(d),0.],loss='soft_l1',f_scale=noise)
    if not sol.success:return
    shift,tilt=sol.x
    spread=np.median(abs(sol.fun))
    width=2.*min(abs(x.min()),abs(x.max()))
    if spread>noise or width<3.*pitch:return
    return dict(n=len(x),tilt=tilt,offset=shift,mad=spread,span=width)


def common(upper,lower,landmarks,pitch,noise,confidence):
    """Apply only the component independently supported by both rows.

    A rigid rotation must agree with the cheek line in neutral and in
    stretch. A vertical correction needs a consistent offset on both
    halves of the upper arch. Keep the prior inside registration error.
    """
    if not np.isfinite([pitch,noise,confidence]).all() or pitch<=0 or noise<=0 or not .62<=confidence<=1:return
    u=residual(*upper,pitch,noise)
    l=residual(*lower,pitch,noise)
    if not u or not l:return
    angle=0.
    if len(landmarks)>=2 and all(v is not None and np.isfinite(v) for v in landmarks):
        shared=np.array([u['tilt'],l['tilt'],*landmarks])
        span=min(u['span'],l['span'])
        # Both rows must independently resolve a tilt above two-end
        # uncertainty. Estimate its size from the consensus including
        # the two much wider cheek baselines. Do not count individual
        # input pixels as independent measurements.
        sign=np.sign(shared[0])
        incline=np.min(sign*shared)
        error=np.sqrt(2.)*noise/span
        if incline>error and np.ptp(shared)*span/2.<=2.*noise:
            # Retain the prior inside the common error interval. If one
            # slope is just resolvable the correction starts at zero.
            slope=sign*(incline-error)
            angle=np.arctan(slope)*confidence
    x,d=upper
    adjusted=d-x*np.tan(angle)
    changes=[np.median(adjusted[(s*x>0)&(s*x<pitch)]) for s in (-1,1)]
    # A single view cannot justify moving farther than a quarter of
    # an incisor. Large mismatches can indicate the wrong row.
    agreed=np.array([*changes,u['offset']])
    shift=0.
    if (np.max(abs(agreed))<=.25*pitch and np.ptp(agreed)<2.*noise
            and min(np.sign(agreed[-1])*agreed)>noise):
        estimate=np.median(agreed)
        shift=(estimate-np.copysign(noise,estimate))*confidence
    if not angle and not shift:return
    return dict(rollRad=round(float(angle),7),liftMm=round(float(shift),5),
                uncertaintyMm=round(float(noise),5),maxilla=u,mandible=l,
                cheekSlopes=landmarks,sources=['stretch','mouth-mask','front.points','stretch.points'])


def register(fit,teeth):
    """Compare both measured edges with the unmodified projected arcade."""
    from raster import raster
    from articulation import pose_weights
    record=fit.studies.get('stretch')
    if not record or record.get('prior'):return
    m=record['mouth']
    pair=m.get('pairedEnamel') or {}
    contacts=pair.get('centralPair')
    if not contacts or not pair.get('bands',{}).get('mandible'):return
    pitch=np.mean(np.diff(contacts['xMm']))
    error=record.get('alignmentMm')
    if error is None or not np.isfinite(error) or error<0:return
    macro=np.asarray(pair.get('macroYmm',[]))
    parent=np.asarray(pair.get('observedYmm',[]))
    if macro.shape!=(3,) or parent.shape!=(3,) or not np.isfinite(macro+parent).all():return
    # Same horizontal pitch as the independently confirmed edge columns.
    noise=max(.625,error,float(np.max(abs(parent-macro))))
    home=(fit.dental_origin-[0.,fit.eye_y,fit.eye_z])*100.
    p=(teeth.v-fit.dental_origin)*100.
    pose=pose_weights()['stretch']
    p+=100*sum(teeth.shapes[k]*a for k,a in pose.items() if k in teeth.shapes)
    lo=np.linalg.norm(teeth.shapes['jawOpen'][teeth.f[:,0]],axis=-1)>1.e-6
    rate=16
    size=80*rate
    q=p*[rate,-rate,1.]+[size/2,size/2,0.]
    rows=[]
    for lower,region in enumerate(('maxilla','mandible')):
        data=np.asarray(pair.get('edges',{}).get(region,[]))
        if data.ndim!=2 or data.shape[1]!=3 or not np.isfinite(data).all():return
        x=data[:,0]-home[0]
        y=data[:,1 if lower else 2]-home[1]
        cols=np.floor(x*rate+size/2).astype(int)
        if np.any((cols<0)|(cols>=size)):return
        hit=raster(q,teeth.f[lo==bool(lower)],size,size)[0][:,cols]>=0
        edge=hit.argmax(0) if lower else size-1-hit[::-1].argmax(0)
        valid=hit.any(0)
        rows.append((x[valid],(y-(size/2-edge-.5)/rate)[valid]))
    angles=[frame(fit.studies.get(k,{})) for k in ('neutral','stretch')]
    return common(*rows,angles,pitch,noise,pair.get('confidence',0.))
