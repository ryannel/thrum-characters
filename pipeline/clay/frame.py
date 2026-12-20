"""Infer a frontal camera's roll without erasing facial asymmetry.

The optical midpoint is fixed. Two independent residuals describe the same
axis in an approximately frontal portrait. Midpoints lie along the vertical
axis, and each left/right chord is perpendicular to it. Do not straighten
the mouth from its own landmarks. Its independent residual is a veto.
"""
import numpy as np
from .anchors import coordinates

ORBIT = ((33,263),(133,362),(468,473))
TEMPLE = ((127,356),(234,454),(93,323))
MANDIBLE = ((58,288),(172,397),(149,378))
RESERVED = ((98,327),(61,291),(78,308))


def basis(deg):
    a=np.deg2rad(deg)
    c,s=np.cos(a),np.sin(a)
    return np.array([[c,-s],[s,c]])


def system(p,pairs):
    a,b=p[np.asarray(pairs)].transpose(1,0,2)
    mid=(a+b)*.5
    half=(b-a)*.5
    # Multiply by (cos,sin) to obtain the midline offset and height residual.
    return np.vstack([mid,np.c_[half[:,1],-half[:,0]]])


def infer(points):
    p,_,_=coordinates(points,1.)
    groups=[system(p,k) for k in (ORBIT,TEMPLE,MANDIBLE)]
    hold=system(p,RESERVED)
    def angle(rows):
        if not np.isfinite(rows).all() or np.linalg.matrix_rank(rows)<1:
            raise ValueError('Insufficient bilateral samples')
        _,vectors=np.linalg.eigh(rows.T@rows)
        a,b=vectors[:,0]
        return float(np.degrees(np.arctan2(b,a)+np.pi/2)%180-90)
    def error(rows,deg):
        return float(np.sqrt(np.mean((rows@basis(deg)[:,0])**2)))
    combined=np.vstack(groups)
    predicted=angle(combined)
    folds=[angle(np.vstack(groups[:i]+groups[i+1:])) for i in range(len(groups))]
    measured=[error(hold,r) for r in [predicted,*folds]]
    stable=all(r*predicted>0 for r in folds)
    # Nominal front wins all ties. At a quarter turn the left/right
    # assignment itself becomes ill-posed.
    use=abs(predicted)<45 and stable and max(measured)<error(hold,0.)
    return dict(rollDeg=predicted if use else 0.,estimateDeg=predicted,
                leaveRegionOutDeg=folds,heldPupilSpans=dict(unlevelled=error(hold,0.),
                candidate=measured[0],worstOmission=max(measured)),accepted=bool(use))


def leveled(points,roll):
    if not roll:
        return points
    midpoint=points[[468,473]].mean(0)
    return ((points-midpoint)*[1,-1]@basis(roll))*[1,-1]+midpoint


def reframe(camera,roll):
    """Convert a pose relative to the photographed front into rig coordinates."""
    if not roll:
        return list(camera)
    from scipy.spatial.transform import Rotation
    az,el,tilt=camera
    side=Rotation.from_euler('ZXY',[tilt,el,-az],degrees=True)
    z,x,y=(side*Rotation.from_euler('Z',roll,degrees=True)).as_euler('ZXY',degrees=True)
    return [-float(y),float(x),float(z)]
