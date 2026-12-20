"""Account for the area transferred across a first-hit boundary.

A smooth ray derivative keeps its current triangle. At an occlusion there is
also a change of visible area. Integrate the difference in robust range loss
on the strip that would switch sheets. No sample is relocated or rescaled.
"""
from dataclasses import replace
import numpy as np
from scipy import sparse
from .rays import face_geometry
from .envelope import projected
from .occlusion import transitions


def relative_weight(agree,oppose):
    """Regularised odds from independent viewing directions, neutral at a tie.

    These counts measure corroboration, not independent probabilities. Never
    erase opposed samples. The original observation and masks remain intact.
    """
    a,b = np.asarray(agree,float),np.asarray(oppose,float)
    if a.shape!=b.shape or a.ndim!=2 or not np.isfinite(a+b).all() or np.any(a<0) or np.any(b<0):
        raise ValueError('Invalid support counts')
    return (1.+a)/(1.+b)


def reweight(view,factor):
    """Scale the coupled range and relief terms, not the normal objective.

    The coupled operator uses weight times sqrt(range_confidence). Return
    the separate multiplier for the normal length, which enters squared.
    """
    if factor.shape!=view.valid.shape or not np.isfinite(factor).all() or np.any(factor<=0.):
        raise ValueError('Expected positive weights on the observation grid')
    scale = float(factor.max())
    confidence = (factor/scale)**2
    if view.range_confidence is not None:
        confidence *= view.range_confidence
    return replace(view,range_confidence=confidence,weight=view.weight*scale),1./np.sqrt(scale)


def transferred(view, depth, hit, y, x, axis, sign, delta, tolerance):
    """Energy saved if the foreground endpoint expands or contracts.

    The signed scan direction is out of the near sheet, toward the far
    sheet. Positive delta includes the next through the last switched
    pixel. Negative delta includes the current pixel. Never bridge a hole.
    """
    dy,dx = ((0,1),(1,0))[axis]
    a = depth[y,x]
    b = depth[y+dy*sign,x+dx*sign]
    near = delta>0
    offered = np.where(near,a,b).astype(float)
    term = np.zeros(len(y))
    intact = np.ones(len(y),bool)
    def cost(e):
        return tolerance**2*np.log1p((e/tolerance)**2)
    for step in range(np.max(abs(delta),initial=0)):
        i = np.flatnonzero(abs(delta)>step)
        offset = np.where(near[i],step+1,-step)*sign[i]
        p,q = y[i]+dy*offset,x[i]+dx*offset
        good = view.valid[p,q] & (hit[p,q]>=0)
        intact[i] &= good
        p,q,i = p[good],q[good],i[good]
        observed = view.z[p,q].astype(float)
        benefit = cost(depth[p,q]-observed)-cost(offered[i]-observed)
        if view.confidence is not None:
            benefit *= view.confidence[p,q]
        if view.range_confidence is not None:
            benefit *= np.sqrt(view.range_confidence[p,q])
        term[i] += benefit
    return np.maximum(term,0.)*intact


def rows(view,vertices,faces,maps,*,tolerance,reach,occluder=None,channel_weight=1.):
    """Linearised lateral rows with energy matched to the switched pixels.

    A sample at the near end describes the occluding sheet. For unit screen
    normal g and scan axis e, the target displacement is (g.e) times the
    scan distance. Horizontal and vertical strips split energy in proportion
    to (g.e)^2. This cancels the same factor from the squared target. Pixel
    area and squared metric scan distance cancel the camera's scale.
    """
    if min(tolerance,reach,channel_weight)<=0 or not np.isfinite([tolerance,reach,channel_weight]).all():
        raise ValueError('Expected positive tolerances and channel weight')
    h,b,z = view.render(vertices,faces)
    if occluder is not None:
        other,_,depth = view.render(*occluder)
        h = np.where((other>=0)&(depth>z),-1,h)
    cam = view.camera
    n = face_geometry(vertices,faces)[0]
    for y,x,axis,sign,delta,_ in transitions(view,h,z,reach):
        benefit = transferred(view,z,h,y,x,axis,sign,delta,tolerance)
        ids = h[y,x]
        normal = n[ids]
        screen = normal-(normal@cam.R[2])[:,None]*cam.R[2]
        length = np.linalg.norm(screen,axis=1)
        screen /= np.maximum(length[:,None],np.finfo(float).eps)
        toward = (screen@cam.R[axis])*sign*(1 if axis==0 else -1)
        good = (benefit>0.) & (toward>0.) & (delta!=0)
        if not good.any():
            continue
        v = faces[ids[good]]
        bar = b[y[good],x[good]].astype(float)
        a = np.column_stack((1.-bar.sum(1),bar))
        points = sparse.csr_matrix((a.ravel(),(np.arange(len(v)).repeat(3),v.ravel())),
                                   shape=(len(v),len(vertices)))
        J = projected(maps,screen[good],points)
        target = toward[good]*delta[good]/cam.scale
        strength = view.weight*channel_weight*benefit[good]/delta[good]**2
        yield J,target,strength
