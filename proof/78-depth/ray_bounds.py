"""Directional occlusion test with uncertainty on BOTH input maps.

Positive Z points towards each camera. Use the closest measured point over
an overestimate of every pixel touched by the whole range interval. This is
a bound for a resolved depth field, not a proof about subpixel spikes. No
candidate, confidence, warp or region mask enters the interval calculation.
"""
import cv2
import numpy as np
from depth.peers import change_of_frame


def transform(source,target,tolerance):
    if not np.isfinite(tolerance) or tolerance<=0:
        raise ValueError('Need a positive metric tolerance')
    M,b = change_of_frame(source.camera,target.camera)
    # From the rounded centre to the unrounded centre is <= .5 pixel.
    # From any projection to either bracketing pixel centre is <= 1.
    radius = np.ceil(tolerance*np.abs(M[2,:2])+1.5).astype(int)
    return M,b,radius


def bound(source,target,tolerance,rows=128):
    """Minimum excess over any possible peer occluder. NaN means unknown."""
    M,b,(rx,ry) = transform(source,target,tolerance)
    out = np.full(source.z.shape,np.nan)
    h,w = target.valid.shape
    if 2*rx>=w or 2*ry>=h:
        return out
    # Every reference depth is a native finite value on its original domain.
    # An invalid neighbour or a cropped projection voids the whole inference.
    kernel = np.ones((2*ry+1,2*rx+1),np.uint8)
    z = np.where(target.valid,target.z.astype(float),np.inf)
    near = cv2.dilate(z,kernel,borderType=cv2.BORDER_CONSTANT,borderValue=float('inf'))
    for start in range(0,len(source.z),rows):
        y,x = np.where(source.valid[start:start+rows])
        y += start
        u,v,q = (x*a+y*c+source.z[y,x]*d+offset
                 for (a,c,d),offset in zip(M.T,b,strict=True))
        i,j = np.rint(v).astype(int),np.rint(u).astype(int)
        ok = (i>=ry)&(j>=rx)&(i<h-ry)&(j<w-rx)
        maximum = near[i[ok],j[ok]]
        gap = q[ok]-tolerance*(abs(M[2,2])+1)-maximum
        out[y[ok],x[ok]] = np.where(np.isfinite(maximum),gap,np.nan)
    return out


def witness(source,target,tolerance,x,y):
    """Supply enough numbers to repeat one inequality without a 3D solver."""
    M,b,(rx,ry) = transform(source,target,tolerance)
    z = float(source.z[y,x])
    a = np.array([x,y,z])
    projected = a@M+b
    endpoints = projected[None,:]+np.array([[-tolerance],[tolerance]])*M[None,2]
    h,w = target.z.shape
    j,i = np.rint(projected[:2]).astype(int)
    if not source.valid[y,x] or i<ry or j<rx or i+ry>=h or j+rx>=w:
        raise ValueError('Cropped or missing')
    area = np.s_[i-ry:i+ry+1,j-rx:j+rx+1]
    if not target.valid[area].all():
        raise ValueError('Missing depth')
    assert np.allclose(target.camera.project(source.camera.unproject(a)),projected)
    region = target.z[area]
    r,c = np.unravel_index(region.argmax(),region.shape)
    maximum = float(region[r,c])
    lower = float(endpoints[:,2].min())
    return dict(pixel=[x,y],z=z,projected=projected,endpoints=endpoints,
                peerRectInclusive=[j-rx,i-ry,j+rx,i+ry],
                peakPixel=[j-rx+c,i-ry+r],peakZ=maximum,
                lowestProjectionMm=lower,highestOccluderMm=maximum+tolerance,
                gapMm=lower-maximum-tolerance)


def allocate(source,target,tolerance,excess,rendered,peer):
    """Trace each challenge to the actual rays of a particular export.

    A sample that fits the source can expose an inconsistency on a neighbouring
    peer ray. Keep any missed hit, source range violation, peer violation and
    joint agreement distinguishable. Only the latter tests the subpixel caveat.
    """
    codes = np.zeros_like(source.valid,dtype='uint8')
    challenged = excess>0
    hit = challenged&np.isfinite(rendered)
    within = hit&(abs(rendered-source.z)<=tolerance)
    codes[challenged] = 1
    codes[hit] = 2
    y,x = np.where(within)
    M,b,_ = transform(source,target,tolerance)
    uv = np.c_[x,y,rendered[y,x]]@M[:,:2]+b[:2]
    j,i = np.floor(uv).astype(int).T
    assert (i>=0).all() and (j>=0).all() and (i+1<len(peer)).all() and (j+1<peer.shape[1]).all()
    ok = np.ones(len(x),bool)
    missing = np.zeros(len(x),bool)
    for dx,dy in ((0,0),(1,0),(0,1),(1,1)):
        site = (i+dy,j+dx)
        assert target.valid[site].all()
        present = np.isfinite(peer[site])
        missing |= ~present
        ok &= present&(abs(peer[site]-target.z[site])<=tolerance)
    codes[y,x] = np.where(missing,3,np.where(ok,5,4))
    return codes


OUTCOMES = ('sourceMiss','sourceError','peerMiss','peerError','bothFit')


def counts(codes):
    return dict(zip(OUTCOMES,np.bincount(codes.ravel(),minlength=6)[1:],strict=True))
