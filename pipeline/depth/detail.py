"""Separate fast, unsupported changes of normal from gradients used for range.

Work in the camera frame on the untouched sample grid. The return value is
a slope prior, never a replacement for the normals used for display or scoring.
"""
import cv2
import numpy as np


def unit(a):
    mag=np.sqrt(np.einsum('ijk,ijk->ij',a,a))
    return a/np.maximum(mag,1.e-10)[...,None]


def decompose(normal, depth, valid, pitch, span, *, footprint=.006):
    """Estimate the repeatable part of the signal without labels.

    Short oscillations can represent a filament or registration noise. Retain
    steps which persist at a coarser scale and oscillations corroborated by
    independent range data. Unknown range, rims and missing normals are never
    filled here. The physical bandwidth is relative to the calibration span.
    """
    if pitch<=0 or span<=0 or footprint<=0:raise ValueError('Positive scale required')
    h,w=depth.shape
    if normal.shape!=(h,w,3) or valid.shape!=(h,w):raise ValueError('Different sample grids')
    valid=valid & np.isfinite(depth) & np.isfinite(normal).all(-1) & np.any(normal!=0,axis=2)
    s=max(.65,pitch*span*footprint)
    n=unit(np.where(valid[...,None],np.float32(normal),0.))
    z=np.where(valid,np.float32(depth),0.)
    def smooth(a,r=s):
        return cv2.GaussianBlur(a,(0,0),r,borderType=cv2.BORDER_REPLICATE)
    def dot(a,b):
        return np.einsum('ijk,ijk->ij',a,b)
    # A missing neighbour is not a change of slope.
    mass=smooth(np.float32(valid))
    mean=unit(smooth(n))
    wider=unit(smooth(n,2*s))
    residual=np.where(valid[...,None],n-mean,0.)
    energy=smooth(dot(residual,residual))
    persistent=smooth(np.where(valid,dot(mean-wider,mean-wider),0.))
    # Compare independently measured depth increments at the same frequency.
    # Work in pixel units, which keeps the calculation invariant to model units.
    def from_depth(r):
        v=smooth(z,r)/np.maximum(smooth(np.float32(valid),r),1.e-6)
        dx=cv2.Sobel(v,cv2.CV_32F,1,0,scale=-pitch/8)
        dy=cv2.Sobel(v,cv2.CV_32F,0,1,scale=pitch/8)
        return unit(np.stack((dx,dy,np.ones_like(v)),axis=-1))
    independent=np.where(valid[...,None],from_depth(.5)-from_depth(s),0.)
    agree=np.clip(2*smooth(dot(residual,independent))/
                  (energy+smooth(dot(independent,independent))+1.e-8),0.,1.)
    # Use a robust estimate of the local noise floor across the measured area.
    inside=valid & (mass>.995)
    if not inside.any():return normal.copy(),np.zeros_like(depth,dtype='f')
    floor=max(float(np.median(energy[inside]))*4.,(2./255.)**2)
    weight=energy/(energy+4*persistent+floor)
    weight*=weight*(1.-agree)
    weight=np.where(inside,weight,0.).astype('f')
    guide=unit(n-residual*weight[...,None])
    result=np.where((weight>0)[...,None],guide,normal)
    return result,weight

