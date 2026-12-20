"""Low frequency profile fit. Symmetric camera calibration, no mirrored textures."""
import numpy as np
import cv2
from scipy.spatial.distance import cdist
from base import ramp
from raster import raster, sample, interp
from multifit import signed

def profiles(v,t,views,project,report):
    tip = v[v[:,2].argmax()]
    top = v[:,1].max()
    cams, fields = {},{}
    for k,side in ((2,-1),(6,1)):
        mask = views[k][1]
        y,x = np.where(mask)
        band = (y>y.min()+.35*np.ptp(y))&(y<y.min()+.65*np.ptp(y))
        nose = (x[band]*side).max()
        level = np.median(y[band&(side*x>=nose-2)])
        px = (level-y.min())/(top-tip[1])
        cams[k] = np.array([side*(nose-px*(tip[2]+75)),y.min()+px*top,px,px,side*90.,0.])
        dist = cv2.GaussianBlur(signed(mask.astype('uint8')),(0,0),2)
        fields[k] = np.dstack((dist,*np.gradient(dist)[::-1]))

    def outline(p,k):
        cam = cams[k]
        field = fields[k]
        h,w = field.shape[:2]
        hit,bar,_ = raster(project(p,cam),t,w,h)
        mask = (hit>=0).astype('uint8')
        j,i = np.where(mask-cv2.erode(mask,None))
        curve = interp(p,t,hit[j,i],bar[j,i])
        keep = (curve[:,1]>-101)&(j>1)&(i>1)&(i<w-2)
        err,dx,dy = sample(field,np.c_[i,j][keep]).T
        return curve[keep],(1-err)/cam[2],dx*np.sign(cam[4]),-dy

    # A common sagittal deformation smooth enough to preserve internal ear
    # structure. Only adjust height near the dome, keeping eye/lip heights fixed.
    centres = np.mgrid[-120:121:24,-192:49:24].reshape(2,-1).T
    def basis(p):
        y,z = p[:,1:].T
        # Continue the last observed cross-section down the open neck band.
        # Tapering its translation back to zero creates a kink at the nape.
        yz = np.c_[np.maximum(y,-95.),z]
        B = np.exp(-cdist(yz,centres,'sqeuclidean')/(2*27**2))
        B /= B.sum(1)[:,None]
        return B, B*ramp(18,86,y)[:,None]

    def error(p):
        return float(np.mean([np.mean(abs(outline(p,k)[1])) for k in cams]))
    p = v.copy()
    B,C = basis(v)
    weights = np.zeros(2*len(centres))
    for _ in range(5):
        A,b = [],[]
        for k in cams:
            line,err,dx,dy = outline(p,k)
            U,V = basis(line)
            A.append(np.c_[U*dx[:,None],V*dy[:,None]])
            b.append(err)
        A = np.vstack(A)
        b = np.concatenate(b)
        weights += .75*np.linalg.solve(A.T@A+np.eye(len(weights))*.8,A.T@b-.8*weights)
        p[:,2] = v[:,2]+B@weights[:len(centres)]
        p[:,1] = v[:,1]+C@weights[len(centres):]
    report['profile'] = dict(beforeMm=error(v),afterMm=error(p),lengthMm=float(np.ptp(p[:,2])))
    print(report['profile'],flush=True)
    if error(p)>=error(v):
        raise ValueError('Profile fit failed')
    return p,cams
