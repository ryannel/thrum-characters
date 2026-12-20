import numpy as np
import cv2
from base import unit,normals
from raster import raster,interp

def locate(v,t,normal,cam,project):
    sign = np.sign(cam[4])
    h,w = normal.shape[:2]
    vn = normals(v,t)
    pos = project(v,cam)
    q,b,_ = raster(pos,t,w,h)
    ok = q>=0
    predicted = np.zeros_like(normal,dtype='f')
    predicted[ok] = unit(interp(vn,t,q[ok],b[ok]))[:,[2,1,0]]*[-sign,1,-sign]
    # Chart the protruding ear on this side of the cranium.
    ids = (v[:,0]*sign>np.max(v[:,0]*sign)*.87)&(v[:,1]<12)&(v[:,2]<-50)
    origin = np.median(v[ids],axis=0)
    x,y = np.rint(np.median(pos[ids,:2],axis=0)).astype(int)
    px = cam[2]
    def high(im):
        return cv2.GaussianBlur(im,(0,0),px)-cv2.GaussianBlur(im,(0,0),6*px)
    a,d = round(20*px),round(32*px)
    r,s = round(28*px),round(18*px)
    pred = high(predicted)[y-d:y+d,x-a:x+a]
    measured = high(normal.astype('f')/127.5-1)[y-d-s:y+d+s,x-a-r:x+a+r]
    scores = cv2.matchTemplate(measured,pred,cv2.TM_CCORR_NORMED)
    j,i = np.unravel_index(scores.argmax(),scores.shape)
    return origin, np.array([0,(s-j)/px,sign*(i-r)/px]),float(scores[j,i]),float(scores[s,r])


def register(v,t,views,cams,project,report):
    from base import ramp
    from head import cross
    candidates = [locate(v,t,views[k][4],cams[k],project) for k in (2,6)]
    offsets = np.array([c[1] for c in candidates])
    report['earRegistration'] = dict(matches=[dict(offsetMm=shift.tolist(),score=score,priorScore=prior)
                                             for _,shift,score,prior in candidates],applied=False)
    # A spurious peak from a single ambiguous ear must not move either side.
    if (np.linalg.norm(offsets[0]-offsets[1])>9 or
            any(score<.2 or score<prior+.08 for _,_,score,prior in candidates)):
        return v
    delta = np.zeros_like(v)
    for origin,shift,score,prior in candidates:
        dist = np.linalg.norm((v-origin)*[1.2,.72,1.],axis=1)
        delta += ramp(78,23,dist)[:,None]*shift
    base = cross(v,t)
    p = v+delta
    ratio = (cross(p,t)*base).sum(1)/np.maximum((base*base).sum(1),1e-16)
    if ratio.min()<.3:
        return v
    report['earRegistration'].update(applied=True,minOrientedAreaRatio=float(ratio.min()))
    return p
