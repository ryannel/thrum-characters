"""Paired native, local and broad errors. Report difficult signals separately, keep all rays."""
import cv2
from front import OUT
from run_pair import Pair,CACHE,read,unpack,save,np,sys
from inspect_pair import render
from depth.inspection import stats,angle
from depth.palette import reliable
from scan import directory
from align import FIT,CHECK
from raster import sample


def blur(n,w,r):
    m=cv2.GaussianBlur(np.float32(w),(0,0),r)
    return cv2.GaussianBlur(np.where(w[...,None],n,0),(0,0),r)/np.maximum(m[...,None],1.e-6)


def measure(p,tag):
    from regions import cameras
    cameras(p,tag)
    q,t,n=unpack(read(CACHE/(tag+'-card.json')))
    h,z,pred,geometry=render(p.c,p.f,(p.w,p.h),q,t,n,geom=True)
    mask=p.domain&(h>=0)
    target=p.normalb
    good=mask & np.load(p.s.native/'left45.npz')['normalValid']
    data={'sheet':p.s.raw['inputs']['sheet'],'mesh':read(CACHE/(tag+'-card.json'))['key'],'frequencies':{},'outliers':{}}
    for key,cam in [('front',p.f),('left45',p.c)]:
        raw=np.load(directory(p.s)/(key+'-decoded.npz'))['raw']
        v=np.load(p.s.native/(key+'.npz'))['valid']
        far=cv2.distanceTransform(np.uint8(v),cv2.DIST_L2,5)
        r=far[v&~reliable(raw,v)]
        data['outliers'][key]=dict(count=len(r),distance=stats(r),withinPixel=int((r<=1.5).sum()))
        print(key,'outliers',len(r),'distance from invalid',np.percentile(r,[0,50,95,100]) if len(r) else '-')
    zv=np.load(directory(p.s)/(p.key+'-decoded.npz'))['raw']
    # Delta in the rendered front is deliberately measured before silhouette additions.
    front=p.f.project(p.f.unproject(q[:len(p.original)]))
    img=np.zeros_like(p.mask,'f');img[p.y,p.x]=front[:,2]
    control={}
    for group,ids in {**FIT,**CHECK}.items():
        xy=p.a[list(ids)]
        projected=p.c.project(p.f.unproject(np.c_[xy,sample(img,xy)]))
        err=projected[:,:2]-p.b[list(ids)]
        control[group]=dict(vector=err,errors=np.linalg.norm(err,axis=1))
        print(group,err.round(1).ravel())
    data['tracks']=control
    data['yaw']=np.degrees(np.arctan2(p.c.R[2,0],p.c.R[2,2]))
    local=angle(target,blur(target,good,.005*p.span*p.c.scale))
    raw=angle(target,pred)
    sm=angle(blur(target,good,.025*p.span*p.c.scale),blur(pred,good,.025*p.span*p.c.scale))
    for label,valid in [('all',good),('retained',good&(h<len(p.tri))),('added',good&(h>=len(p.tri))),
                        ('smooth',good&(local<10)),('texture',good&(local>=10))]:
        print(label,valid.sum(),'p95 raw, smooth',*[round(np.percentile(a[valid],95),1) for a in (raw,sm)],'>45',np.count_nonzero(valid&(raw>45)))
        data[label]=dict(directions=stats(raw[valid]),broad=stats(sm[valid]),over45=int((valid&(raw>45)).sum()))
    for r in [0,.003,.01,.025,.05]:
        def scale(a):
            if r==0:return a
            return blur(a,good,r*p.span*p.c.scale)
        x=scale(target)
        data['frequencies'][str(r)]={k:stats(angle(scale(v),x)[good]) for k,v in [('normal',pred),('geometry',geometry)]}
        data['frequencies'][str(r)]['sourceBand']=stats(angle(target,x)[good])
        print('span',r,'normal geo detail p95',*[round(d['p95'],2) for d in data['frequencies'][str(r)].values()])
    folder=OUT.parent/'transfer'/p.s.name
    folder.mkdir(exist_ok=True,parents=True)
    save(folder/(p.s.variant+'-'+tag+'-scales.json'),data)


if __name__=='__main__':measure(Pair(sys.argv[1]),sys.argv[2])
