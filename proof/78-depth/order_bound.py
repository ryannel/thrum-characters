"""What if the profile used any monotone distance code?

One front depth pixel gives a lower bound at a profile code. A silhouette
in a third camera gives an upper bound at an equal or nearer profile code.
This never uses the fitted shape, a profile depth conversion or a third
camera's depth. All tests are conditional on pose, the front calibration
and a first surface resolved by the profile grid.
"""
from dataclasses import dataclass
import sys
import cv2
from PIL import Image
from common import HERE,sha,np,save,read
from render import Source
from ray_bounds import transform
from gauge import strip,MARGIN
from turnaround.fields import measurement
from turnaround.capture import plate
from clay.observations import component
from clay.score import windows
from depth.rays import interior,digest
from data import paths,depth_file
from multifit import depth_axis


@dataclass
class Constraint:
    x: np.ndarray
    y: np.ndarray
    peak: np.ndarray
    lower: np.ndarray
    levels: np.ndarray
    index: np.ndarray
    histogram: np.ndarray

    def threshold(self,codes):
        k = np.searchsorted(self.levels,codes,side='right')
        best = self.index[k]
        return best,np.where(k>0,self.lower[best],-np.inf)

    def contributors(self,code,maximum):
        n = np.searchsorted(self.levels,code,side='right')
        return int(((self.peak<=code)&(self.lower>maximum)).sum()),int(self.histogram[n])


def invert(x,y,peak,lower):
    """For code p take the strictest lower bound at any code <= p."""
    if not len(x):
        raise ValueError('No front ray with a fully observed profile interval')
    levels,ids,freq = np.unique(peak,return_inverse=True,return_counts=True)
    values = np.full(len(levels),-np.inf)
    np.maximum.at(values,ids,lower)
    choose = np.full(len(levels),len(x),int)
    np.minimum.at(choose,ids,np.where(lower==values[ids],np.arange(len(x)),len(x)))
    steps = np.where(np.r_[True,values[1:]>np.maximum.accumulate(values)[:-1]],np.arange(len(values)),0)
    index = np.r_[0,choose[np.maximum.accumulate(steps)]]
    return Constraint(x,y,peak,lower,levels,index,np.r_[0,np.cumsum(freq)])


def frontal_constraint(front,profile,raw,limit,keep_f,keep_p):
    """Every projected frontal point needs a nearer or equal profile hit."""
    M,b,(rx,ry) = transform(front,profile,limit)
    h,w = raw.shape
    kernel = np.ones((2*ry+1,2*rx+1),'uint8')
    peak = cv2.dilate(np.where(keep_p,raw.astype(float),np.inf),kernel,
                      borderType=cv2.BORDER_CONSTANT,borderValue=float('inf'))
    xall,yall,pall,lall = [],[],[],[]
    for start in range(0,len(keep_f),128):
        r,c = np.where(keep_f[start:start+128])
        r += start
        u,v,q = (c*a+r*d+front.z[r,c]*e+off for (a,d,e),off in zip(M.T,b,strict=True))
        i,j = np.rint(v).astype(int),np.rint(u).astype(int)
        ok = (i>=ry)&(j>=rx)&(i<h-ry)&(j<w-rx)
        i,j,q,r,c = [a[ok] for a in (i,j,q,r,c)]
        accepted = np.isfinite(peak[i,j])
        xall.append(c[accepted])
        yall.append(r[accepted])
        pall.append(peak[i[accepted],j[accepted]])
        # One allowance for the frontal observation, one for the profile.
        lall.append(q[accepted]-limit*abs(M[2,2])-limit)
    return invert(*map(np.concatenate,(xall,yall,pall,lall)))


def inset(view,limit,span):
    d = cv2.distanceTransform(view.valid.astype('uint8'),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
    cut = view.camera.project(np.array([0.,-1.7*span,-80.]))[1]
    return (d>limit*view.camera.scale)&(np.arange(len(d))[:,None]<cut)


def geometry(profile,peers,x,y):
    lo,hi = np.full(len(x),-np.inf),np.full(len(x),np.inf)
    owner = np.full(len(x),-1,int)
    clipped = np.zeros(len(x),bool)
    for i,(p,mask) in enumerate(peers):
        a,b,c = strip(profile,p,mask,x,y)
        owner[b<hi] = i
        np.maximum(lo,a,out=lo)
        np.minimum(hi,b,out=hi)
        clipped |= c
    return lo,hi,owner,clipped


def test(front,profile,raw,peers,limit,span,regions,*,inner=True):
    keep_f,keep_p = (inset(v,limit,span) if inner else v.valid for v in (front,profile))
    req = frontal_constraint(front,profile,raw,limit,keep_f,keep_p)
    y,x = np.where(keep_p)
    z = raw[y,x]
    index,low = req.threshold(z)
    lo,hi,owner,crop = geometry(profile,peers,x,y)
    incompatible = ~crop&(lo>hi)
    comparable = ~crop&~incompatible&np.isfinite(low)
    gap = np.subtract(low,hi+limit,where=comparable,out=np.full_like(low,np.nan))
    opposed = comparable&(gap>0)
    M,b,radius = transform(front,profile,limit)
    def example(ix):
        i = index[ix]
        u,v = req.x[i],req.y[i]
        p = front.z[v,u]
        centre = np.array([u,v,p])@M+b
        j,r = np.rint(centre[:2]).astype(int)
        dx,dy = radius
        area = np.s_[r-dy:r+dy+1,j-dx:j+dx+1]
        assert keep_p[area].all() and raw[area].max()==req.peak[i]
        assert req.peak[i]<=z[ix] and owner[ix]>=0
        count,n = req.contributors(z[ix],hi[ix]+limit)
        assert count>0
        return dict(frontPixel=[u,v],frontDepthMm=p,inProfile=centre,
                    profileRectInclusive=[j-dx,r-dy,j+dx,r+dy],
                    maximumCode=req.peak[i],frontLowerMm=low[ix],
                    profilePixel=[x[ix],y[ix]],profileCode=z[ix],limitingPeer=peers[owner[ix]][0].name,
                    profileCeilingMm=hi[ix],upperMm=hi[ix]+limit,marginMm=gap[ix],
                    lowerWitnesses=count,raysNoNearer=n)
    def describe(ids):
        selected = ids[opposed[ids]]
        s = dict(valid=len(ids),clipped=crop[ids].sum(),empty=incompatible[ids].sum(),
                 noLowerBound=((~crop&~incompatible&~np.isfinite(low))[ids]).sum(),
                 tested=comparable[ids].sum(),conflicts=len(selected))
        assert s['valid']==sum(s[k] for k in ('clipped','empty','noLowerBound','tested'))
        if len(selected):
            p = gap[selected]
            s.update(minMm=p.min(),medianMm=np.median(p),maxMm=p.max(),
                     witness=example(selected[p.argmax()]))
        return s
    ranks = np.full(profile.valid.shape,-1,int)
    ranks[y,x] = np.arange(len(y))
    groups = {}
    for key,roi in regions.items():
        if roi:
            _,section,mask = roi
            ids = ranks[section][mask&keep_p[section]]
            groups[key] = describe(ids)
    return dict(frontValid=front.valid.sum(),profileValid=profile.valid.sum(),frontSelected=keep_f.sum(),
                frontWithCompleteStrip=len(req.x),peers=[p.name for p,_ in peers],
                transform=M,offset=b,radius=radius,all=describe(np.arange(len(y))),regions=groups)


def run(name,cohort):
    s = Source(name,cohort)
    _,atlas,fields,_ = paths(name,cohort)
    file = depth_file(name,cohort,fields)
    assert sha(file)==s.reg['inputs']['depth'] and sha(plate(atlas))==s.reg['inputs']['sheet']
    span = s.fixture.span
    limit = read(HERE/'tolerances.json')['limits']['depth']['toleranceSpan']*span
    doc = dict(calibration=sha(s.cal/'cameras.json'),reference=sha(s.native/'registration.json'),
               raw=sha(file),span=span,marginPx=MARGIN,toleranceMm=limit,profiles={})
    front = measurement(s.native,s.front,s.raw)
    keys = [k for k in s.ring[:8] if k not in ('left','right')]
    cells = read(atlas/'review.json')['cells']
    boxes = dict(zip(s.ring,[c['crop'] for c in cells],strict=True))
    peers = []
    with Image.open(plate(atlas)) as img:
        for key in keys:
            mask = component(np.asarray(img.crop(boxes[key]).convert('RGB')).min(2)<220)
            assert digest(interior(mask))==s.raw['views'][key]['source']
            peers.append((measurement(s.native,key,s.raw),mask))
    with Image.open(file) as img:
        for side in ('left','right'):
            src = measurement(s.native,side,s.raw)
            raw = depth_axis(np.asarray(img.crop(boxes[side]).convert('RGB')))
            spec = s.reg['views'][side]['calibration']
            assert np.array_equal((raw*spec['scale']+spec['bias']).astype('f'),src.z)
            rois = windows(src,s.fixture,s.domain(side)[0])
            methods = doc['profiles'][side] = {}
            main = [p for p in peers if p[0].name in (s.front,'rear')]
            for label,subset,inner in [('main',main,True),('ring',peers,True),('full',peers,False)]:
                rec = methods[label] = test(front,src,raw,subset,limit,span,rois,inner=inner)
                r = rec['regions']['tip']
                print(name,cohort,side,label,'all',rec['all']['conflicts'],'of',rec['all']['tested'],
                      'tip',r['conflicts'],'of',r['tested'],'maximum',round(float(r.get('maxMm',0)),3),
                      'lower rays',r.get('witness',{}).get('lowerWitnesses',0),flush=True)
    save(HERE/name/(cohort+'-order.json'),doc)


def clean():
    from control import ellipsoid,main_views,camera,observe
    v,t = ellipsoid(500,[0,0,0],[69,89,82])
    f,l,b,r = main_views(v,t)
    ring = [f,b]+[observe(str(yaw),camera(yaw),v,t) for yaw in (-45,45,-135,135)]
    peers = [(p,p.render(v,t)[0]>=0) for p in ring]
    results = {}
    for step in (l,r):
        z = np.where(step.valid,step.z,0.).astype(float)
        for label,raw in [('correct',z),('nonlinear',np.sinh(z/50.)+5),('reversed',-z)]:
            rec = test(f,step,raw,peers,1.,62.5,{},inner=True)
            assert rec['all']['tested']>0
            assert bool(rec['all']['conflicts'])==(label=='reversed')
            results[step.name+label] = rec
            print('control',step.name,label,rec['all']['conflicts'],'of',rec['all']['tested'])
    save(HERE/'control/order.json',results)


if __name__=='__main__':
    clean()
    for arg in sys.argv[1:]:
        run(*arg.split('/'))
