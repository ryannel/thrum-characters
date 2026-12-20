"""Global camera calibration from paired measurements and image support."""
import cv2
import numpy as np
from base import unit
from raster import sample

from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
from .section import Section,Portrait
from .optics import support,axes
from .contacts import grids


def along(f,c):
    O=f.origin
    start=[cam.R[2]+cam.inverse_distance*(cam.origin-O) for cam in (f,c)]
    V=np.cross(start[1],start[0]); V/=np.linalg.norm(V)
    if V@f.R[1]>0:V=-V
    H=np.linalg.lstsq(np.stack(start),[-f.inverse_distance,-c.inverse_distance],rcond=None)[0]
    def height(cam,xy):
        p0=cam.origin-O
        v,h=np.stack((V,H))@cam.R[:2].T
        x=(xy-cam.center)*[1.,-1.]/cam.scale
        return (x@v+p0@V)/(1+x@h+p0@H)
    return height

def trial(p,mode,weight=1.,plates=None,upper=2.,lower=2.,stable=2.,level=0.,scale=1.,extra=None):
    model=p.model
    matches=np.array(model['matches'])
    use=~np.array(model['withheld'])
    a,b,row=p.a,p.b,p.constraints
    base=p.registered[1]
    ids=p.ids.reshape(-1,2)
    first=p.registered[0]
    front=Portrait(first.R,first.scale,first.offset,(np.array(p.mask.shape[::-1])-1.)*.5,0.)
    A,B=support(p.mask),support(p.domain)
    bx,by=(np.array(p.domain.shape[::-1])-1)*.5
    aa=a[ids];bb=b[ids]
    anchor=np.dstack((aa,row['gauge']))
    aa=aa.reshape(-1,2);bb=bb.reshape(-1,2)
    span=p.span
    initial=np.r_[model['roll'],model['ratio'],model['yaw'],model['second']['offset'][:2]]
    low=np.r_[-25.,-25.,initial[2]*.86,initial[3]-10,initial[4:]-120]
    high=np.r_[25.,25.,initial[2]*1.14,initial[3]+10,initial[4:]+120]
    if mode>0:
        initial=np.r_[initial,span*model['inverse']];low=np.r_[low,0];high=np.r_[high,.11]
    if mode>=2:
        initial=np.r_[initial,.02];low=np.r_[low,0];high=np.r_[high,.11]
    if mode>=3:
        initial=np.r_[initial,0.,0.,0.,0.]
        low=np.r_[low,[-1.]*4];high=np.r_[high,[1.]*4]
    def cameras(param):
        alpha,beta,ratio,yaw,tx,ty=param[:6]
        r=Rotation.from_euler('ZYZ',[-beta,-yaw,alpha],degrees=True).as_matrix()@front.R
        fq=front.center*(1+param[8:10]) if mode>=3 else front.center
        cq=np.array([bx,by])*(1+param[10:12]) if mode>=3 else [bx,by]
        f=Portrait(first.R,first.scale,first.offset,fq,param[6]/span if mode>=1 else 0.)
        off=base.offset[2]+(base.R[2]-r[2])@[0,0,-span]
        c=Portrait(r,f.scale*ratio,[tx,ty,off],cq,param[7]/span if mode>=2 else 0.)
        return f,c
    def terms(param):
        f,c=cameras(param)
        height=along(f,c)
        err=lambda x,y:(height(f,x)-height(c,y))*c.scale
        landmarks=err(aa,bb)
        tangents=np.array([np.min(height(f,A))-np.min(height(c,B)),np.max(height(f,A))-np.max(height(c,B))])*c.scale
        anchors=anchor.copy()
        anchors[:,:,2]=np.median(anchors[:,:,2],axis=1,keepdims=True)
        uv=c.project(f.unproject(anchors))
        axis=axes(param[1],1.)[:,0]
        cord=(uv[:,:,:2]-b[ids])@axis
        width=np.diff(cord,axis=1).ravel()
        return landmarks,tangents,err(matches[:,:2],matches[:,2:4]),width,cord.mean(axis=1)
    def tangent(param):
        if plates is None or plates[0] is None:return np.array([0.])
        f,c=cameras(param)
        height=along(f,c)
        a,b=plates[0]
        return np.array([np.max(height(f,a))-np.max(height(c,b))])*c.scale
    def residual(param):
        landmarks,tangents,other,width,gauge=terms(param)
        return np.r_[landmarks*stable,tangents*[upper,lower],other[use]*weight,
                     width*scale,np.median(gauge)*2.,(param[:2]-row['roll'])*level,tangent(param)*(plates[1] if plates else 0),param[8:]*max(1.,level),
                     ((param[3]-initial[3])*1.8 if mode>=3 else 0.),0. if extra is None else extra(*cameras(param))]
    fit=least_squares(residual,initial,bounds=(low,high),loss='soft_l1',f_scale=4.,x_scale='jac',max_nfev=240)
    landmarks,tangents,other,width,gauge=terms(fit.x)
    f,c=cameras(fit.x)
    outer=np.abs(matches[:,0]-front.offset[0])>span*first.scale
    print(str(mode),weight,upper,lower,stable,level,tangent(fit.x).round(2),'params',np.round(fit.x,4),'success',fit.success)
    print('sites',np.round(landmarks,1),'ext',np.round(tangents,1),'width',np.round(width,1))
    print('train',np.abs(other[use]).mean().round(1),'val',np.percentile(np.abs(other[~use]),[25,50,75]).round(1),'outer',other[outer].round(1))
    return dict(first=f.record(),second=c.record(),params=fit.x,markers=landmarks,support=tangents,other=other,width=width)

def transitions(p):
    curves=[]
    for cam,raw,mask in [(p.f,grids(p,p.original),p.oa.valid&p.mask),(p.c,p.incoming['raw'],p.ob.valid&p.domain)]:
        span=np.ptp(np.percentile(raw[mask],[.5,99.5]))
        h=max(1,round(p.span*cam.scale*.025))
        dd=raw[:-h]-raw[h:]
        edges=(dd>.2*span)&(dd<span)&mask[:-h]&mask[h:]
        m=cv2.morphologyEx(edges.astype('uint8'),cv2.MORPH_CLOSE,np.ones((h,h),'uint8'))
        k,l,stats,_=cv2.connectedComponentsWithStats(m,8)
        if k<2:return None
        row=l==np.argmax(stats[1:,4])+1
        val=np.where(edges&row,dd,0)
        x=np.flatnonzero(np.max(val,axis=0)>0)
        y=(val[:,x].T@np.arange(len(val)))/val[:,x].sum(0)
        curves.append(np.c_[x,y+.5*h])
    return curves

class CrossRim:
    def __init__(self,src,ref,z,scale,sign,span,*,slices=44):
        y,x=np.nonzero(ref)
        top,bottom=y.min(),y.max()
        # sample the support function along a family of near-horizontal
        # parabolas. Target and prediction see identical apertures.
        height=span*scale*.04
        self.scale=scale
        self.sign=sign
        self.center=np.linspace(top+height,bottom-height,slices)
        self.r=height
        self.target=self.arc(np.c_[x,y])
        step=max(1,int(scale*span*.034))
        y,x=np.nonzero(src[::step,::step]); y*=step;x*=step
        d=z[y,x]
        self.points=np.c_[x,y,d][d>-span*4]

    def arc(self,xy):
        # Restrict vertical domain to reduce memory, retaining all points
        # within the radius that can possibly win at the given width.
        x=self.sign*xy[:,0]/self.scale
        y=xy[:,1]
        radius=np.sqrt(np.ptp(x)*self.scale*2*self.r)+self.r
        if len(y)>50000:
            def at(k):
                i,j=np.searchsorted(y,[k-radius,k+radius])
                return np.max(x[i:j]-((k-y[i:j])**2)/(2*self.r*self.scale))
            return np.array([at(k) for k in self.center])
        return np.max(x[:,None]-((self.center[None,:]-y[:,None])**2)/(2*self.r*self.scale),axis=0)

    def cost(self,first,second):
        target=second.project(first.unproject(self.points))
        return self.arc(target)-self.target

def conditions(p,*,slices=36):
    za=grids(p,p.original)
    zb=p.incoming['raw']
    return [CrossRim(p.grid,p.domain,za,p.c.scale,-1.,p.span,slices=slices),
            CrossRim(p.domain,p.mask,zb,p.f.scale,1.,p.span,slices=slices)]

def evidence(p):
    data=p.model
    matches=np.array(data['matches'])[~np.array(data['withheld'])]
    a=np.vstack([p.a[p.ids],matches[:,:2]]);b=np.vstack([p.b[p.ids],matches[:,2:4]])
    za=sample(grids(p,p.original),a)
    zb=sample(p.incoming['raw'],b)
    return a,b,za,zb

def dz(f,c,sites):
    a,b,za,zb=sites
    q=Section(f,c)
    x,h=q.position(a,0)
    u,k=q.position(b,1)
    return np.r_[q.range(x,u,0,h)-za,q.range(x,u,1,k)-zb]

def physical(f,c,*,contacts=None,sites=None,wx=1.,wz=.2,angle=.6,ori=None,rotation=False):
    target=0. if contacts is None else np.r_[contacts[0].cost(f,c),contacts[1].cost(c,f)]
    err=0. if sites is None else dz(f,c,sites)
    # prior on deviation from a level mount
    orient=(c.R@f.R.T) if ori is None else c.R@ori.T
    angular=Rotation.from_matrix(orient).as_rotvec(degrees=True) if rotation else orient[[1,1,0],[0,2,2]]*180./np.pi
    return np.r_[target*wx,err*wz,angular*angle]

def from_features(p,radius=.07):
    x,y,a,b=evidence(p)
    def n(cam,normal,xy):
        return unit(sample(cv2.GaussianBlur(normal,(0,0),radius*cam.scale*p.span),xy))
    na=n(p.f,p.oa.normal,x);nb=n(p.c,p.ob.normal,y)
    def cost(rot):
        return (na@Rotation.from_rotvec(rot,degrees=True).as_matrix().T-nb).ravel()*180/np.pi
    fit=least_squares(cost,Rotation.from_matrix(p.c.R@p.f.R.T).as_rotvec(degrees=True),loss='soft_l1',f_scale=4.)
    print('feature orientation',fit.x)
    return Rotation.from_rotvec(fit.x,degrees=True).as_matrix()@p.f.R

def sample_grid(p,z,stride=5,mask=None):
    if mask is None: mask=p.domain
    y,x=np.nonzero(mask[::stride,::stride]); y*=stride;x*=stride
    ray=np.c_[x,y,z[y,x]]
    pts=p.c.unproject(ray)
    q=p.f.project(pts)
    ray[:,2]+=1.
    v=p.f.project(p.c.unproject(ray))-q
    return y,x,q,v

def rotation(p,z,stride=6):
    y,x,q,v=sample_grid(p,z,stride)
    a=unit(sample(p.oa.normal,q[:,:2]))
    b=p.ob.normal[y,x]
    nA=a@p.f.R@p.c.R.T
    valid=(b@(p.c.R@p.f.R[2])>.25)&(nA[:,2]>.25)&(a[:,2]>.25)&(b[:,2]>.25)
    valid&=np.linalg.norm(nA-b,axis=1)<.45
    print('old',Rotation.from_matrix(p.c.R).as_rotvec(degrees=True),np.median(nA[valid]-b[valid],axis=0))
    def solve(mask):
        mask&=valid
        def residual(rot):
            return ((a[mask]@Rotation.from_rotvec(rot,degrees=True).as_matrix().T-b[mask])*180/np.pi).ravel()
        result=least_squares(residual,Rotation.from_matrix(p.c.R).as_rotvec(degrees=True),loss='soft_l1',f_scale=4.)
        print('new',result.x, 'count',mask.sum(),'res',np.median(abs(result.fun)))
        return result.x
    if not valid.any():return Rotation.from_matrix(p.c.R).as_rotvec(degrees=True)
    full=solve(valid.copy())
    return full

def initial(p,*,offset=0.,scale=1.,length=.18,density=2.,ric=0.,debug=True,grid=None,skip=False):
    data=p.model
    M=np.array(data['matches'])[~np.array(data['withheld'])]
    a=np.vstack([p.a[p.ids],M[:,:2]])
    b=np.vstack([p.b[p.ids],M[:,2:4]])
    sec=p.section
    x,h=sec.position(a,0)
    u,k=sec.position(b,1)
    A=grids(p,p.q)
    B=p.z.copy()
    def splat(cam,sites,prior,goal):
        from depth.field import Screen
        original=sample(prior,sites)
        diff=(goal-original)
        scale=p.span*.3
        W=1./(1.+((h-k)/(.035*p.span))**2+(diff/scale)**2)
        W[:len(p.ids)]*=3.
        g=Screen(prior.shape,cam.scale,p.span*.03)
        g.splat(sites,diff,W*density*(length/.03)**2)
        command=g.solve(length*p.span,prior=.16)
        field=g.full(command)
        if debug:print('seeds',np.percentile(diff,[0,20,50,80,100]),np.percentile(field,[0,20,50,80,100]))
        return prior+np.float32(field)
    A=splat(p.f,a,A,sec.range(x,u,0,h))
    B=splat(p.c,b,B,sec.range(x,u,1,k))
    p.q[:,2]=A[p.y,p.x];p.z=B


def global_fit(p,orientation,*,refined=False,penalty=12.):
    """Match both supporting planes, with rejected landmarks kept out of the fit."""
    silhouettes=conditions(p)
    sites=evidence(p)
    def constraints(f,c):
        return physical(f,c,contacts=silhouettes,sites=sites,wx=.45,wz=.24,
                        ori=orientation,angle=14. if refined else 10.,rotation=refined)
    return trial(p,3,plates=(transitions(p),4.),upper=penalty,lower=penalty,
                 stable=3. if refined else 1.5,extra=constraints)


def reachable(estimate,tolerance=.5):
    """Both limiting planes must meet within half a sample in the second view."""
    residual=np.asarray(estimate['support'])
    return bool(residual.shape==(2,) and np.all(np.abs(residual)<=tolerance))


def fit_support(p,orientation,estimate):
    """A robust loss may mistake an entire outline for a single bad landmark.

    Re-solve globally when either side exceeds raster uncertainty. Increase
    the penalty by the number of sub-samples per pixel. Never bend the image.
    """
    attempts=[]
    for exponent in range(4):
        attempts.append(np.asarray(estimate['support']).tolist())
        if reachable(estimate):
            return dict(estimate,attempts=attempts)
        if exponent == 3:break
        p.f,p.c=p.registered
        estimate=global_fit(p,orientation,refined=True,penalty=12.*16**(exponent+1))
    raise ValueError(f'No common camera support within half a pixel. Residuals {attempts}')

