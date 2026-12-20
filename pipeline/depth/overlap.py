"""Solve the range of shared rays and preserve directional detail."""
import cv2
import numpy as np
from base import unit,ramp
from raster import sample

from types import SimpleNamespace
from .register import blur
from .contacts import grids,contact
from .turn import inverse
from .rays import smooth_image
from .membrane import solve


def slope_map(cam,z,n,limit=.15):
    y,x=np.ogrid[:z.shape[0],:z.shape[1]]
    k=getattr(cam,'inverse_distance',0.)
    aspect=getattr(cam, 'aspect', 1.)
    q=n[...,2].copy()
    if k:
        sx=np.float32((x-cam.center[0])/cam.scale)
        sy=np.float32((y-cam.center[1])/(cam.scale*aspect))
        q-=k*(sx*n[...,0]-sy*n[...,1])
    weight=(1.-k*(z-cam.offset[2]))/np.maximum(q,limit)/cam.scale
    return -weight*n[:,:,0],weight*n[:,:,1]/aspect,q

def observation(p,z):
    master=inverse(p.f,p.c,z,p.bgrid,p.sa)
    known=(master>-9999)&p.grid
    y,x=np.nonzero(known)
    pt=p.c.project(p.f.unproject(np.c_[x,y,master[y,x]]))
    n=p.oa.normal[y,x]@p.f.R@p.c.R.T
    partner=unit(sample(p.ob.normal,pt[:,:2]))
    error=np.sqrt(np.sum((partner-n)**2,axis=1))
    sight=(pt[:,:2]-p.c.center)*[-1.,1.]*p.c.inverse_distance/p.c.scale
    incidence=n[:,2]+np.sum(sight*n[:,:2],1)
    partner_incidence=partner[:,2]+np.sum(sight*partner[:,:2],1)
    def image(a):
        u=np.zeros_like(master)
        u[y,x]=a
        return u
    return master,known,image(error),image(incidence),image(partner_incidence)

def links(p,z,*,size=.009,distance=.025,steps=9,penalty=.08,visibility=True):
    """Estimate a preferred range and confidence for the local match.
    Only score samples along an actual ray with reasonably stable support."""
    sigma=p.span*size
    stride=max(1,int(sigma*p.c.scale*.5))
    sl=np.s_[::stride,::stride]
    j,i=np.nonzero(p.bgrid[sl]);y,x=j*stride,i*stride
    px=p.c.scale
    f,c=p.f,p.c
    tgt=unit(blur(p.ob.normal,sigma*px*.4)[y,x])
    n=unit(blur(p.oa.normal,sigma*f.scale*.4))
    a=np.float32(n@p.f.R@p.c.R.T)
    q=np.c_[x,y,z[y,x]]
    sv=c.unproject(q)
    uv=f.project(sv)
    q[:,2]+=1.
    v=f.project(c.unproject(q))-uv
    if visibility:
        d=inverse(f,c,z,p.bgrid,p.sa)
        diff=np.abs(sample(d,uv[:,:2])-uv[:,2])
        conf=1./(1.+(diff/(sigma+.2))**2)
    else:conf=1.
    border=cv2.distanceTransform(np.uint8(p.mask),cv2.DIST_L2,5)
    incident=tgt@(p.c.R@p.f.R[2])
    conf=conf*ramp(.04,.44,incident)*ramp(.02,.25,tgt[:,2])*ramp(.0,sigma*f.scale*1.6,sample(border,uv[:,:2]))
    shape=p.bgrid[sl].shape
    grid=np.zeros(shape,'f')
    def avg(a):
        grid[j,i]=a
        return blur(grid,max(.66,sigma*px/stride))[j,i]
    mass=avg(conf)
    u=uv[:,:2].astype('f')
    vd=v[:,:2].astype('f')
    radius=p.span*distance
    values=np.linspace(-radius,radius,steps)
    cost=[]
    for move in values:
        test=sample(a,u+vd*np.float32(move))
        bad=2.*np.maximum(0.,1.-np.sum(tgt*test,axis=1))
        cost.append(avg(conf*np.minimum(.6,bad))/np.maximum(.05,mass))
    cost=np.stack(cost,axis=0)
    score=cost+penalty**2*(values[:,None]/radius)**2
    k=score.argmin(0)
    mid=np.arange(len(k))
    cm=score[np.maximum(0,k-1),mid]
    cc=score[k,mid]
    cp=score[np.minimum(len(score)-1,k+1),mid]
    f=np.clip(.5*(cm-cp)/np.maximum(cm+cp-2.*cc,1.e-9),-.5,.5)
    step=values[1]-values[0]
    disp=values[k]+f*step
    # Match precision and agreement around the best local solution.
    gain=(.5*(cost[0]+cost[-1])-cost[k,mid])/radius**2
    gain=conf*np.maximum(0.,gain)/(1.+cc/.22**2)
    gain=np.minimum(1.,gain)
    w=np.zeros(shape,'f');w[j,i]=gain
    b=np.zeros(shape,'f');b[j,i]=gain*disp
    def resize(g):
        return cv2.resize(g,z.shape[::-1],interpolation=cv2.INTER_LINEAR)
    print('gain',np.percentile(gain,[10,20,50,80,95,99]),'delta',np.percentile(abs(disp),[25,50,75,95]))
    return resize(w),resize(b)

def coupled(p,z,*,steps=((.025,.075),(.012,.036),(.006,.016)),u=.15,prior=.08,noise=.025,
            clip=5.,guide=0.,scale=.17,iterations=20,carry=.0,signal=False,extra=None,
            horizon=0.,transition=.0,minimum=.04,curvature=.0):
    target=p.ob.normal
    pitch=p.c.scale
    valid=p.bgrid
    wt=1./(p.span*prior)**2
    raw=p.incoming
    init=z.copy()
    last=None
    for radius,search in steps:
        dx,dy,cos=slope_map(p.c,z,target,scale)
        n,m=links(p,z,size=radius,distance=search,penalty=noise,**(extra or {}))
        first=init*wt
        w=wt+n/u
        goal=(first+(n*z+m)/u)/w
        if last is not None and carry:
            w=w+last[0]*carry
            goal=((w-last[0]*carry)*goal+last[1]*carry)/w
        last=(n/u,(n*z+m)/u)
        gradients=[];edges=[]
        for g,(a,b) in zip([dx,dy],[(np.s_[:,:-1],np.s_[:,1:]),(np.s_[:-1],np.s_[1:])]):
            slope=(g[a]+g[b])*.5
            both=valid[a]&valid[b]
            seen=raw['mask'][a]&raw['mask'][b]
            step=np.where(seen,raw['z'][b]-raw['z'][a],init[b]-init[a])
            jump=abs(step-slope)*pitch
            incident=np.minimum(cos[a],cos[b])
            if horizon:
                # A tangent is ill-conditioned as the sight ray turns parallel
                # to it. Continue the measured range gradient there.
                blend=ramp(transition,horizon,incident)
                slope=step+blend*(slope-step)
                jump*=blend
            conductance=1./(1.+(jump/clip)**4)
            conductance*=np.minimum(1.,np.maximum(minimum,incident/scale))
            if signal:
                conductance*=np.maximum(.07,np.minimum(1.,.5*(cos[a]+cos[b])))**2
            gradients.append(slope+guide*(step-slope))
            edges.append(both*conductance)
        candidate=solve(goal,valid*w/(pitch**2),gradients,edges,iterations=iterations,initial=z)
        print('coupled',radius,'step',np.percentile(abs(candidate[valid]-z[valid]),[50,80,95,99,100]).round(3))
        z=candidate

    return z

def bridge(p,q,z,*,L=.004,prior=.16,incidence=.45,confidence=.22,
           slope=.42,influence=.75,grazing=.02,depth=.065,union=2.,hold=.0,
           iterations=3,clip=5.,taper=.035,contour=True,fit=None,fade=.25,
           obstacle=1.,skirt=.0,back=.0,normalize=False,strict=False,accurate=.0,delta=0.,oblique=.0,relax=.0,loose=.0):
    master,known,mismatch,cosA,cosB=observation(p,z)
    pitch=p.f.scale
    domain=p.grid
    seed=grids(p,p.q)
    ok=p.oa.valid & domain
    target=grids(p,q)
    reference=seed
    dx,dy,cos=slope_map(p.f,seed,p.oa.normal,incidence*.6)
    visible=ramp(.0,confidence,np.minimum(cosA,cosB))
    agreement=1./(1.+(mismatch/.5)**2)
    d=cv2.distanceTransform(np.uint8(known),cv2.DIST_L2,5)
    inside=ramp(0.,max(taper*pitch*p.span,.1),d)
    gate=inside*known
    if oblique:
        inc=p.oa.normal@(p.f.R@p.c.R[2]).astype('f')
        inc=cv2.GaussianBlur(inc,(0,0),max(1.,.02*p.span*pitch))
        gate*=ramp(-.04,oblique,inc)
    if relax:
        gate*=ramp(0,relax*p.span*pitch,d)
    # Initialise the continuation from the nearest reliable matches.
    # Near the silhouette the first range is a weak upper bound on the
    # unseen side. Spreading that difference avoids a kink at first contact.
    match=(grazing+(1-grazing)*visible)*agreement*gate
    if normalize:
        shift=smooth_image(target-seed,(match>.12)&(abs(seed-target)<.33*p.span),pitch*p.span*.09)
        reference=seed+shift
    wt=1./(pitch*p.span*L)**2
    reg=np.float32(domain)/(pitch*p.span*prior)**2
    gradients=[];edges=[]
    for g,(a,b) in zip([dx,dy],[(np.s_[:,:-1],np.s_[:,1:]),(np.s_[:-1],np.s_[1:])]):
        common=domain[a]&domain[b]
        initial=seed[b]-seed[a]
        tangent=(g[a]+g[b])*.5
        fresh=target[b]-target[a]
        jump=abs(initial-tangent)*pitch
        confidenceA=ramp(0.,incidence,np.minimum(cos[a],cos[b]))*ok[a]*ok[b]
        true=1./(1.+(jump/clip)**4)
        weight=slope*confidenceA
        grad=initial+weight*(tangent-initial)
        strength=np.minimum(match[a],match[b])
        if influence:
            corr=fresh-grad
            grad+=influence*ramp(.0,fade,strength)*corr/(1.+(pitch*corr/union)**2)
        true*=1./(1.+np.minimum(gate[a],gate[b])*(abs(fresh-grad)*pitch/clip)**4)
        if back:
            near=np.minimum(cosA[a],cosA[b])
            true*=1.+back*ramp(0.,incidence,-near)
        gradients.append(grad)
        edges.append(common*np.maximum(hold,true))
    base=target.copy()
    for i in range(iterations):
        weight=match.copy()
        if accurate:
            weight+=accurate*gate
        if i and obstacle:
            diff=(base-target)/(p.span*depth)
            weight+=obstacle*ramp(0.,1.,diff)*gate
        if delta:
            prescribed=target-delta*(1.-visible)
        else:prescribed=target
        w=weight*wt+reg
        rhs=reference*reg+prescribed*weight*wt
        base=solve(rhs/np.maximum(w,1.e-12),w,gradients,edges,initial=base,iterations=25)
        print('sym',i,np.percentile(abs(base-target)[known],[50,90,99]).round(2),
              np.percentile(abs(base-reference)[domain],[50,90,99]).round(2))
    if strict:base[known]=np.minimum(target[known],base[known])
    if contour:
        u=SimpleNamespace(f=p.c,c=p.f,grid=p.bgrid,bgrid=p.grid,section=p.section,span=p.span,sa=p.domain.shape[::-1])
        base=contact(u,base,target=1,**(fit or {}))
    if loose:
        m=np.float32(cos>.24)*domain
        field=smooth_image(target-base,known&(m>0)&(np.abs(target-base)<p.span*.2),loose*p.span*pitch)
        base+=field*known
    if skirt:
        # Keep the reciprocal observation at a true exposed rim.
        lo,hi,_=p.section.limit(1,p.bgrid).bounds(q[:,:2])
        k=np.zeros_like(target)
        k[p.y,p.x]=1.-ramp(.0,skirt,(q[:,2]-lo)/p.span)
        field=smooth_image(k,domain,pitch*p.span*.01)
        base+=field*(target-base)
    ans=q.copy()
    ans[:,2]=base[p.y,p.x]
    return ans

