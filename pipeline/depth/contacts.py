"""Ordered events, occluding contours and the two camera silhouettes."""
import cv2
import numpy as np
from scipy import ndimage as ndi
from base import ramp
from raster import sample

from scipy.signal import find_peaks
from .field import Screen


def grids(p,q):
    u=np.zeros_like(p.grid,'f')
    u[p.y,p.x]=q[:,2]
    return u

def compact(p,q,z,*,rho=.14,width=2.,step=5,mask=None):
    """Treat extrapolated support separately from observations."""
    inside=ndi.binary_fill_holes(p.mask if mask is None else mask)
    reverse=p.c.R[2]@p.f.R[0]<0.
    distance=cv2.distanceTransform(np.uint8(inside),cv2.DIST_L2,5)
    result=q.copy()
    # The boundary can be undersampled. Avoid spreading one coverage
    # estimate over a long arc of the second image.
    y,x=p.y,p.x
    index=np.full(inside.shape,-1,int)
    index[y,x]=np.arange(len(q))
    change=np.where((distance[y,x]<width)&(y>0)&(y<len(inside)-1))[0]
    sign=1 if not reverse else -1
    ids=change.copy()
    far=change
    for i in range(step):
        col=x[ids]-sign
        near=index[y[ids],col.clip(0,index.shape[1]-1)]
        valid=(col>=0)&(col<index.shape[1])&(near>=0)&(distance[y[ids],x[ids]]<width)
        far=np.where(valid,near,far)
        ids=far.copy()
    j=far!=change
    far=far[j];change=change[j]
    uv=p.c.project(p.f.unproject(q[far]))
    d=p.c.project(p.f.unproject(q[change]))
    vel=p.c.project(p.f.unproject(q[change]+[0.,0.,1.]))-d
    motion=(d[:,0]-uv[:,0])*sign
    allowance=abs(x[change]-x[far])*rho
    move=np.maximum(0.,motion-allowance)
    if len(move):print('compact', len(change),np.percentile(move,[50,90,99,100]))
    result[change,2]-=move*sign/vel[:,0]
    return result

def contact(p,z,*,L=.06,density=.015,weight=60.,prior=.18,iters=3,clearance=1.1,infer=True,
            tight=.0,apply=True,debug=True,target=0):
    """Minimise signed error of the peak transverse support at each
    rectified height. Limit the spending of the correction to the zone
    affected by the contact and preserve out-of-frame observations."""
    section=p.section
    limit=section.limit(target,p.grid)
    step=max(1,int(p.c.scale*density*p.span*.3))
    j,i=np.nonzero(p.bgrid[::step,::step]); x=i*step;y=j*step
    cap,height,xy=limit.at(x,y,z[y,x])
    ok=np.all((xy>=0)&(xy<np.array(p.sa)-1.),axis=1)
    # Omit clipped edges and any aperture outside the other image.
    ok&=np.all((xy>2)&(xy<np.array(p.sa)-3.),axis=1)
    x,y,cap,height=(v[ok] for v in (x,y,cap,height))
    pixel=np.c_[x,y]
    ids=np.rint((height-height.min())/step).astype(int)
    width=ids.max()+1
    pad=clearance/(p.f.scale*section.sin)
    change=np.zeros(len(y))
    for j in range(iters):
        residual=cap-change-pad
        best=np.full(width,np.inf)
        np.minimum.at(best,ids,residual)
        peak=np.where((best[ids]==residual)&(np.abs(residual)<p.span*.32))[0]
        if debug:print('rim',j,len(peak),np.round(np.percentile(residual[peak],[1,10,50,90,99]),3))
        g=Screen(z.shape,p.c.scale,p.span*density)
        if infer:
            g.splat(pixel[peak],cap[peak]-pad,weight*step/(p.c.scale*density*p.span))
        outside=(residual<0)&(residual>-p.span*.32)
        g.splat(pixel[outside],cap[outside]-pad,weight*np.prod(g.factor)*step**2)
        u=g.solve(p.span*L,prior=prior,bend=.6)
        change=g.sample(u,pixel)
    field=g.full(u)
    if tight:
        # Project the final peak corrections into a narrow range interval.
        dev=np.minimum(0.,best)
        dev=ndi.gaussian_filter1d(dev,tight*p.c.scale/step)
        offset=np.interp(np.arange(len(dev)),np.flatnonzero(np.isfinite(dev)),dev[np.isfinite(dev)])
        y,x=np.nonzero(p.bgrid)
        slack,h,xy=limit.at(x,y,z[y,x]+field[y,x])
        v=(h-height.min())/step
        s=np.interp(v,np.arange(len(dev)),offset)
        influence=np.exp(-.5*(np.maximum(0.,slack)/(p.span*.15))**2)
        field[y,x]+=s*influence
    return np.float32(z+field)

def profile(pair,z,domain,target,pitch,heights):
    extent=np.linalg.norm(np.array(domain.shape))/pair.pitch[target]
    x=np.arange(-np.ceil(extent*pitch*.8),np.ceil(extent*pitch*.8)+1)/pitch
    u=np.broadcast_to(x,(len(heights),len(x)))
    xy=pair.pixels(u,heights[:,None],target)
    real=sample(domain.astype('f'),xy)>.95
    real&=np.all((xy>=0)&(xy<np.asarray(domain.shape[::-1])-1),axis=2)
    d=sample(z,xy)
    return u,xy,real,d,pair.opposite(u,d,target,heights[:,None])

def gaps(p,z,heights,pitch=6.,width=.05,margin=.01,debug=True):
    sec=p.section
    first=np.zeros_like(p.grid,'f');first[p.y,p.x]=p.original[:,2]
    u,xy,ok,d,x=profile(sec,z,p.bgrid,1,pitch,heights)
    a,at,on,raw,guess=profile(sec,first,p.mask,0,pitch,heights)
    # Where the other scan recedes behind a previous front ray.
    peak=np.maximum.accumulate(np.where(ok,x,-np.inf),axis=1)
    hidden=(peak>x+1.e-5)&ok
    y,k=np.nonzero(hidden[:,1:]&~hidden[:,:-1])
    y1,k1=np.nonzero(~np.pad(hidden[:,1:],((0,0),(0,1)))&hidden)
    last=peak.max(1)
    assert np.array_equal(y,y1)
    keep=(k1-k>p.span*width*pitch)&(peak[y,k]<last[y]-margin*p.span)
    y,k,k1=(v[keep] for v in (y,k,k1))
    u0,u1=u[y,k],u[y,k1]
    shift=np.rint((x[y,k]-a[0,0])*pitch).astype(int)
    # Search for a nearby measured receding edge. A broad slope
    # and a sharp change can coexist along the same ray interval.
    offsets=np.arange(-round(p.span*pitch*.16),round(p.span*pitch*.16))
    j=shift[:,None]+offsets
    def take(v,extra=0):
        return v[y[:,None],(j+extra).clip(0,a.shape[1]-1)]
    delta=take(raw)-take(raw,1)
    both=take(on)&take(on,1)
    step=max(1,int(p.span*pitch*.013))
    score=np.maximum(delta,0)*np.maximum(0,take(raw,-step)-take(raw,step))*both*take(on,-step)*take(on,step)
    score*=np.exp(-.5*(offsets/(p.span*pitch*.08))**2)
    arg=np.argmax(score,axis=1)
    ids=np.arange(len(y))
    j0=j[ids,arg]
    conf=score[ids,arg]
    v=a[y,j0]+.5/pitch
    gap=x[y,k]
    # Positive distance pushes more of the surface into the open.
    update=sec.range(v,u0,1,heights[y])-d[y,k]
    if debug:
        for i in np.flatnonzero(conf>3.):
            r,l,h=y[i],k[i],k1[i]
            first=sec.pixels(gap[i],heights[r],0)
            print('%.1f'%heights[r],'B',xy[r,l].round().astype(int),'-',xy[r,h].round().astype(int),
                  'A',first.round(0).astype(int),'→',at[r,j0[i]].round(0).astype(int),
                  'delta',round(update[i],1),'score',round(conf[i],1),'depth',round(raw[r,j0[i]],1),round(raw[r,j0[i]+1],1))
    return xy[y,k],update,conf,xy[y,k1],at[y,j0]

def adjust_gaps(p,z,*,pitch=7.,ystep=2,margin=.5,L=.038,spacing=.012,weight=24.,thresh=.10,
                width=.12,turn=.02,iters=2,prior=.1):
    from depth.field import Screen
    sec=p.section
    limit=sec.limit(0,p.mask)
    heights=np.arange(limit.v0,limit.v1,ystep/pitch)
    original=z.copy()
    for r in range(iters):
        a,b,v,stop0,fpix=(np.concatenate(values) for values in zip(*[gaps(
            p,z,h,pitch=pitch,width=width,margin=turn,debug=False)
            for h in np.array_split(heights,max(1,len(heights)//90))]))
        amp=np.sqrt(v)/p.span
        wide=(np.linalg.norm(stop0-a,axis=1)/p.c.scale/p.span)
        ids=(amp>thresh)&(abs(b)<.33*p.span)
        # Exclude isolated weak proposals. The guard is proportional to the
        # sensor sampling footprint and applies to either direction of turn.
        g=Screen(z.shape,p.c.scale,p.span*spacing)
        benefit=(1./(1.+(b/(p.span*.16))**2))*(amp**2/(amp**2+thresh**2))*(wide**2/(wide**2+width**2))
        b=b-margin/(p.f.scale*sec.sin)
        delta=sample(z-original,a)
        g.splat(a[ids],delta[ids]+b[ids],weight*benefit[ids])
        u=g.solve(p.span*L,prior=prior,bend=.30)
        layer=g.full(u)
        print('contacts',len(heights),ids.sum(),np.percentile(b[ids],[0,20,50,80,100]),np.min(layer),np.max(layer))
        z=original+layer
    return np.float32(z)

def ordered(score):
    # Return the maximum-weight set of strictly increasing correspondences.
    m,n=score.shape
    d=np.zeros((m+1,n+1))
    for i in range(m):
        for j in range(n):
            d[i+1,j+1]=max(d[i,j+1],d[i+1,j],d[i,j]+score[i,j])
    while m and n:
        if d[m,n]==d[m-1,n]:m-=1
        elif d[m,n]==d[m,n-1]:n-=1
        else:
            yield m-1,n-1
            m-=1
            n-=1

def matches(p,raw,z,h,pitch,*,thresh=.07,relief=.012,span=.075,minwidth=.009,cap=.105,zerr=.19,ratio=1.,debug=False):
    sec=p.section
    u,xy,ok,d,x=profile(sec,z,p.bgrid,1,pitch,h)
    a,at,on,orig,proj=profile(sec,raw,p.mask,0,pitch,h)
    # Identify peaks even if they are initially eclipsed in the other projection.
    k=max(1,int(round(p.span*pitch*minwidth)))
    r=max(k,int(round(p.span*pitch*.015)))
    orig=ndi.median_filter(orig,size=(1,3))
    out=[]
    for i in range(len(h)):
        V=orig[i]
        l=np.flatnonzero(on[i])
        if len(l)<3*r:continue
        jumps=np.maximum(V[:-1]-V[1:],0)
        near=np.roll(V,r)[:-1]-np.roll(V,-r)[:-1]
        contrast=np.sqrt(jumps*np.maximum(near,0))/p.span
        ids=find_peaks(contrast,height=thresh,distance=k)[0]
        ids=ids[on[i,ids]&on[i,ids+1]&on[i,ids-r]&on[i,ids+r]]
        if not len(ids):continue
        b=np.where(ok[i],x[i],-1.e3)
        peak,props=find_peaks(b,prominence=relief*p.span,distance=k)
        # Exposed silhouette is constrained independently, never a drop.
        peak=peak[ok[i,peak-k]&ok[i,peak+k]&(b[peak]<b.max()-minwidth*p.span)]
        if not len(peak):continue
        ax=a[i,ids]+.5/pitch
        bu=u[i,peak]
        height=h[i]
        aa=sec.range(ax[:,None],bu[None,:],0,height)
        bb=sec.range(ax[:,None],bu[None,:],1,height)
        delta=bb-d[i,peak][None,:]
        miss=aa-V[ids-1,None]
        # Score the displacement of the contact in both sensors.
        cost=(delta/(cap*p.span))**2+(miss/(zerr*p.span))**2
        trust=np.minimum(1.,contrast[ids,None]/(thresh*2.))
        weight=trust/(1.+cost)
        links=ordered(weight-.25)
        for ii,jj in links:
            m,n=ids[ii],peak[jj]
            w=weight[ii,jj]
            if debug:
                print(np.rint(at[i,m]).astype(int),np.rint(xy[i,n]).astype(int),
                      'move',round(delta[ii,jj],2),'depth', round(miss[ii,jj],2),'trust',round(w,2))
            out.append([*xy[i,n],delta[ii,jj],w,*at[i,m],V[m]-V[m+1],bb[ii,jj]])
    return np.array(out).reshape(-1,8)

def adjust(p,z,*,pitch=7.,ystep=2,margin=.0,L=.025,spacing=.008,weight=60.,iters=2,prior=.1,
           keep=.3,debug=False,params=None,bend=.3,detect=None):
    sec=p.section
    limit=sec.limit(0,p.mask)
    heights=np.arange(limit.v0,limit.v1,ystep/pitch)
    raw=grids(p,p.original)
    raw=np.where(abs(raw)<p.span*4,raw,0)
    original=z.copy()
    for r in range(iters):
        a=np.vstack([matches(p,raw,z if detect is None else detect,h,pitch,**(params or {}))
            for h in np.array_split(heights,max(1,len(heights)//80))])
        if not len(a):return z
        xy=a[:,:2]
        delta=sample(z-original,xy)
        desired=a[:,7]-sample(original,xy)-margin/(p.f.scale*sec.sin)
        if debug:
            for j in range(0,len(a),max(1,len(a)//18)):
                print('point',np.round(a[j],1))
        g=Screen(z.shape,p.c.scale,p.span*spacing)
        w=np.maximum(0.,a[:,3]-keep)
        g.splat(xy,desired,weight*w)
        layer=g.full(g.solve(p.span*L,prior=prior,bend=bend))
        print('ordered',r,len(a),np.percentile(desired,[0,20,50,80,100]),np.min(layer),np.max(layer))
        z=original+layer
    return np.float32(z)

def enlarge(limit,mask,radius=.5,n=8):
    """Treat the image contour as a line halfway between pixel centres."""
    s=limit.pair
    curves,_=cv2.findContours(np.uint8(mask),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    samples=[]
    for c in curves:
        a=c.reshape(-1,2).astype(float)
        step=np.roll(a,-1,axis=0)-a
        samples.append((a[:,None,:]+step[:,None,:]*(np.arange(n)[None,:,None]/n)).reshape(-1,2))
    xy=np.vstack(samples)
    ang=np.arange(n)*2*np.pi/n
    offset=np.c_[np.cos(ang),np.sin(ang)]*radius
    samples=xy[None]+offset[:,None]
    u,v=s.position(samples.reshape(-1,2),limit.target)
    limit.v0=v.min()
    limit.v1=v.max()
    d=limit.density
    j=np.rint((v-limit.v0)*d).astype(int)
    roof=np.full(j.max()+1,-np.inf)
    np.maximum.at(roof,j,u*limit.sign)
    ok=np.isfinite(roof)
    limit.roof=np.interp(np.arange(len(roof)),np.flatnonzero(ok),roof[ok])
    floor=np.full(len(roof),np.inf)
    np.minimum.at(floor,j,u*limit.sign)
    limit.floor=np.interp(np.arange(len(roof)),np.flatnonzero(ok),floor[ok])
    return limit

def constrain(p,q,z,*,rho=.1,width=1.,radius=.47,taper=5.,margin=.13,bump=.0,delta=.52,soft=.0):
    s=p.section
    limit=enlarge(s.limit(1,p.bgrid),p.bgrid,radius)
    pitch=p.c.scale
    result=compact(p,q,z,rho=rho,width=width,step=12)
    xy=result[:,:2]
    x,h=s.position(xy,0)
    u=s.opposite(x,result[:,2],0,h)
    left,right=limit.extent(h),limit.extent(h,near=False)
    dc=(u-left)*pitch
    ids=np.rint((h-limit.v0)*pitch).astype(int)
    ids-=ids.min()
    peak=np.full(ids.max()+1,np.inf)
    np.minimum.at(peak,ids,dc)
    ok=np.isfinite(peak)
    peak=np.interp(np.arange(len(peak)),np.flatnonzero(ok),peak[ok])
    if soft:peak=ndi.gaussian_filter1d(peak,soft)
    offset=np.clip(peak[ids]+margin,-3,4)
    d=dc-offset*np.exp(-np.maximum(0,(dc-peak[ids]))/taper)
    v=left+(np.maximum(-bump,d))/pitch
    v=np.minimum(v,right)
    if delta:
        projected=s.pixels(v,h,1)
        D=cv2.distanceTransform(np.uint8(~p.bgrid),cv2.DIST_L2,5)
        dist=sample(D,projected)
        ids=np.flatnonzero(dist>delta)
        base=v[ids]
        if not len(ids):
            result[:,2]=s.range(x,v,0,h)
            return result
        reach=np.minimum(p.span,np.ceil(dist[ids].max())*2)
        offsets=np.r_[.25:reach+1:.25].reshape(-1,1)*np.array([1.,-1.])
        offsets=offsets.ravel()/pitch
        for sl in np.array_split(ids,max(1,len(ids)//200)):
            shifts=v[sl,None]+offsets
            b=sample(D,s.pixels(shifts,h[sl,None],1))
            cost=np.where(b<delta*.93,np.abs(offsets),np.inf)
            chosen=cost.argmin(1)
            use=np.isfinite(cost.min(1))
            v[sl[use]]+=offsets[chosen[use]]
        print('guard',len(ids),np.percentile(np.abs(base-v[ids])*pitch,[30,60,90,100]) if len(ids) else 0)
    result[:,2]=s.range(x,v,0,h)
    return result

def extrapolate(p,q,z,*,width=2.,scale=3.,window=.7,radius=2.,margin=.015,clip=2.,smooth=1.2,cap=1.,confidence=.0,
                exponent=.0,inv=False):
    """Continue the observed local plane across the support ring. Extend
    into the turning rim only where it was actually exposed by the second camera."""
    f,c=p.f,p.c
    mask=ndi.binary_fill_holes(p.mask)
    dist=cv2.distanceTransform(np.uint8(mask),cv2.DIST_L2,5)
    field=grids(p,q)
    near=np.flatnonzero(dist[p.y,p.x]<=width)
    h,w=mask.shape
    x=p.x[near];y=p.y[near]
    # Extrapolate inward along the facing normal rather than picking a row
    sm=cv2.GaussianBlur(np.float32(mask),(0,0),scale)
    a=cv2.Sobel(sm,cv2.CV_32F,1,0)[y,x]
    b=cv2.Sobel(sm,cv2.CV_32F,0,1)[y,x]
    g=np.maximum(.00001,np.hypot(a,b))
    a/=g;b/=g
    # local secant predicts the tangent at the last measured point
    d=(1.-dist[y,x])+width+window
    def at(k):
        loc=np.stack([x+a*(d+k),y+b*(d+k)],-1)
        return sample(field,loc),sample(np.float32(mask),loc)
    v0,on=at(0.);v1,in1=at(radius)
    slope=(v1-v0)/radius
    predicted=v0-slope*d
    gap=predicted-field[y,x]
    uv=c.project(f.unproject(q[near]))
    facing=-(a*(f.R[0]@c.R[2])-b*(f.R[1]@c.R[2]))
    amount=ramp(0,margin,facing)*ramp(.95,1.,np.minimum(on,in1))
    take=amount/(1.+(np.abs(gap)/clip)**4)
    if confidence:
        nz=p.normala[y,x,2]
        take*=1.-ramp(confidence,2*confidence,nz)
    if inv:
        take*=np.float32(gap<0.)
    # Prevent any new occlusion of an actual silhouette in view B.
    result=q.copy()
    result[near,2]+=take*gap
    if cap:
        trial=c.project(f.unproject(result[near]))
        d=cv2.distanceTransform(np.uint8(p.domain),cv2.DIST_L2,5)
        hit=np.minimum(sample(d,uv[:,:2]),sample(d,trial[:,:2]))
        result[near,2]-=take*gap*(1.-ramp(0.,cap,hit))
    return result

