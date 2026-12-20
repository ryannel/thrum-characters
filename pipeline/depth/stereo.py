"""Depth freedom on fixed front pixels. Align overlapping evidence first."""
import cv2
import numpy as np
from scipy import ndimage as ndi
from base import ramp
from raster import raster,sample
from depth.rays import smooth_image
from depth.widths import adjust
from depth.relief import mesh


def align(first,other,span):
    # Other-view rays are free to travel in range, but their transverse
    # extremum must contact the original silhouette. Reproject the resulting
    # surface onto the original rays to identify common points before filling.
    z,history=adjust(other.z,other.mask,other.cam,[(first.cam,first.mask)],span*.22,span*.08)
    v,t=mesh(z,other.mask,other.cam,stride=2)
    hit,_,d=raster(first.cam.project(v),t,*first.mask.shape[::-1])
    shared=(hit>=0)&first.mask
    step=first.cam.scale
    direction=other.cam.R[2]@first.cam.R[0]
    x=np.arange(d.shape[1])
    side=np.sign(direction)*(x-first.cam.offset[0])/step
    # Prefer the second view near the turning rim where the first is grazing.
    # Extend its relative displacement only across small sampling gaps.
    dist=cv2.distanceTransform(first.mask.astype('uint8'),cv2.DIST_L2,5)/step
    a=first.z
    diff=d-a
    delta=smooth_image(diff,shared,step*span*.018)
    local=smooth_image(diff,shared,step*span*.006)
    nz=np.maximum(0.,first.n[:,:,2])
    incidence=first.n@(first.cam.R@other.cam.R[2])
    strength=ramp(.0,.35,incidence-nz)
    gain=np.maximum(1.-ramp(.18,.53,dist/span),strength)
    gain*=ramp(.14,.72,side/span)[None,:]
    gain=cv2.GaussianBlur(np.float32(gain),(0,0),step*span*.045)
    shift=gain*(local*.65+delta*.35)
    return np.where(first.mask,a+shift,0.),z,history



def correspond(first,other,initial,span):
    """Match directions on epipolar lines, optimizing only front depth.

    Pool evidence at progressively smaller scales and damp the displacement
    where a match is ambiguous. Camera coordinates and map samples are fixed.
    """
    from base import unit
    cam=first.cam
    c=other.cam
    v=c.R@cam.R[2]
    direction=np.float32(v[:2]*[1,-1]*c.scale)
    z=initial.copy()
    changes=[]
    for stride,radius,halfwidth in [(4,.058,.24),(3,.027,.12),(2,.013,.055)]:
        sigma=span*radius
        def blur(data,length):
            return cv2.GaussianBlur(np.float32(data),(0,0),length)
        s=np.s_[::stride,::stride]
        active=first.mask[s]
        j,i=np.nonzero(active)
        y,x=j*stride,i*stride
        q=c.project(cam.unproject(np.c_[x,y,z[y,x]]))
        # Only the foremost point from the primary panel can supply a match.
        source=unit(blur(first.n,sigma*cam.scale*.36)[y,x]@cam.R@c.R.T).astype('f')
        target=unit(blur(other.n,sigma*c.scale*.36)).astype('f')
        facing=np.clip(source[:,2]*3,0,1)
        grid=np.zeros(active.shape,'f')
        def pool(values,r):
            grid[j,i]=values
            return blur(grid,sigma*cam.scale*r/stride)[j,i]
        mass=pool(facing,1)
        uv=np.float32(q[:,:2])
        best=np.full(len(x),1.e6,'f')
        move=np.zeros(len(x),'f')
        for d in np.linspace(-halfwidth,halfwidth,21):
            coords=uv+direction*np.float32(d*span)
            normal=sample(target,coords)
            cost=1.-np.einsum('ij,ij->i',normal,source)
            # Ignore a bad normal locally, penalize leaving the reference.
            cost=np.minimum(cost,.32)+.8*(sample(other.sdf,coords)<0.)
            err=pool(cost*facing,1)/np.maximum(mass,.001)+.036*(d/halfwidth)**2
            win=err<best
            move[win]=d*span
            best=np.minimum(err,best)
        change=pool(move*facing,1.25)/np.maximum(pool(facing,1.25),.01)
        grid[j,i]=change
        delta=cv2.resize(grid,(z.shape[1],z.shape[0]),interpolation=cv2.INTER_CUBIC)
        z[first.mask]+=.68*delta[first.mask]
        changes.append(dict(radius=sigma,mm=np.percentile(np.abs(change),[50,95,100])))
    return z,changes



def refine(first,other,depth,span,*,fine=False):
    """Match the visible, rasterised surface on the second camera's rays.

    A slanted triangle can cover many oblique pixels despite contributing
    only a few vertices in the front. Weight the residual by its measured
    image footprint and return the displacement along the original rays.
    """
    from raster import interp
    from base import unit
    f,c=first.cam,other.cam
    height,width=other.mask.shape
    z=depth.copy()
    history=[]
    scales=[(3,.043),(2,.022),(2,.012)]
    if fine:
        scales.extend([(2,.008),(2,.005)])
    for stride,radius in scales:
        cam=c.resample(1/stride)
        sz=(width//stride,height//stride)
        length=span*radius
        sigma=length*cam.scale
        v,t=mesh(z,first.mask,f,stride)
        n=first.n[::stride,::stride][first.mask[::stride,::stride]]
        uv=cam.project(v)
        hit,bar,d=raster(uv,t,*sz)
        valid=hit>=0
        pred=np.zeros((*hit.shape,3),'f')
        pred[valid]=unit(interp(n,t,hit[valid],bar[valid])@f.R@c.R.T)
        target=unit(cv2.resize(other.n,sz,interpolation=cv2.INTER_AREA))
        y,x=np.indices(hit.shape,dtype='f')
        axis=cam.R@f.R[2]
        du,dv=cam.scale*axis[:2]*[1,-1]
        def pool(image,r):
            return cv2.GaussianBlur(np.float32(image),(0,0),sigma*r)
        # Compare low-pass normals at a shared bandwidth. Accumulate
        # only where both views carry foreground directions.
        a=unit(pool(pred,.27))
        b=unit(pool(target,.27))
        best=np.full(hit.shape,np.inf,'f')
        delta=np.zeros_like(best)
        weight=pool(valid,.88)
        for step in np.linspace(-4.,4.,21):
            shift=length*step
            q=cv2.remap(b,x+np.float32(shift*du),y+np.float32(shift*dv),cv2.INTER_LINEAR)
            mismatch=np.maximum(0.,1.-np.einsum('ijk,ijk->ij',a,q))
            cost=pool(np.where(valid,np.minimum(mismatch,.6),0.),.88)/np.maximum(weight,.01)+.0015*step**2
            win=cost<best
            delta[win]=shift
            best=np.minimum(cost,best)
        # Backproject each visible sample to its three owners. A single
        # stretched triangle may span many pixels in this view. A hidden
        # vertex receives no independent vote for a second copy.
        support=valid & np.any(target,axis=2)
        ids=t[hit[support]].ravel()
        bary=bar[support]
        weights=np.c_[1.-bary.sum(axis=1),bary].ravel()
        mass=np.bincount(ids,weights,minlength=len(v))
        sums=np.bincount(ids,weights*np.repeat(delta[support],3),minlength=len(v))
        grid=first.mask[::stride,::stride]
        active=np.zeros(grid.shape,'f')
        change=active.copy()
        # Combine point samples with the area-weighted estimates. Limit
        # the influence of a stretched face when the point itself is seen.
        ok=(np.abs(sample(d,uv[:,:2])-uv[:,2])<length)
        corr=sample(delta,uv[:,:2])
        footprint=mass/(1.+mass)
        footprint[ok]=0.
        active[grid]=ok.astype('f')+footprint
        change[grid]=corr*ok+(~ok)*sums/(1.+mass)
        def regularize(img):
            return cv2.GaussianBlur(img,(0,0),max(1.,length*f.scale/stride))
        moves=regularize(change)/np.maximum(.3,regularize(active))
        field=cv2.resize(moves,(z.shape[1],z.shape[0]),interpolation=cv2.INTER_CUBIC)
        z[first.mask]+=.65*field[first.mask]
        history.append(dict(radius=length,shift=np.percentile(np.abs(field[first.mask]),[50,95])))
    return z,history



def resolve_rays(first,other,z,side_depth,span):
    """Native pixel search on the epipolar line of each visible front ray.

    Mutual visibility is established with a z buffer. Conflicting rays retain
    their current value unless a feasible move decreases their own cost.
    The two measurements use the same world axes, never a warped image.
    """
    from base import unit
    cam,c=first.cam,other.cam
    baseline=c.R@cam.R[2]
    shift=np.float32([c.scale,-c.scale])*np.float32(baseline[:2])
    if np.linalg.norm(shift)<1e-6:
        raise ValueError('Unobservable disparity')
    y,x=np.nonzero(first.mask)
    v,t=mesh(z,first.mask,cam)
    uv=c.project(v).astype('f')
    depth=raster(uv,t,*other.mask.shape[::-1])[2]
    del v,t
    source=np.float32(unit(first.n[y,x]@cam.R@c.R.T))
    visible=(source[:,2]>0)&(np.abs(uv[:,2]-sample(depth,uv[:,:2]))<2./cam.scale)
    visible&=(sample(other.sdf,uv[:,:2])>0)
    active=np.where(visible)[0]
    if not active.size:
        return z.copy(),dict(visible=0,unseen=len(x),improved=0,kept=0)
    anchors=uv[active,:2]
    ref=source[active]
    prior=uv[active,2]
    # One unit of disparity uncertainty is one source pixel at this baseline.
    def energy(move):
        p=anchors+np.float32(move)[:,None]*shift
        n=sample(other.n,p)
        facing=np.einsum('ij,ij->i',ref,n)
        distance=prior+baseline[2]*move-sample(side_depth,p)
        valid=(sample(other.sdf,p)>0)&(np.einsum('ij,ij->i',n,n)>.5)
        # Robust range penalty, calibrated across the joint support below.
        objective=1.-facing+.015*np.log1p((distance/noise)**2)
        return np.where(valid,objective,np.inf)
    noise=max(1/c.scale,np.median(abs(prior-sample(side_depth,anchors))))
    zero=np.zeros(len(active),'f')
    old=energy(zero)
    best=old.copy()
    delta=zero.copy()
    for radius in (1,2,4,8,16,32):
        for sign in (-1,1):
            proposal=np.full_like(delta,sign*radius/np.linalg.norm(shift))
            e=energy(proposal)
            # Impose a displacement cost to break ambiguities on flat patches.
            e+=.015*(proposal/noise)**2
            take=e<best
            best[take]=e[take]
            delta[take]=proposal[take]
    # A shift is a neighbourhood proposal. Keep exact source addresses and
    # compare the regularized update to zero again before committing it.
    regular=np.zeros_like(z)
    valid=np.zeros_like(first.mask)
    pos=(y[active],x[active])
    regular[pos]=delta
    valid[pos]=True
    step=smooth_image(regular,valid,span*.012*cam.scale)[pos]
    # Bound changes by the projected gaps on both sides. A full half
    # gap per endpoint is sufficient even if the other endpoint moves in
    # the opposite direction. Do not exchange the order of neighbours.
    tangent=shift/np.linalg.norm(shift)
    coord=np.zeros_like(z)
    coord[y,x]=uv[:,:2]@tangent
    gap=np.abs(np.diff(coord,axis=1))/np.linalg.norm(shift)
    limit=np.full_like(z,np.inf)
    limit[:,1:]=np.minimum(limit[:,1:],gap*.49)
    limit[:,:-1]=np.minimum(limit[:,:-1],gap*.49)
    # Each endpoint gets half the median slope discrepancy over one pixel.
    discrepancy=np.linalg.norm(ref-sample(other.n,anchors),axis=1)
    limit=np.minimum(limit,np.median(discrepancy)*.5/cam.scale)
    step=np.clip(step,-limit[pos],limit[pos])
    choice=zero.copy()
    final=old.copy()
    for rho in [1.,.5,.25]:
        e=energy(step*rho)
        take=e<final
        choice[take]=step[take]*rho
        final[take]=e[take]
    # Reject actual order reversals including those caused by a neighbour
    # that rejected its proposal. The unchanged sheet is always feasible.
    field=np.zeros_like(z)
    field[pos]=choice
    before=np.diff(coord,axis=1)
    after=np.diff(coord+field*np.linalg.norm(shift),axis=1)
    if np.any(first.mask[:,1:]&first.mask[:,:-1]&(before*after<0)):
        raise ValueError('Unresolved order inversions')
    changed=field[pos]!=0
    return z+field,dict(visible=len(active),unseen=int((~visible).sum()),rangeNoiseMm=float(noise),
                        improved=int(changed.sum()),kept=int((~changed).sum()),
                        medianCostBefore=float(np.median(old)),medianCostAfter=float(np.median(np.where(changed,final,old))))


def deviations(angle,domain,covered,measured):
    """Report contiguous errors against fixed pixel addresses, anywhere.

    Missing or extra silhouette samples are counted separately from
    angular errors. Never pool them away or change the support to fit.
    """
    ok=domain&covered&measured
    def components(mask):
        count,labels,stats,centres=cv2.connectedComponentsWithStats(mask.astype('uint8'),8)
        largest=np.argsort(-stats[1:,4],kind='stable')[:10]+1
        return dict(pixels=int(mask.sum()),components=count-1,
                    largest=[dict(box=stats[i,:4].tolist(),count=int(stats[i,4])) for i in largest])
    return dict(missing=components(domain&~covered),extra=components(~domain&covered),
                unavailable=int((domain&covered&~measured).sum()),
                errors={str(limit):components(ok&(angle>limit)) for limit in (15,30,45)})

def envelope(q,first,other,domain,span):
    """Project the far side into the measured silhouette along front rays.

    Only retreat from observed background. Never extrude an interior
    feature to satisfy a missing section of outline. Pool the correction
    over neighbours so that adjacent rays do not form isolated spikes.
    """
    direction=other.R@first.R[2]
    sign=np.sign(direction[0])
    h,w=domain.shape
    target=(w-1-np.argmax(domain[:,::-1],axis=1) if sign>0 else np.argmax(domain,axis=1))
    ok=domain.any(1)&(target>0)&(target<w-1)
    out=q.copy()
    stats=[]
    x,y=q[:,:2].astype(int).T
    field=np.zeros((y.max()+1,x.max()+1),'f')
    for radius in (span*.015,span*.005):
        uv=other.project(first.unproject(out))
        rows=np.rint(uv[:,1]).astype(int)
        valid=(rows>=0)&(rows<h)
        rows=rows.clip(0,h-1)
        excess=sign*(uv[:,0]-target[rows])
        move=np.where(valid&ok[rows],np.maximum(0.,excess),0.)
        step=move/(abs(direction[0])*other.scale)
        field[y,x]=np.minimum(step,span*.16)
        # A local upper envelope of required recession, then smooth.
        r=max(1,round(first.scale*radius))
        smooth=ndi.gaussian_filter(ndi.maximum_filter(field,size=2*r+1),r)
        actual=np.maximum(smooth[y,x],field[y,x])
        out[:,2]-=actual
        stats.append(dict(outside=int(np.sum(move>0)),maxRetreat=float(actual.max())))
    return out,stats
