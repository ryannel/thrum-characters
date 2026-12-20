"""Identify under-resolved concavities from the measured layers on a ray.

This is a one-sided correction. A local change of pigmentation alone
must have no effect. Every proposed clearance needs independent evidence
of a drop in the depth field, a supported opening and a nearer surface.
"""
from dataclasses import dataclass
import numpy as np
import cv2
from scipy import ndimage as ndi

from base import unit,ramp
from raster import sample
from ..section import raster_camera
from .outline import constraints
from .surface import normals,average


def fill(a,keep,domain):
    result=np.where(keep,a,-1.e4).astype('f')
    bad=domain&~keep
    if np.any(bad) and np.any(keep):
        xy=ndi.distance_transform_edt(~keep,return_distances=False,return_indices=True)
        result[bad]=result[tuple(xy[:,bad])]
    return result


def height(field,radius):
    size=2*max(1,int(round(radius)))+1
    disk=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(size,size))
    return cv2.morphologyEx(field,cv2.MORPH_CLOSE,disk)-field


@dataclass
class Basin:
    camera: object
    domain: np.ndarray
    drop: np.ndarray
    mask: np.ndarray
    radius: float
    view: str
    measured: np.ndarray


def basins(e,span,*,pitch=.005,radius=.085,low=.038,high=.134):
    if e.luminance is None:return
    c,m,sdf,z,n,valid,ratio=constraints(e,pitch*span)
    use=m&(valid>.55)
    if not np.any(use):return
    s=c.scale*span
    r=s*radius
    y=cv2.resize(np.float32(e.luminance),m.shape[::-1],interpolation=cv2.INTER_AREA)
    y=cv2.GaussianBlur(y,(0,0),max(1.,.006*s))
    lift=height(np.where(m,y,0.),r*1.6)
    shade=lift/np.maximum(y+lift,1.)
    # Use a disk on the physical scale of the contour and a smaller one
    # to reject slowly varying depth. Do not mix the rim with background.
    surface=fill(z,use,m)
    drop=height(surface,r)
    support=height(surface,1.56*r)
    narrow=ramp(low,high,drop/span)
    narrow*=ramp(.18,.58,drop/np.maximum(.0001,support))
    confidence=ramp(.34,.68,shade)*narrow*ramp(.04,.16,sdf/s)*m
    confidence=cv2.GaussianBlur(confidence,(0,0),max(1.,.007*s))
    return Basin(c,m,drop,confidence,r,e.name,use)


def components(cue,span):
    count,labels,stats,centers=cv2.connectedComponentsWithStats(np.uint8(cue.mask>.18))
    result=[]
    for j in np.argsort(-stats[1:,4])+1:
        x,y,w,h,area=stats[j]
        section=np.s_[y:y+h,x:x+w]
        inside=labels[section]==j
        quality=cue.mask[section][inside]
        coord=np.column_stack(np.where(inside)[::-1])+[x,y]
        center=np.average(coord,axis=0,weights=quality)
        result.append(dict(image=(center/cue.domain.shape[::-1]).round(4).tolist(),
            area=float(area/cue.camera.scale**2),strength=float(quality.max()),
            depth=float(np.percentile(cue.drop[section][inside],70))))
    return result



def field(v,t,cue,span,*,exterior,minimum,reach,width,falloff):
    """Build a bounded displacement along each source ray near a deficit."""
    c=cue.camera
    s=c.scale*span
    strength=cue.mask
    if not np.any(strength>.18):return
    xy=c.project(v).astype('f')
    w,h=cue.domain.shape[::-1]
    hit,_,d=raster_camera(c,xy,t,w,h,exterior_only=exterior)
    open_ray=(hit>=0)&cue.domain
    predicted=height(fill(d,open_ray,open_ray),cue.radius)
    deficit=np.maximum(cue.drop-predicted,0.)*open_ray
    # Radius inside the dark basin estimates how much room is available.
    # A thin groove may not demand as deep a cut as a wide depression.
    support=(strength>.18)&open_ray
    clearance=cv2.distanceTransform(np.uint8(support),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
    weight=ramp(.23,.91,strength)*ramp(minimum,.052,clearance/s)
    motion=weight*np.minimum(deficit,np.minimum(reach*span,clearance*width/c.scale))
    if not np.any(motion>.001*span):return
    smooth=cv2.GaussianBlur(motion.astype('f'),(0,0),falloff*s)
    points=sample(smooth,xy[:,:2])
    ids=np.flatnonzero(points>.0001*span)
    if not len(ids):return
    # Apply the same translation to nearby layers of a ray. Moving only
    # the visible samples creates an extra lip where the first layer ends.
    coords=xy[ids]
    gap=sample(d,coords[:,:2],cv2.INTER_NEAREST)-coords[:,2]
    strength=ramp(2.6,.38,np.abs(gap)/(reach*span))
    ray=unit(v[ids]-c.unproject(coords-[0.,0.,1.]))
    return ids,points[ids]*strength,ray


def deepen(v,t,images,span,*,exterior=False,minimum=.009,reach=.10,width=2.,
           falloff=.016,**options):
    change=np.zeros_like(v)
    best=np.zeros(len(v))
    total=np.zeros(len(v))
    stats={}
    for e in images:
        cue=basins(e,span,**options)
        if cue is None:continue
        obs=field(v,t,cue,span,exterior=exterior,minimum=minimum,reach=reach,width=width,
                  falloff=falloff)
        if obs is None:continue
        ids,amount,ray=obs
        w=amount**2
        change[ids]-=ray*w[:,None]
        best[ids]=np.maximum(best[ids],amount)
        total[ids]+=w
        stats[e.name]=dict(vertices=len(ids),peakMm=float(amount.max()))
    return change*(best/np.maximum(total,1.e-10))[:,None],stats



@dataclass
class Aperture:
    view: str
    x: np.ndarray
    ray: np.ndarray
    axes: np.ndarray
    radius: np.ndarray
    score: float
    free: float
    weight: float
    peak: float

    def nearby(self,v):
        local=(v-self.x)@self.axes.T
        return np.linalg.norm(local/self.radius,axis=-1)

    closed: float=1.

    def common_width(self,other,*,partial=False):
        """Compare two projected ellipses along their common image line.

        The unknown range of either centre cancels in this direction.
        A long groove cannot certify a small pit simply by running across
        it. Co-located cameras cannot give independent corroboration.
        """
        axis=np.cross(self.ray,other.ray)
        norm=np.linalg.norm(axis)
        if norm<1.e-6:
            return 0.
        axis/=norm
        a=np.linalg.norm((self.axes@axis)*self.radius)
        b=np.linalg.norm((other.axes@axis)*other.radius)
        if min(a,b)<=0.:
            return 0.
        # The two measurements should at least resolve the same octave.
        # A partially hidden patch can corroborate an enclosed, better
        # resolved opening. The converse would accept a crossing groove.
        ratio=1. if partial and b<a else min(a,b)/max(a,b)
        distance=abs((self.x-other.x)@axis)
        overlap=np.clip((a+b-distance)/(2.*min(a,b)),0.,1.)
        return float(ramp(.5,.8,ratio)*ramp(0.,.75,overlap))

    def supports(self,other,span):
        # A nearby depressed observation can corroborate an aperture.
        # It cannot establish the opening on its own or punch right through.
        offset=self.x-other.x
        angle=other.ray@self.ray
        axial=offset@other.ray
        across=np.linalg.norm(offset-other.ray*axial)
        return (ramp(-.26,.14,angle)*ramp(.22,.10,abs(axial)/span)*
                ramp(.106,.025,across/span)*other.score)


def enclosure(surface,measured,center,basis,drop):
    """Does relief rise around the depression, or only across an open fold?

    In normalized ellipse coordinates, test radial transects from the floor
    out past the expected lip. Rays with no return cannot close the loop.
    The lower decile tolerates a narrow occlusion or a missing measurement
    while rejecting long cuts with two open ends.
    """
    if drop<=0.:
        return 0.
    phi=np.arange(64)*(2.*np.pi/64.)
    direction=np.column_stack([np.cos(phi),np.sin(phi)])@basis
    length=np.linspace(0.,2.2,45)
    xy=np.float32(center+direction[:,None,:]*length[None,:,None])
    mass=cv2.remap(np.float32(measured),xy,None,cv2.INTER_LINEAR)
    valid=mass>.5
    seen=valid[:,14:].any(1)
    if not valid[:,:11].any() or seen.sum()<=len(phi)//2:
        return 0.
    readings=cv2.remap(np.float32(np.where(measured,surface,0.)),xy,None,cv2.INTER_LINEAR)
    readings/=np.maximum(mass,1.e-6)
    floor=np.median(readings[:,:11][valid[:,:11]])
    radial=np.where(valid[:,14:],readings[:,14:]-floor,0.)
    # An unobserved slope can neither prove a wall nor prove an open
    # channel. Score the measured directions and discount missing support.
    rise=np.maximum(0.,np.max(radial[seen],axis=1))
    return float(ramp(.1,.55,np.percentile(rise,10)/drop)*np.sqrt(seen.mean()))


def proposals(v,t,images,span,*,exterior,enclosed=False,**options):
    apertures=[]
    for e in images:
        cue=basins(e,span,**options)
        if cue is None or not np.any(cue.mask>.18):continue
        c=cue.camera
        if enclosed:
            surface=constraints(e,options.get("pitch",.005)*span)[3]
        w,h=cue.domain.shape[::-1]
        hit,_,d=raster_camera(c,np.float32(c.project(v)),t,w,h,exterior_only=exterior)
        open_ray=(hit>=0)&cue.domain
        now=height(fill(d,open_ray,open_ray),cue.radius)
        num,lab,area,_=cv2.connectedComponentsWithStats(np.uint8(cue.mask>.18))
        for j in np.argsort(-area[1:,4])+1:
            x,y,a,b,count=area[j]
            if count<(span*c.scale*.016)**2:continue
            block=np.s_[y:y+b,x:x+a]
            mask=(lab[block]==j)&open_ray[block]
            if mask.sum()<max(6,count*.78):continue
            support=cue.mask[block][mask]
            samples=np.column_stack(np.where(mask)[::-1])+[x,y]
            center=np.average(samples,axis=0,weights=support)
            height_at=np.median(d[block][mask])
            q=np.r_[center,height_at]
            world=c.unproject(q)
            ray=unit(c.unproject(q+[0.,0.,1.])-world)
            points=c.unproject(np.column_stack([samples,np.full(len(samples),height_at)]))
            cov=np.cov(points.T,aweights=support,ddof=0)
            eigen,axes=np.linalg.eigh(cov)
            radius=2.*np.sqrt(np.maximum(0.,eigen[1:]))
            if radius.min()<1.e-6:continue
            # Filling missing samples stabilises the footprint, but it
            # cannot establish recess depth. Compare identical measured rays.
            measured_mask=mask&cue.measured[block]
            if measured_mask.sum()<6:continue
            evidence=cue.mask[block][measured_mask]
            measured=np.average(cue.drop[block][measured_mask],weights=evidence)
            predicted=np.average(now[block][measured_mask],weights=evidence)
            score=float(np.average(support,weights=support))
            # The footprint must be resolved and compact. A dark line or
            # two folds bordering an unresolved slit are not a free ray.
            purity=ramp(.10,.39,radius.min()/radius.max())
            size=ramp(.005,.046,radius.min()/span)
            strength=purity*size*ramp(.28,.92,score)*ramp(.052,.15,measured/span)
            free=max(0.,measured-predicted)
            closed=1.
            if enclosed:
                basis=c.project(world+axes[:,1:].T*radius[:,None])[:,:2]-center
                closed=enclosure(surface,cue.measured,center,basis,measured)
            apertures.append(Aperture(e.name,world,ray,axes[:,1:].T,radius,
                                     score,free,strength,predicted,closed))
    return apertures


def paired(v,t,images,span,*,exterior=False,single=0.,amount=.62,
           size=1.,length=2.3,**options):
    apertures=proposals(v,t,images,span,exterior=exterior,**options)
    report=[]
    for a in apertures:
        paired=max([a.supports(b,span) for b in apertures if b.view!=a.view]+[0.])
        a.weight*=single+(1.-single)*ramp(.025,.43,paired)
    change=np.zeros_like(v)
    best=np.zeros(len(v))
    for a in sorted(apertures,key=lambda i:-i.weight):
        move=min(amount*a.free,length*a.radius[0])*a.weight
        if move<.001*span:continue
        mask=np.sum((v-a.x)**2,axis=1)<(a.radius.max()*2.2+span*.43)**2
        ids=np.flatnonzero(mask)
        radius=a.nearby(v[ids])/size
        offset=(v[ids]-a.x)@a.ray
        # A common motion for the near layers is continuous even at
        # self-occlusions. Bound the depth derivative before backtracking.
        window=ramp(-.36,-.10,offset/span)*ramp(.20,.083,offset/span)
        delta=move*ramp(1.38,.22,radius)*window
        choice=delta>best[ids]
        change[ids[choice]]=-a.ray*delta[choice,None]
        best[ids[choice]]=delta[choice]
        report.append(dict(view=a.view,xyz=a.x.tolist(),radii=a.radius.tolist(),
                           signal=a.score,requested=move,deficit=a.free,prior=a.peak))
    return change,report



def shared(apertures,span,*,single=0.,amount=.78,length=3.1,align=.75,cross=0.,common=False):
    """Combine aperture centres in the best resolved camera's tangent plane.

    Independent votes only constrain the two measured directions of a
    second sensor. Its estimated depth remains free along its ray.
    """
    for a in apertures:
        partners=[b for b in apertures if b.view!=a.view]
        support=np.array([a.supports(b,span) for b in partners])
        if common and partners:
            support*=np.array([a.common_width(b,partial=common=="partial")*b.closed for b in partners])
        mass=max(support,default=0.)
        quality=a.weight*(single+(1.-single)*ramp(.025,.43,mass))
        established=max([w*b.weight for w,b in zip(support,partners)]+[0.])
        quality=max(quality,cross*ramp(.12,.56,established)*ramp(.15,.55,a.score))
        move=min(amount*a.free,length*a.radius[0])*quality*a.closed
        if move<.001*span:continue
        jac=np.eye(3)-.87*np.outer(a.ray,a.ray)
        rhs=np.zeros(3)
        for b,w in zip(partners,support):
            # Leave the dominant aperture in charge of the local basis.
            weight=w*w*align
            projector=np.eye(3)-np.outer(b.ray,b.ray)
            jac+=weight*projector
            rhs+=weight*projector@(b.x-a.x)
        shift=np.linalg.solve(jac,rhs)
        limit=a.radius.min()
        center=a.x+shift*min(1.,limit/max(np.linalg.norm(shift),1.e-9))
        yield a,center,float(move),float(mass)


def carve(v,t,images,span,*,exterior=False,size=1.,steps=36,
          flow=.61,taper=.24,feather=.27,settings=None,increment=0,wet=.33,**options):
    """Relax a connected patch while keeping confirmed viewing rays empty."""
    apertures=proposals(v,t,images,span,exterior=exterior,**(settings or {}))
    support=list(shared(apertures,span,**options))
    if not support:return np.zeros_like(v),[]
    # A local update keeps the rest of the mesh bitwise unchanged.
    from scipy.spatial import cKDTree
    tree=cKDTree(v)
    zone=np.zeros(len(v),bool)
    report=[]
    for a,x,move,paired in support:
        radius=max(.38*span,3.8*a.radius.max()+move)
        zone[tree.query_ball_point(x,radius)]=True
        report.append(dict(view=a.view,xyz=x.tolist(),radii=a.radius.tolist(),
                           signal=a.score,requested=move,deficit=a.free,prior=a.peak,paired=paired,closed=a.closed))
    ids=np.flatnonzero(zone)
    lookup=np.full(len(v),-1)
    lookup[ids]=np.arange(len(ids))
    tri=lookup[t[zone[t].all(1)]]
    q=v[ids].copy()
    previous=q.copy()
    g=average(tri,len(q))
    influence=np.zeros(len(ids))
    chosen=[]
    for a,x,depth,paired in support:
        radial=np.linalg.norm(((q-x)@a.axes.T)/a.radius,axis=1)
        offset=(q-x)@a.ray
        window=ramp(-.32,-.15,offset/span)*ramp(.143,.064,offset/span)
        amp=ramp(2.6,.93,radial)*window
        focus=ramp(.004,.052,depth/span)
        influence=np.maximum(influence,amp*focus)
        chosen.append((a,x,depth,window))
    for step in range(steps):
        progress=(step+1)/steps
        q+=flow*influence[:,None]*(g@q-q)
        # Drive a growing rounded pocket. The taper lets the normal
        # component of the displacement build a continuous wall.
        correction=np.zeros_like(q)
        best=np.zeros(len(ids))
        for a,x,depth,window in chosen:
            p=q-x
            radius=a.radius*size
            h=p@a.ray
            radial=(p@a.axes.T)/radius
            r=np.linalg.norm(radial,axis=1)
            amt=ramp(1.0,0.,np.maximum(0.,r-(1.-taper))/taper)
            target=depth*ramp(.1,.81,progress)
            radial_depth=(1.-r)*radius[0]
            axial_depth=h+target
            # Smooth minimum of signed distances to the wall and floor.
            b=feather*radius[0]
            u=np.clip(.5+.5*(axial_depth-radial_depth)/b,0.,1.)
            inside=(1.-u)*axial_depth+u*radial_depth-b*u*(1.-u)
            scale=ramp(.0,.87,progress)
            loose=depth/span
            mobility=window*ramp(.002,.026,loose)
            direction=unit((radial/radius)@a.axes)*u[:,None]-a.ray*(1.-u[:,None])
            direction-=a.ray*(.39*(1.-scale)+wet*amt)[:,None]
            direction=unit(direction)
            value=mobility*np.minimum(np.maximum(inside,0.),span*.0056)
            value*=ramp(.04,.31,progress)
            take=value>best
            correction[take]=direction[take]*value[take,None]
            best[take]=value[take]
        q+=correction
        if increment and ((step+1)%increment==0 or step+1==steps):
            from .normal_fit import guarded_update
            q=guarded_update(previous,tri,q-previous)
            previous=q.copy()
    for _ in range(3):q+=.37*influence[:,None]*(g@q-q)
    if increment:q=guarded_update(previous,tri,q-previous)
    change=np.zeros_like(v)
    change[ids]=q-v[ids]
    return change,report



def perimeter(v,t,images,span,*,exterior=False,radius=.064,penalty=.19,
         window=.15,settings=None,common=False,**options):
    """Constrain local occlusion planes near independently supported recesses."""
    from .occluding import rows_for
    from .envelope import interpolate
    source=proposals(v,t,images,span,exterior=exterior,**(settings or {}))
    strength=np.zeros(len(v))
    # Re-detect mismatched lips even when a previous update has put the
    # floor out of sight of the confirming view. Only move matched edges.
    for a,x,move,agree in shared(source,span,single=0. if common else 1.,common=common):
        distance=np.linalg.norm(v-x,axis=1)/span
        strength=np.maximum(strength,ramp(2.*window,.5*window,distance)*ramp(.003,.051,move/span))
    if not np.any(strength):return np.zeros_like(v),dict(used=0)
    rows,summary=rows_for(v,t,images,span,exterior=exterior,**options)
    if not rows:return np.zeros_like(v),dict(used=0)
    full=interpolate(v,rows,radius*span,penalty)
    return strength[:,None]*full,dict(used=int((strength>.01).sum()),views=summary)

