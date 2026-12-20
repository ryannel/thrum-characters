"""Seat a short free nape against the fitted scalp.

An isolated hair volume includes a hollow shell where the neck goes.
Keeping its full depth as the skull turns under can leave a horizontal
shelf. Estimate the taper from the actual roots, the two photographed ear
openings and the stand-off of the reconstructed locks. Lengths are mm.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from base import unit,ramp
from raster import sample


def open_ears(bounds,views):
    """Require a visible, unoccluded channel below *both* ear notches."""
    if views is None or len(views)!=4:return
    visible=[]
    for (lo,hi),view in zip(bounds,(views[3],views[1])):
        y=np.linspace(.32,1.18,49)*(lo[1]-hi[1])+hi[1]
        z=np.linspace(.04,.78,27)*(hi[2]-lo[2])+lo[2]
        wall=np.stack(np.broadcast_arrays(0.,y[:,None],z[None,:]),2)
        uv=view.xy(wall)[0]
        if (not np.isfinite(uv).all() or np.min(uv)<1. or
                np.any(uv>=np.array(view.mask.shape[::-1])-1.)):return
        clear=1.-sample(view.mask.astype('f'),uv)
        # A blank, unregistered or cropped view is not evidence for a cut.
        rear=wall.copy()
        rear[...,2]=lo[2]-(hi[2]-lo[2])*np.linspace(.15,2.,len(z))
        behind=view.xy(rear)[0]
        ok=((behind>=1)&(behind<np.array(view.mask.shape[::-1])-1.)).all(2)
        covered=sample(view.mask.astype('f'),behind)*ok
        if np.mean(np.max(covered,axis=1)>.5)<.5:return
        visible.append(float(np.mean(clear)))
    if min(visible)<.75:return
    return visible


def survey(p,bounds,inside):
    """Return no adjustment for a long hem, side curtains or an existing taper."""
    lo,hi=np.mean(bounds,axis=0)
    size=hi[1]-lo[1]
    if size<=0:return
    root=p[:,0,2]<lo[2]
    if np.sum(root)<8:return
    base=np.percentile(p[root,0,1],2)
    y,z=p[...,1],p[...,2]
    end=np.min(np.where(z<lo[2],y,np.inf),axis=1)
    body=end<lo[1]+.2*size
    if np.sum(body)<8:return
    tip=np.percentile(end[body],3)
    # A trailing section longer than the lower half of an ear can
    # hang freely. A section wider than the ears can frame the face.
    drop=(base-tip)/size
    lower=(y<base)&(z<lo[2])
    if not 0.<drop<.75 or np.sum(lower.any(1))<8:return
    radius=np.abs(bounds[:,:,0]).max(axis=1).mean()
    width=np.percentile(abs(p[:,:,0][lower]),90)
    if width>radius:return
    # One vote per guide, independent of how often the guide is sampled.
    rear=inside[:,:,2]-z
    def outer(select):
        depth=np.max(np.where(select,rear,-np.inf),axis=1)
        valid=depth[np.isfinite(depth)]
        if len(valid)>=8:return np.percentile(valid,93)
    bulk=outer((abs(y-hi[1])<.24*size)&(z<lo[2]))
    hem=outer(lower)
    if bulk is None or hem is None or bulk<=0:return
    # Retain a layer where the hair leaves its last roots. A close crop
    # and a naturally tapered profile need no extra compression.
    layer=min(.12*size,.34*bulk)
    if hem<=layer:return
    blend=ramp(.75,.50,drop)*ramp(1.,.75,width/radius)
    support=blend*ramp(layer,2.*layer,hem)
    amount=support*(1.-layer/hem)
    if amount<=.0:return
    return dict(earMm=size,earTopMm=hi[1],rootsMm=base,endsMm=tip,
                depthMm=bulk,hemMm=hem,layerMm=layer,support=support,amount=amount)


def arc_length(p):
    return np.cumsum(np.linalg.norm(np.diff(p,axis=1,prepend=p[:,:1]),axis=2),axis=1)


def match_fall(p,note,rear,protected):
    """Shorten an isolated return below a descending neighbourhood.

    Use whole guides to vote. Shorter guides with more samples per mm
    carry no extra weight. Do not straighten a field of real curls or
    extrapolate across a parting. A measured tuft can vote but cannot
    itself be shortened.
    """
    from scipy.spatial import cKDTree
    from hair_guides import sample as path_at
    ear,at,last=note['earMm'],note['rootsMm'],note['endsMm']
    layer=note['layerMm']
    low=p[:,:,1].argmin(1)
    tip=p[np.arange(len(p)),low]
    y=tip[:,1]
    rise=p[:,-1,1]-y
    below=(y<at)&(tip[:,2]<rear)
    straight=below&(rise<=layer/8.)
    turned=below&~straight&~protected
    if not turned.any() or straight.sum()<8:return
    distance=arc_length(p)
    pivot=distance[np.arange(len(p)),low]
    length=distance[:,-1]
    tree=cKDTree(tip[straight,:2])
    d,idx=tree.query(tip[:,:2],k=8)
    supporters=tree.query_ball_point(tip[:,:2],2.*layer,return_length=True)
    total=cKDTree(tip[below,:2]).query_ball_point(tip[:,:2],2.*layer,return_length=True)
    candidates=turned&(d[:,-1]<2.*layer)&(2*supporters>total)&(pivot>layer)
    strength=note['support']*ramp(layer/8.,layer,rise)*ramp(0,layer,at-y)*ramp(layer,2.*layer,pivot)
    trim=np.maximum(0.,length-pivot-layer/8.)*strength
    ids=np.flatnonzero(candidates&(trim>0.))
    if not len(ids):return
    fraction=1.-trim[ids]/length[ids]
    q=path_at(p[ids],np.linspace(0.,1.,p.shape[1])[None,:]*fraction[:,None])
    # Match the depth continuously along the old path. A single terminal
    # estimate cannot remove a loop higher up the strand. Limit the
    # temporary array to a few guides even on a dense groom.
    guides=p[straight]
    level=.5*(at+last)
    for begin in range(0,len(ids),16):
        batch=slice(begin,begin+16)
        guides_here=guides[idx[ids[batch]]]
        group=q[batch]
        delta=guides_here[:,:,None,:,1]-group[:,None,:,None,1]
        near=np.argmin(abs(delta),axis=3)
        depth=np.take_along_axis(guides_here[:,:,:,2],near,axis=2)
        shift=np.median(depth,axis=1)-group[:,:,2]
        shift=gaussian_filter1d(shift,p.shape[1]/20.,axis=1,mode='nearest')
        weight=ramp(0,.2*ear,arc_length(group))*ramp(at+.2*ear,level,group[:,:,1])
        group[:,:,2]+=np.clip(shift,-2.*layer,2.*layer)*weight*strength[ids[batch],None]
    p[ids]=q
    return dict(adjusted=len(ids),removedMm=round(float(trim[ids].max()),4))


def shorten(p,amount,span=None):
    """Keep the original bends up to the cut. Ease along the existing path."""
    from hair_guides import sample as path_at
    distance=arc_length(p)
    total=distance[:,-1:]
    # Each follower has its own reach. Leave at least two cut lengths
    # for the ease, so even the steepest smoothstep does not reverse.
    trim=np.minimum(amount[:,None],.5*total)
    if span is None:span=np.maximum(2.*trim,2.*total/(p.shape[1]-1))
    weight=ramp(np.maximum(span,1.e-6),0.,total-distance)
    along=(distance-weight*trim)/np.maximum(total,1.e-6)
    q=path_at(p,along)
    return np.where((weight>0.)[:,:,None],q,p)


def trim_followers(p,amount,note):
    """Space only followers that reach the same falling hem as their guide."""
    at=note['rootsMm']
    layer=note['layerMm']
    falling=p[:,-1,1]-p[:,:,1].min(1)<=layer/8.
    # Taper over the same region as the guide correction. A hard
    # stop at the lowest roots would bunch the ends on that plane.
    start=min(at+4.*layer,note['earTopMm'])
    move=amount*ramp(start,at,p[:,-1,1])
    ids=np.flatnonzero(falling&(move>0.))
    if len(ids):p[ids]=shorten(p[ids],move[ids])


def stagger(p,note,rear,protected,trim_mm=None):
    """Release pinched, unobserved ends by cutting along their own paths.

    At the hem, unrelated paths can be projected to the same point on the
    shell. A real lock is already close together before the last section.
    Compare these distances on the scale of the actual guide spacing.
    This only runs after the two-profile, short, untied nape checks.
    """
    from scipy.spatial import cKDTree
    from hair_guides import sample as path_at
    layer=note['layerMm']
    at=note['rootsMm']
    end=p[:,-1]
    distance=arc_length(p)
    length=distance[:,-1]
    low=(end[:,1]<at)&(end[:,2]<rear)
    falling=end[:,1]-p[:,:,1].min(1)<=layer/8.
    free=low&falling&~protected&(length>4.*layer)
    if not free.any() or low.sum()<8:return
    spacing=cKDTree(p[:,0]).query(p[:,0],k=2)[0][:,-1]
    gap=.5*min(layer,np.median(spacing))
    if gap<=1.e-5:return
    previous=path_at(p,(1.-4.*layer/np.maximum(length,1.e-6))[:,None])[:,0]
    pool=np.flatnonzero(low)
    tree=cKDTree(end[pool])
    strength=np.zeros(len(p))
    for i in np.flatnonzero(free):
        ids=pool[tree.query_ball_point(end[i],2.*gap)]
        if len(ids)<8:continue
        earlier=previous[ids]
        spread=np.median(np.linalg.norm(earlier-np.median(earlier,axis=0),axis=1))
        strength[i]=note['support']*ramp(gap,2.*gap,spread)*ramp(8.,24.,len(ids))
    ids=np.flatnonzero(strength>0.)
    if not len(ids):return
    # Give the shortest paths first pick. Use the root as a deterministic
    # tie-break, independent of how the guide array was assembled.
    ids=ids[np.lexsort((*p[ids,0].T,length[ids]))]
    step=np.linspace(0.,1.,25)
    reach=np.minimum(at-end[ids,1],2.*layer)*strength[ids]
    trim=reach[:,None]*(.5+.5*step)
    options=path_at(p[ids],1.-trim/length[ids,None])
    occupied=low&(strength==0.)
    tips=end.copy()
    chosen=np.empty(len(ids))
    for row,i in enumerate(ids):
        # Find space amongst fixed tips and those already placed. Prefer
        # the least shortening once there is room. No lateral displacement.
        delta=options[row,:,None,:]-tips[None,occupied,:]
        d2=np.sum(delta**2,axis=2)
        cost=np.sum(np.maximum(0.,1.-d2/gap**2)**2,axis=1)
        best=np.argmin(cost+step**2)
        tips[i]=options[row,best]
        chosen[row]=trim[row,best]
        occupied[i]=True
    p[ids]=shorten(p[ids],chosen,4.*layer)
    if trim_mm is not None:trim_mm[ids]=chosen
    return dict(adjusted=len(ids),removedMm=round(float(chosen.max()),4),
                spacingMm=round(float(gap*2.),4))


def follow_neck(p,note,rear,protected,walls,center):
    """Resolve the actual rear gap where a radial scalp ray misses the neck.

    Only trust short horizontal rays with an intersection in front of
    the fibre. Never pull a deep free curl through the head or clothes.
    The usual continuous collision solve still runs on the resulting paths.
    """
    ear,at,last=note['earMm'],note['rootsMm'],note['endsMm']
    _,y,z=p.transpose(2,0,1)
    use=(z<min(center,rear))&(y<at+ear*.5)&~protected[:,None]
    if not use.any():return 0.
    v=p[use]
    end=v.copy()
    end[:,2]=center
    first=np.full(len(v),np.inf)
    for wall in walls:
        ids,frac=wall.test(v,end)
        first=np.minimum(first,np.where(ids>=0,frac,np.inf))
    distance=np.where(np.isfinite(first),first,0.)*(center-v[:,2])
    offset=np.zeros(y.shape)
    excess=np.maximum(0.,distance-note['layerMm'])
    offset[use]=excess*ramp(ear*.77,ear*.43,distance)
    offset*=note['support']*ramp(at+.48*ear,last,y)
    shift=gaussian_filter1d(offset,p.shape[1]/26.,axis=1,mode='nearest')
    # A missing ray cannot inherit a displacement through smoothing.
    shift[~use]=0.
    shift[use]=np.minimum(shift[use],excess)
    shift*=ramp(0,ear*.26,arc_length(p))
    z+=shift
    return round(float(shift.max()),4)


def fit(s,p,views,stats,protected=None):
    if stats.get('gatheredRegions'):return
    bounds=s.ears.bounds
    support=open_ears(bounds,views)
    if support is None:return
    inside=s.surface(unit((p-s.center)/s.axes),True)
    note=survey(p,bounds,inside)
    if note is None:return
    ear,at,last=note['earMm'],note['earTopMm'],note['endsMm']
    x,y,z=p.transpose(2,0,1)
    cos=(s.center[2]-z)/np.maximum(.05*ear,np.hypot(s.center[2]-z,x))
    post=ramp(.18,.84,cos)
    # Bring the rear section around the skull as it turns towards the
    # neck. Shorten free ends less vertically to keep their downward fall.
    seat=ramp(at+.92*ear,at,y)
    taper=ramp(at+.32*ear,.5*(last+note['rootsMm']),y)
    strength=post*note['amount']*(seat*.36+taper*.64)
    free=p-inside
    slack=np.linalg.norm(free,axis=2)
    strength*=ramp(.0,.13*ear,slack)*ramp(.0,.07*ear,-free[:,:,2])
    displacement=free*strength[...,None]*[.73,.27,1.]
    displacement=gaussian_filter1d(displacement,p.shape[1]/48.,axis=1,mode='nearest')
    displacement*=ramp(0,ear*.23,arc_length(p))[...,None]
    # Transport the entire volume, including traced tips, into the new
    # scalp frame. Otherwise traced hairs float outside the compressed
    # mass. The second pass is restricted to unobserved, unpinned fibres.
    p-=displacement
    magnitude=np.linalg.norm(displacement,axis=2).max(1)
    report={k:round(float(v),4) for k,v in note.items()}
    report.update(clear=[round(v,4) for v in support],
                  guides=int((magnitude>.5).sum()),peakMm=round(float(magnitude.max()),4))
    stats['nape']=report
    if protected is None:return
    from hair_segments import Surface
    rear=bounds[:,0,2].mean()
    walls=[Surface(s.v,s.tri)]
    if s.contacts and s.contacts.outfit:walls.append(s.contacts.outfit)
    report['neckPeakMm']=follow_neck(p,note,rear,protected,walls,s.center[2])
    returns=match_fall(p,note,rear,protected)
    if returns:report['returns']=returns
    return note,rear,report


def finish(s,g,nape,protected):
    """Space the ends of the dressed locks without choosing new leaders."""
    from hair_segments import resolve
    note,rear,report=nape
    p=g.points
    original=p.copy()
    before=arc_length(p)[:,-1]
    trim=np.zeros(len(p))
    spacing=stagger(p,note,rear,protected|(g.release!=0),trim)
    if not spacing:return
    ids=np.flatnonzero(trim>0.)
    if not len(ids):return
    changed=p[ids]
    resolve(s,changed)
    p[ids]=changed
    # Short free tips respond less to wind, as in wardrobe fitting.
    ratio=np.minimum(1.,arc_length(changed)[:,-1]/before[ids])
    g.soft[ids]*=ratio**1.56
    g.tip_cut=trim
    g.uncut=original[ids]
    report['spacing']=spacing
