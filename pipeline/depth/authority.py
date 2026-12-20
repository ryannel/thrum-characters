"""Append only geometry hidden behind the first scan. No shader masks."""
import numpy as np
import cv2
from raster import raster
from depth.relief import mesh
from depth.rays import smooth_image


def boundary(q,t,frame=None,*,cuts=None):
    """Exterior and cut edges of an organised range image."""
    # Only exterior edges are needed. Work in strips to avoid duplicating
    # millions of interior edges when the input is a regular pixel grid.
    x,y=np.int32(q[:,:2]).T
    h,w=y.max()+2,x.max()+2
    ix=np.full((h,w),-1,np.int32)
    ix[y,x]=np.arange(len(q))
    cells=(ix[:-1,:-1]>=0)&(ix[1:,1:]>=0)&(ix[:-1,1:]>=0)&(ix[1:,:-1]>=0)
    if 2*cells.sum()!=len(t):
        raise ValueError('Expected an intact organized scan')
    edges=[]
    for axis in (0,1):
        border=np.diff(np.pad(cells.astype('i'),((1,1),(1,1))),axis=axis)
        j,i=np.nonzero(border)
        j-=axis
        i-=1-axis
        edges.append(np.c_[ix[j,i],ix[j+axis,i+1-axis]])
    edges=np.vstack(edges)
    if cuts is not None and len(cuts):
        # The boundary of the retained grid is its old perimeter XOR
        # the boundary of the removed triangles. Project the actual cut,
        # not an interpolated ramp stretching between unrelated sheets.
        sides=np.vstack([edges,cuts[:,[0,1]],cuts[:,[1,2]],cuts[:,[0,2]]])
        a,b=np.sort(np.int64(sides),axis=1).T
        code,count=np.unique(a*len(q)+b,return_counts=True)
        code=code[count%2>0]
        if not len(code):return np.empty((0,2),dtype=np.int32)
        edges=np.column_stack(divmod(code,len(q)))
    assert edges.min()>=0
    if frame is not None:
        # A crop edge gives no evidence that the object continues there.
        border=(q[:,:2]<=1)|(q[:,:2]>=np.asarray(frame)-2)
        edges=edges[~np.any(border[edges].all(axis=1),axis=1)]
    return edges


def curtain(q,t,front,other,size,reach,frame=None,*,cuts=None):
    """Sweep the perimeter of a front depth grid away from the viewer.

    The nearest intersection with that ruled surface is an upper bound
    on a new ray entering the shadow of the front scan. Concavities are
    checked again in the front camera after triangulation.
    """
    edges=boundary(q,t,frame,cuts=cuts)
    if not len(edges):return np.full(size[::-1],-10000.,np.float32)
    idx,edge=np.unique(edges.ravel(),return_inverse=True)
    a,b=edge.reshape(-1,2).T
    n=len(idx)
    tri=np.vstack([np.c_[a,b,b+n],np.c_[a,b+n,a+n]])
    rim=front.unproject(q[idx])
    p=np.vstack([rim,front.unproject(q[idx]-[0.,0.,reach])])
    from .section import raster_camera
    return raster_camera(other,other.project(p),tri,*size)[2]


def hidden_patch(q,t,front,other,z,mask,span,*,frame=None,split=None,normal=None):
    """Select fresh rays, then solve their depth inside the front silhouette."""
    size=mask.shape[::-1]
    projected=other.project(front.unproject(q))
    incoming=raster(projected,t if split is None else t[~split],*size)[2]
    bound=curtain(q,t,front,other,size,span*3.,frame)
    if split is not None and split.any():
        released=raster(projected,t[split],*size)[2]
        bound=np.maximum(bound,released)
    # The front image ends at its sensor boundary. A measured point in
    # the next image may extend beyond a cropped edge. Use its own depth
    # there instead of extrapolating the last row of the previous image.
    outside=np.zeros_like(mask)
    if frame is not None:
        y,x=np.nonzero(mask&(incoming<=-9999))
        projection=front.project(other.unproject(np.c_[x,y,z[y,x]]))[:,:2]
        lo=q[:,:2].min(axis=0)<=0
        hi=q[:,:2].max(axis=0)>=np.asarray(frame)-1
        beyond=((projection<0)&lo)|((projection>np.asarray(frame)-1)&hi)
        outside[y,x]=np.any(beyond,axis=1)
    swept=(bound>-9999)|outside
    seen=incoming>-9999
    # Overlap the two sheets by two samples, wholly behind the original.
    fresh=mask&~seen&swept
    support=mask&cv2.dilate(fresh.astype('uint8'),np.ones((5,5),'uint8')).astype(bool)&(seen|swept)
    upper=np.maximum(incoming,bound)
    # A setback of two front pixels keeps finite-precision edge crossings
    # away from the outline. Spend this margin in depth along new rays.
    tangent=np.linalg.norm(front.R[:2]@other.R[2])
    if tangent<1.e-4 or front.R[2]@other.R[2]<=0:
        raise ValueError('Need a distinct adjacent camera')
    clearance=2./(front.scale*tangent)
    ceiling=np.where(outside,z,upper-clearance)
    # Continue the shadow bound across the overlap. Otherwise a single
    # edge triangle can jump from the new layer to a much nearer one,
    # get clipped in the first camera and leave a crack in the second.
    if split is not None and split.any():
        release=(released>-9999)&fresh
        near=cv2.erode(np.float32(np.where(release,ceiling,np.inf)),np.ones((5,5),'uint8'))
        ceiling=np.where(support&seen,np.minimum(ceiling,near-2./(other.scale*tangent)),ceiling)
    # Blend the required recession over the patch. Never move a point
    # across its own upper bound. No local changes to image coordinates.
    correction=np.maximum(0,z-ceiling)
    sigma=span*.045*other.scale
    broad=smooth_image(correction,support,sigma)
    rounded=(broad+correction+np.hypot(broad-correction,span*.025))*.5
    depth=z-rounded
    # Propagate the observed depth discrepancy at the join into the new
    # strip. The constraint is one-sided. Do not protrude through the
    # front silhouette even where a continuous join is infeasible.
    edge=support&seen
    if edge.any():
        correction=incoming-depth
        distance=cv2.distanceTransform((~seen).astype('uint8'),cv2.DIST_L2,5)
        extension=np.zeros_like(depth)
        for radius in (sigma*2,sigma,sigma*.25,2.):
            weight=np.exp(-.5*(distance/radius)**2)
            offset=smooth_image(correction,edge,radius)
            extension+=weight*(offset-extension)
        depth=np.minimum(ceiling,depth+extension)
    # The far end of an extrusion is unknown. Refuse a distant background
    # rather than turn it into long spikes.
    if outside.any():
        y,x=np.nonzero(outside)
        # At a sensor crop there is no silhouette constraint. Use only
        # the measured range difference, never a displaced shadow bound.
        bias=smooth_image(incoming-z,edge,sigma)
        trial=z[y,x]+bias[y,x]*np.exp(-.5*(distance[y,x]/sigma)**2) if edge.any() else z[y,x]
        p=front.project(other.unproject(np.c_[x,y,trial]))[:,:2]
        safe=np.any(((p<0)&lo)|((p>np.asarray(frame)-1)&hi),axis=1)
        depth[y,x]=np.where(safe,trial,z[y,x])
    support&=(np.abs(depth-z)<=span*1.5)
    if normal is not None and support.any():
        from depth.relief import integrate
        # The lowest-error map match is not necessarily a good surface.
        # Integrate slopes on the new samples, then project back into the
        # admissible interval. Hold the overlap and cropped edge fixed.
        valid=support&~outside
        if valid.any():
            # Preserve the solved join and spend the slope correction
            # gradually with distance into the newly measured surface.
            distance=cv2.distanceTransform((~seen).astype('uint8'),cv2.DIST_L2,5)
            freedom=np.clip((distance-2.)/(span*.02*other.scale),0.,1.)
            for length in (span*.055,span*.02):
                candidate=integrate(depth,normal,valid,other.scale,length,edge_scale=4/other.scale)
                use=valid&fresh
                change=freedom[use]*(candidate[use]-depth[use])
                depth[use]=np.minimum(ceiling[use],depth[use]+change)
    v,tri=mesh(depth,support,other)
    return np.float32(front.project(v)),tri,support,dict(
        originalHits=int((mask&seen).sum()),newRays=int(fresh.sum()),
        unreachable=int((mask&~seen&~swept).sum()),margin=clearance,
        recessionMm=np.percentile((z-depth)[support],[50,95,100]).tolist() if support.any() else [])


def assert_locked(q,t,n,merged,indices,colors,size):
    for before,after in [(q,merged),(t,indices),(n,colors)]:
        if before.tobytes()!=after[:len(before)].tobytes():
            raise ValueError('Changed locked data')
    h,b,d=raster(q,t,*size)
    hh,bb,dd=raster(merged,indices,*size)
    report=dict(pixels=int(h.size),hits=int((h>=0).sum()),added=int(((h<0)&(hh>=0)).sum()),
                lost=int(((h>=0)&(hh<0)).sum()),changedTriangle=int((h!=hh).sum()),
                changedDepth=int((d!=dd).sum()),changedBarycentric=int(np.any(b!=bb,axis=2).sum()))
    if any(v for k,v in report.items() if k not in ('pixels','hits')):
        raise ValueError(report)
    return report



def continuation(q,t,colors,front,other,observed,span):
    """Transport overlap disagreement into the newly exposed strip.

    Apply one continuous object-space normal per vertex. A screened solve
    decays the boundary discrepancy into the new scan. Ignore empty normal
    codes and use the registered oblique direction away from the boundary.
    """
    from raster import interp
    from base import unit
    hit,bar,_=raster(other.project(front.unproject(q)),t,*observed.shape[1::-1])
    seen=hit>=0
    edge=seen & ~cv2.erode(seen.astype('uint8'),np.ones((5,5),'uint8')).astype(bool)
    valid=np.any(observed!=0,axis=2)
    edge &= valid
    normal=unit((interp(colors,t,hit[edge],bar[edge])/127.5-1)*[-1,1,1])@front.R@other.R.T
    residual=np.zeros_like(observed)
    residual[edge]=normal-observed[edge]
    # Spread the low frequency discrepancy, preserving oblique detail.
    length=span*.024*other.scale
    distance=cv2.distanceTransform((~seen).astype('uint8'),cv2.DIST_L2,5)
    delta=np.zeros_like(residual)
    for r in (1.,.42,.12):
        sigma=length*r
        mass=cv2.GaussianBlur(edge.astype('f'),(0,0),sigma)
        corr=cv2.GaussianBlur(residual,(0,0),sigma)/np.maximum(mass[...,None],1.e-6)
        wt=np.minimum(1,mass*sigma*4)*np.exp(-distance**2/(2*sigma**2))
        delta+=wt[...,None]*(corr-delta)
    # Keep high contrast detail where a neighbouring sample belongs to
    # a different surface. Only continue broad and compatible changes.
    limit=.18+.24*np.exp(-distance**2/(2*(length*.30)**2))
    delta/=np.maximum(1.,np.linalg.norm(delta,axis=2,keepdims=True)/limit[...,None])
    return unit(observed+delta)

