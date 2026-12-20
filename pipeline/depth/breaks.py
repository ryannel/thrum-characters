"""Identify under-sampled depth steps in an organised range surface."""
import numpy as np
from scipy import ndimage as ndi


def separate(q,t,n,cam,other,shape,reference):
    """Where the depth ramp disagrees with the measured slope, split
    the ramp into two one-sided extrapolations and release its interior.
    Keep every primary pixel supported by at least one incident face.
    """
    w,h=shape
    grid=np.full((h,w),np.nan,'f')
    nz=np.zeros_like(grid)
    x,y=q[:,:2].astype(int).T
    grid[y,x]=q[:,2]
    nz[y,x]=np.maximum(.1,n[:,2]/127.5-1)
    reverse=(other.R[0]@cam.R[2])>0
    if reverse:
        grid=grid[:,::-1]
        nz=nz[:,::-1]
    slope=1./(np.maximum(.1,nz)*cam.scale)
    excess=-np.diff(grid,axis=1)-slope[:,:-1]
    length=max(2,round(cam.scale*2))
    # A persistent excess of several samples cannot be a measured tangent.
    drop=np.nan_to_num(excess,nan=0.)
    # Estimate one coherent edge from a neighbourhood, not a row at
    # a time. Avoid splitting where the measurements are smoothly sloped.
    weight=ndi.gaussian_filter(np.maximum(0,drop),[length/2,length/3])
    peak=ndi.maximum_filter1d(weight,4*length+1,axis=1)
    # Continue a strong edge through weaker neighbours until its slope
    # falls back within sampling error.
    channel=weight>1/cam.scale
    connected=ndi.binary_propagation(weight>4/cam.scale,mask=channel)
    cuts=(weight==peak)&connected
    iy,ix=np.nonzero(cuts)
    # Guide the edge with the transition from a grazing surface to the
    # next front-facing surface. Average along the edge to reject texture.
    sm=ndi.gaussian_filter(nz,(length/2,length/4))
    rise=ndi.sobel(sm,axis=1)
    edge=[]
    region=np.zeros_like(grid,'f')
    before=grid.copy()
    for i,j in zip(iy,ix):
        k=min(j+2*length,w-1)
        if k>j:
            j+=np.argmax(rise[i,j:k])
        a,b=max(0,j-3*length),min(w-1,j+3*length)
        if not np.isfinite(grid[i,j:j+2]).all():
            continue
        edge.append((i,j))
        region[i,a:j+1]=1.
        left=grid[i,a:j+1]
        right=grid[i,j+1:b+1]
        g=np.cumsum(slope[i,a:j+1])
        left[:]=np.fmax.accumulate(left+g)-g
        g=np.cumsum(slope[i,j+1:b+1])
        far=np.fmin.accumulate(right[::-1])[::-1]
        right[:]=np.minimum(right,far+g*.1)
    # Couple the estimates in both image axes and use the same connected
    # foreground label for every vertex, including shared edges.
    from depth.rays import smooth_image
    finite=np.isfinite(before)
    label=ndi.gaussian_filter(region,length*.45)>.5
    strength=ndi.gaussian_filter1d(region,length,axis=0)
    strength=ndi.maximum_filter1d(strength,6*length+1,axis=1)
    strength=np.clip(strength*2.,0,1)
    blend=ndi.gaussian_filter((abs(grid-before)>.1).astype('f'),length*.75)
    for side in (True,False):
        valid=(region==side)&finite
        use=(label==side)&finite
        v=smooth_image(grid,valid,length*.55)
        conf=np.minimum(1,blend*3)
        grid[use]=before[use]+conf[use]*(v[use]-before[use])
    if edge:
        iy,ix=np.nonzero(label[:,:-1]&~label[:,1:]&finite[:,:-1]&finite[:,1:])
        if len(iy):
            match_boundary(grid,np.c_[iy,ix],cam,other,length,x,y,n,reference,reverse)
    grid=before+strength*(grid-before)
    out=q.copy()
    out[:,2]=(grid[:,::-1] if reverse else grid)[y,x]
    span=np.ptp(out[t,2],axis=1)
    split=span>32/cam.scale
    incidence=np.bincount(t[~split].ravel(),minlength=len(q))
    orphan=np.where(incidence==0)[0]
    if len(orphan):
        best=np.full(len(q),np.inf)
        np.minimum.at(best,t[split],span[split,None])
        keep=np.any((best[t]==span[:,None])&(incidence[t]==0),axis=1)
        split[keep]=False
    return out,split

def match_boundary(grid,edge,cam,other,length,x,y,n,reference,reverse):
    """Match the first part of the far sheet along its epipolar lines."""
    from raster import sample
    from base import unit
    normal=np.zeros((*grid.shape,3),'f')
    normal[y,x]=unit((n/127.5-1)*[-1,1,1])@cam.R@other.R.T
    i,j=np.array(edge).T
    r=np.arange(1,length*6+1)
    col=np.minimum(grid.shape[1]-1,j[:,None]+r)
    row=np.broadcast_to(i[:,None],col.shape)
    px=grid.shape[1]-1-col if reverse else col
    z=grid[row,col]
    obj=normal[row,px]
    valid=np.isfinite(z)&(col<grid.shape[1]-1)
    uv=other.project(cam.unproject(np.stack((px,row,np.nan_to_num(z)),axis=2)))
    direction=(other.R@cam.R[2])[:2]*other.scale*[1,-1]
    taper=np.exp(-.5*(r/(length*2))**2)
    offsets=np.linspace(-1.5,1.5,65)*length
    # Distances to the outer support in the turn direction, in pixels.
    have=np.any(reference,axis=2)
    cols=np.where(have,np.arange(have.shape[1]),-1)
    rim=(np.max(cols,axis=1) if not reverse else -np.argmax(have,axis=1))
    rowid=np.rint(uv[...,1]).astype(int).clip(0,len(rim)-1)
    room=np.maximum(0,rim[rowid]-uv[...,0]*(-1 if reverse else 1))
    # Limit large requests near the outline. Maintain clearance, tapered
    # to zero at a point already on the outline.
    limit=np.where(valid,room/np.linalg.norm(direction),0.)
    def constrained(shift):
        motion=shift*taper
        return np.where(motion<0,limit*np.expm1(np.minimum(0,motion)/np.maximum(limit,.01)),motion)
    costs=[]
    for shift in offsets:
        displaced=uv[...,:2]+direction*constrained(shift)[...,None]
        target=sample(reference,displaced)
        loss=1.-np.sum(obj*target,axis=2)
        # Only the outermost branch is visible at a given coordinate.
        u=displaced[...,0]*(-1 if reverse else 1)
        ends=np.minimum.accumulate(np.where(valid,u,np.inf)[:,::-1],axis=1)[:,::-1]
        with np.errstate(invalid="ignore"):
            width=np.diff(ends,axis=1,append=ends[:,-1:])
        width=np.where(np.isfinite(width),width,0.)
        energy=np.sum(np.where(valid,np.minimum(.75,loss)*width,0.),axis=1)
        costs.append(energy+.008*(shift/length)**2*taper.sum())
    # Neighbouring scan lines must agree on moving the edge.
    from scipy.spatial import cKDTree
    near=cKDTree(edge).sparse_distance_matrix(cKDTree(edge),length*2,output_type='coo_matrix')
    near.data=np.exp(-.5*(near.data/length)**2)
    field=near.tocsr()
    # Pool agreement over a connected boundary before choosing a shift.
    from scipy.sparse.csgraph import connected_components
    count,labels=connected_components(field,directed=False)
    score=np.array(costs).T
    pooled=np.zeros((count,len(offsets)))
    np.add.at(pooled,labels,score)
    choice=offsets[np.argmin(pooled,axis=1)][labels]
    move=(field@choice)/np.asarray(field.sum(axis=1)).ravel()
    # Respect the cropped outer extent after pooling nearby decisions.
    # Fade out the correction at the ends of the edge.
    density=np.asarray(field.sum(axis=1)).ravel()
    move*=np.clip((density/length-1.)/1.,0.,1.)
    grid[row,col]+=constrained(move[:,None])

def extend_far_edge(q,t,n,split,*,recess=0.):
    """Continue the rear surface under a one-pixel foreground lip.

    A row of removed triangles leaves cracks between native centres. Give
    the far surface the same subpixel footprint, without interpolating
    across the depth discontinuity. Reuse its original normal samples.
    """
    if not split.any():
        return q,t,n
    faces=t[split]
    # The far end of each split face supplies its continuation depth.
    depth=q[faces,2]
    remote=depth.min(1)
    triangle=faces.copy()
    near=depth>remote[:,None]
    ids=faces[near]
    added=q[ids].copy()
    added[:,2]=np.broadcast_to(remote[:,None],faces.shape)[near]-recess
    triangle[near]=np.arange(len(ids))+len(q)
    return np.vstack((q,added)),np.vstack((t[~split],triangle)),np.vstack((n,n[ids]))
