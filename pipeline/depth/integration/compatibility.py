"""Necessary conditions for a set of depths and incident plane normals.

The rays are fixed. Every tested step must be an actual mesh edge. Both
endpoints must agree with the normal of every triangle sharing the edge.
These are stronger requirements than a first-hit raster comparison.
"""
import numpy as np

from . import ray_height


STEPS = ((0,1),(1,0),(1,1),(1,-1))


def links(mask, triangles):
    """Undirected one-cell edges in the row-major block of primary vertices.

    Do not infer adjacency from the pixels. A cut, a missing sample or a
    split edge can invalidate the plane argument.
    """
    if mask.dtype!=bool or mask.ndim!=2 or triangles.ndim!=2 or triangles.shape[1]!=3 or (
            triangles.dtype.kind not in "iu" or np.any(triangles<0)):
        raise ValueError("Check ray mask and triangle indices")
    y,x = np.nonzero(mask)
    out = np.zeros(mask.shape+(len(STEPS),),bool)
    for a,b in zip(triangles.T,triangles[:,[1,2,0]].T):
        direct = (a<len(y))&(b<len(y))
        i,j = np.minimum(a[direct],b[direct]),np.maximum(a[direct],b[direct])
        dy,dx = y[j]-y[i],x[j]-x[i]
        for k,step in enumerate(STEPS):
            first = i[(dy==step[0])&(dx==step[1])]
            out[y[first],x[first],k] = True
    return out


def bounds(camera, a, b, na, nb, *, degrees, span):
    """Enclose the change in log height along each directed edge in pixels.

    In camera coordinates the chord is a positive multiple of e + t*r,
    where t=(zb-za)/(1-k*za). If m is a unit plane normal perpendicular
    to it, then m.p >= cos(angle) for any convex combination p of the two
    unit readings. Project p onto the plane perpendicular to the chord.
    Its squared length must be at least cos(angle)^2. Intersect the three
    necessary quadratic inequalities below. At grazing incidence a
    non-convex constraint is left out, which only widens the enclosure.
    """
    if (a.shape!=b.shape or a.shape!=(len(a),2) or na.shape!=nb.shape or na.shape!=(len(a),3)
            or not 0<=degrees<90 or not 0<=span<np.inf or not np.isfinite(a).all()
            or not np.isfinite(b).all() or np.any(np.all(a==b,axis=1))):
        raise ValueError("Check paired rays, directions and angular tolerance")

    def unit(n):
        length = np.linalg.norm(n.astype(float),axis=1)
        if not np.all(np.isfinite(length)&(length>0.)):
            raise ValueError("Need nonzero finite directions")
        return n/length[:,None]

    def dot(u,v):
        return np.einsum("ij,ij->i",u,v)

    p,q = unit(na),unit(nb)
    k = camera.inverse_distance
    r = np.column_stack(((b-camera.center)*[-1.,1.]*k/camera.scale,np.ones(len(b))))
    e = np.column_stack(((b.astype(float)-a)*[1.,-1.]/camera.scale,np.zeros(len(a))))
    v,w,u = dot(r,r),dot(r,e),dot(e,e)
    allowed = np.cos(np.deg2rad(degrees))**2
    # Global extremes of the measured intervals give finite initial limits.
    # This avoids imposing an arbitrary bound on the depth of a chord.
    floor,ceiling = ray_height.decode(camera,np.array([-span,span],float))
    lo,hi = np.full(len(a),floor),np.full(len(a),ceiling)
    empty = np.zeros(len(a),bool)
    for n in (p,q,(p+q)*.5):
        budget = dot(n,n)-allowed+1.e-13
        empty |= budget<0.
        s,t = dot(n,r),dot(n,e)
        A,B,C = s*s-budget*v,s*t-budget*w,t*t-budget*u
        bounded = A>1.e-10
        radius = np.sqrt(np.maximum(B*B-A*C,0.))
        left = (-B-radius)/np.maximum(A,1.e-10)
        right = (-B+radius)/np.maximum(A,1.e-10)
        lo[bounded] = np.maximum(lo,left)[bounded]
        hi[bounded] = np.minimum(hi,right)[bounded]
    empty |= lo>hi+1.e-10
    low = ray_height.encode(camera,np.clip(lo,floor,ceiling))
    high = ray_height.encode(camera,np.clip(hi,floor,ceiling))
    # Keep an explicit empty flag. Summing reversed intervals with wide
    # intervals on a neighbouring edge would otherwise mask a contradiction.
    return low,high,empty


def paths(camera, lower, upper, normals, valid, edges, *, degrees=5., steps=16):
    """Count a conservative set of vertex-disjoint incompatible paths.

    Exclude rays with disjoint depth intervals before calling. Visit the
    shortest paths first, breaking ties by direction and row-major order.
    End constraints and edge constraints are tested in the same log units.
    A passing test is inconclusive. A failure requires at least one miss.
    """
    if (lower.ndim!=2 or lower.shape!=upper.shape or valid.shape!=lower.shape or valid.dtype!=bool
            or normals.shape!=lower.shape+(3,) or edges.shape!=lower.shape+(4,) or edges.dtype!=bool
            or not isinstance(steps,int) or steps<1 or not valid.any()
            or np.any(lower[valid]>upper[valid])):
        raise ValueError("Check supported intervals and edge map")
    h,w = valid.shape
    L,U = np.zeros((2,valid.size))
    L[valid.ravel()] = ray_height.encode(camera,lower[valid].astype(float))
    U[valid.ravel()] = ray_height.encode(camera,upper[valid].astype(float))
    span = U[valid.ravel()].max()-L[valid.ravel()].min()
    total = singles = 0
    candidates = []
    for k,(dy,dx) in enumerate(STEPS):
        y,x = np.nonzero(edges[:,:,k]&valid)
        if (np.any(y+dy>=h) or np.any(x+dx>=w) or np.any(x+dx<0)):
            raise ValueError("An edge leaves the chart")
        live = valid[y+dy,x+dx]
        y,x = y[live],x[live]
        if not len(x):
            continue
        step = dy*w+dx
        start = y*w+x
        total += len(x)
        xy = np.column_stack((x,y))
        low,high,empty = bounds(camera,xy,xy+[dx,dy],normals[y,x],normals[y+dy,x+dx],
                                degrees=degrees,span=span)
        singles += int(empty.sum())
        candidates.append((1,k,step,start[empty]))
        # There is no need to test a longer path containing an already
        # incompatible edge. It cannot add another disjoint certificate.
        links_ok = np.zeros(L.size,bool)
        increments = np.zeros((2,L.size))
        keep = start[~empty]
        links_ok[keep] = True
        increments[:,start] = low,high
        lo,hi = np.zeros((2,len(keep)))
        for length in range(1,steps+1):
            if not len(keep):
                break
            prev = keep+(length-1)*step
            live = links_ok[prev]
            keep = keep[live]
            a,b = increments[:,prev[live]]
            lo,hi = lo[live]+a,hi[live]+b
            end = keep+length*step
            bad = (L[end]-U[keep]>hi+1.e-9)|(U[end]-L[keep]<lo-1.e-9)
            candidates.append((length,k,step,keep[bad]))
            if length==1:
                singles += int(bad.sum())
            keep,lo,hi = keep[~bad],lo[~bad],hi[~bad]

    used = np.zeros(L.size,bool)
    counts = np.zeros(steps,int)
    for length,k,step,rows in sorted(candidates,key=lambda row:row[:2]):
        for i in rows[~used[rows]&~used[rows+length*step]]:
            active = used[i:i+length*step+1:step]
            if not active.any():
                active[:] = True
                counts[length-1] += 1
    return dict(points=int(valid.sum()),edges=total,impossibleEdges=singles,
                disjoint=int(counts.sum()),byLength=counts.tolist(),occupied=int(used.sum()))
