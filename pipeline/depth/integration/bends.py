"""Restore bends on a registered close-up without crossing either depth interval.

Use only the first whole frame, its repeated depths and one registered
direction grid. A second crop is reserved for measurement on the export.
"""
from dataclasses import dataclass

import numpy as np
from scipy import ndimage, sparse
from scipy.sparse.linalg import cg

from ..rays import face_geometry
from . import projective, range_shift, relief, pinned, hinges


@dataclass(frozen=True)
class Options:
    screen: float = .05
    body: float = 4.
    depth: float = 1.
    bend: float = .4
    flat: float = .25
    quiet: float = .03
    interval: float = .001
    stop: float = 24.
    close: float = 0.
    change: float = 0.
    chord: float = 0.

    def __post_init__(self):
        if (not all(np.isfinite(v) for v in vars(self).values()) or
                min(self.screen,self.interval,self.bend)<=0. or
                min(self.body,self.close,self.change,self.chord)<0. or
                not 0.<=self.flat<1. or not 0.<=self.quiet<1. or not 0.<=self.depth<=1. or not 0.<self.stop<90.):
            raise ValueError("Check measurement weights and depth interval")


def sample(field,xy):
    coord = xy[:,::-1].T
    return np.stack([ndimage.map_coordinates(x,coord,order=1,mode="nearest")
                     for x in np.moveaxis(field,2,0)],axis=1)


def activity(camera,field,inside,mid,bend):
    """Slope changes two crop samples either side, with a separate validity channel."""
    y,x = np.nonzero(inside)
    slope,valid = relief.derivatives(camera,np.column_stack([x,y]),field[y,x])
    direction = np.zeros(field.shape)
    direction[y,x,:2] = slope*camera.scale
    direction[y,x,2] = valid
    centre = sample(direction,mid)[:,2]>.5
    strength = np.zeros(len(mid))
    for delta in ((2,0),(0,2)):
        a,b = (sample(direction,mid+sign*np.array(delta)) for sign in (-1,1))
        ok = centre&(a[:,2]>.5)&(b[:,2]>.5)
        strength = np.maximum(strength,np.where(ok,np.linalg.norm(a[:,:2]-b[:,:2],axis=1),0.))
    return strength**2/(strength**2+bend**2)


def windows(camera,z,measured,first,repeat,interval):
    """Keep earlier matches to both depths, even when either is close to its limit."""
    lo,hi = np.maximum(first,repeat)-interval,np.minimum(first,repeat)+interval
    use = measured&(lo<=z)&(z<=hi)
    lower,upper = np.full(len(z),-np.inf),np.full(len(z),np.inf)
    initial = projective.coordinates(camera,z[use])
    lower[use] = projective.coordinates(camera,lo[use])-initial
    upper[use] = projective.coordinates(camera,hi[use])-initial
    return lower,upper,use


def solve_bounds(matrix,rhs,lower,upper):
    """Repeat the sparse solve for all free neighbours whenever an active bound changes."""
    n = len(rhs)
    if (rhs.shape!=(n,) or not n or matrix.shape!=(n,n) or lower.shape!=(n,) or
            upper.shape!=(n,) or (lower>0).any() or (upper<0).any() or
            np.isnan(lower).any() or np.isnan(upper).any() or not np.isfinite(rhs).all() or
            not np.isfinite(matrix.data).all() or (matrix.diagonal()<=0.).any()):
        raise ValueError("Check displacement constraints")
    side = np.zeros(n,np.int8)
    state = np.zeros(n)
    for step in range(24):
        active = side==0
        if active.any():
            B = matrix[active][:,active].tocsr() if step else matrix
            value = rhs[active]-matrix[active][:,~active]@state[~active] if step else rhs
            result,status = cg(B,value,M=sparse.diags(1./B.diagonal()),rtol=1.e-7,maxiter=1100)
            if status or not np.isfinite(result).all():
                raise ValueError("Displacement solve did not converge")
            state[active] = result
        low,high = active&(state<lower),active&(state>upper)
        release = (matrix@state-rhs)*side>1.e-6
        if not (low|high|release).any():
            return state
        side[low],side[high],side[release] = -1,1,0
        state[low],state[high] = lower[low],upper[high]
    raise ValueError("Unresolved active constraints")


def angle(a,b):
    return np.degrees(np.arccos(np.einsum("ij,ij->i",a,b).clip(-1.,1.)))


def normal_terms(coeff,start,faces,planes,area,target,distance,opt):
    """Match directions and their change across a shared edge in the same solve.

    Linearise the normal of each actual plane at the incoming height.
    Use the difference of the two residuals, not the difference of the
    two mesh normals alone. A matching crease has zero residual.
    """
    n = len(start)
    _,length = projective.normals(coeff,start[faces])
    component = np.einsum("ni,nij->nj",planes,coeff)
    jacobian = (coeff-planes[:,:,None]*component[:,None,:])/length[:,None,None]
    *_,a,b = hinges.pairs(faces,n)
    valid = distance>=4.
    miss = angle(planes,target)
    tone = valid*area*opt.close/(1.+(miss/22.)**4)
    turn = angle(target[a],target[b])
    weight = opt.change*np.minimum(area[a],area[b])*(valid[a]&valid[b])
    reach = np.clip((distance-1.)/6.,0.,1.)
    weight *= reach[a]*reach[b]/(1.+(turn/6.)**2)
    weight /= 1.+(np.maximum(miss[a],miss[b])/30.)**4
    active = weight>0
    a,b,w = a[active],b[active],weight[active]
    matrix = sparse.csr_matrix((n,n))
    rhs = np.zeros(n)
    for i in range(3):
        J = sparse.csr_matrix((jacobian[:,i].ravel(),faces.ravel(),np.arange(0,faces.size+1,3)),
                              shape=(len(faces),n))
        D = J[a]-J[b]
        residual = target[:,i]-planes[:,i]
        matrix += D.T@D.multiply(w[:,None])+J.T@J.multiply(tone[:,None])
        rhs += D.T@(w*(residual[a]-residual[b]))+J.T@(tone*residual)
    return matrix,rhs


def assemble(cam,chart,faces,planes,field,inside,normal,measured,first,repeat,scale,opt):
    """Use a separate direction constraint for every incident original ray."""
    n = len(chart)
    xy,z = chart[:,:2],chart[:,2]
    h,w = field.shape[:2]
    if (not n or chart.shape!=(n,3) or planes.shape!=faces.shape or field.shape!=(h,w,3)
            or inside.shape!=(h,w) or inside.dtype!=bool or normal.shape!=(n,3)
            or any(t.shape!=(n,) for t in (first,repeat,measured)) or measured.dtype!=bool
            or not measured.any() or not inside.any() or not 0.<scale<np.inf or cam.offset[2]
            or not all(np.isfinite(t).all() for t in (field,planes,chart,normal[measured],
                                                       first[measured],repeat[measured]))):
        raise ValueError("Check the registered close-up and original observations")
    mid = xy[faces].mean(axis=1)
    coeff,area = projective.coefficients(xy,faces,cam)
    start = projective.coordinates(cam,z)
    gradient = np.einsum("ijk,ik->ij",coeff[:,:2],start[faces])
    local = relief.unit(sample(field,mid).astype(float))
    slope,valid = relief.derivatives(cam,mid,local)
    # Convert d(log height) to d(inverse depth) at the current triangle centre.
    slope *= np.mean(cam.scale+start[faces]*cam.inverse_distance,axis=1)[:,None]
    target = slope*[-1.,1.]
    distance = ndimage.map_coordinates(ndimage.distance_transform_edt(inside),mid[:,::-1].T,
                                       order=1,mode="nearest")
    bend = activity(cam,field,inside,mid,opt.bend)
    influence = valid*np.clip((distance-1.)/8.,0.,1.)/(1.+(angle(planes,local)/26.)**4)
    lift = (influence*bend)[:,None]*(target-gradient)
    rows,slot = np.nonzero(measured[faces])
    index = faces[rows,slot]
    desired = normal[index].astype(float)
    prior = angle(planes[rows],desired)
    if not np.allclose(np.linalg.norm(desired,axis=1),1.,atol=.00001):
        raise ValueError("Check whole-body directions")
    force = opt.flat+(1.-opt.flat)*bend
    gain = force[rows]*opt.body/(1.+(prior/7.)**4)
    projection = np.eye(3)-desired[:,:,None]*desired[:,None,:]
    G = projection@coeff[rows]
    bias = -(np.einsum("ijk,ik->ij",G,start[faces[rows]])+projection[:,:,2])
    H = (coeff[:,:2].transpose(0,2,1)@coeff[:,:2])*area[:,None,None]
    q = np.einsum("ikj,ik->ij",coeff[:,:2],lift)*area[:,None]
    np.add.at(H,rows,(G.transpose(0,2,1)@G)*(gain*area[rows])[:,None,None])
    np.add.at(q,rows,np.einsum("ikj,ik->ij",G,bias)*(gain*area[rows])[:,None])
    i,j = (np.broadcast_to(z,H.shape).ravel() for z in (faces[:,:,None],faces[:,None,:]))
    rhs = np.bincount(faces.ravel(),weights=q.ravel(),minlength=n)
    weight = opt.screen*(pinned.area_weighted(faces,area,n)+4*measured)
    move,confidence = range_shift.pressure((first[measured]-z[measured])*scale,
                                           (repeat[measured]-z[measured])*scale,range_shift.Options())
    emphasis = np.zeros(n)
    np.maximum.at(emphasis,faces.ravel(),np.repeat(force,3))
    rhs[measured] += weight[measured]*emphasis[measured]*opt.depth*move*confidence*cam.scale/scale
    system = sparse.csr_matrix((H.ravel(),(i,j)),shape=(n,n))+sparse.diags(weight)
    if opt.close or opt.change:
        matrix,force = normal_terms(coeff,start,faces,planes,area,local,distance,opt)
        system += matrix
        rhs += force
    if opt.chord:
        edges = relief.boundary_edges(faces,n)
        C,values = relief.chords(cam,chart,faces,field*inside[:,:,None],edges,spans=((2,1.),))
        system += opt.chord*(C.T@C)
        rhs += opt.chord*(C.T@(values-C@start))
    return system,rhs,start,rows,desired,prior,emphasis


def adjust(cam,xyz,faces,field,inside,normal,measured,first,repeat,scale,*,options=Options()):
    """Move along fixed rays and prevent severe angular changes on any incident plane."""
    chart = cam.project(xyz)
    h,width = inside.shape
    xy = chart[:,:2]
    planes = face_geometry(xyz,faces)[0]@cam.R.T
    system,rhs,start,rows,desired,prior,emphasis = assemble(
        cam,chart,faces,planes,field,inside,normal,measured,first,repeat,scale,options)
    lower,upper,shared = windows(cam,chart[:,2],measured,first,repeat,options.interval)
    b = options.flat+(1.-options.flat)*options.quiet
    free = ((xy[:,0]>3)&(xy[:,1]>3)&(xy[:,0]<width-4)&(xy[:,1]<h-4)&(emphasis>b))
    # A disputed body observation pins every vertex of any incident bad triangle.
    free[pinned.boundary(faces,len(xy))] = False
    free[faces[rows[prior>options.stop]]] = False
    for attempt in range(10):
        if not free.any():
            return xyz.copy(),dict(passes=attempt,free=0,shared=int(shared.sum()))
        inc = solve_bounds(system[free][:,free].tocsr(),rhs[free],lower[free],upper[free])
        w = start[free]+inc
        denom = cam.scale+cam.inverse_distance*w
        if not (denom>0.).all():
            raise ValueError("Surface crossed camera")
        out = xyz.copy()
        out[free] = cam.unproject(np.column_stack([xy[free],w/denom])).astype("f")
        test = angle((face_geometry(out,faces)[0]@cam.R.T)[rows],desired)
        bad = rows[(test>options.stop)&(prior<=options.stop)]
        if not len(bad):
            heights = cam.project(out)[shared,2]
            # One float32 coordinate conversion is allowed at export.
            if any((abs(heights-a[shared])>options.interval+1.e-7).any() for a in (first,repeat)):
                raise ValueError("Lost a paired depth")
            return out,dict(passes=attempt+1,free=int(free.sum()),shared=int(shared.sum()))
        ban = faces[bad].ravel()
        free[ban] = False
        if attempt>2:
            free[faces[np.any(np.isin(faces,ban),axis=1)]] = False
    raise ValueError("Unresolved incident plane")
