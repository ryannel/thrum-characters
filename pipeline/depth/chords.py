"""Directional relief inequalities on fixed orthographic rays.

Depth samples measure the height of a chord above its centre. Measured
normals give another estimate by integration along the same chord. Keep
any value between those two estimates. Unsupported ridges and troughs
receive a normal-equation row. All units belong to the caller.
"""
import numpy as np
from scipy import sparse
from .rays import face_geometry
from .fusion import plane_rows

DIRECTIONS = ((1,0),(0,1),(1,1),(1,-1))


def height(z):
    """Chord height with the convention that a bulge towards us is negative."""
    return .5*(z[0]+z[-1])-z[len(z)//2]


def integral(observed,dx,dy):
    """Simpson's rule on two half chords. dx,dy are in world-length image units.

    Orthographic y increases downwards. A tangent ray satisfies
    n_x dx - n_y dy + n_z dz = 0. Signed centre slopes cancel.
    """
    def slope(a):
        return (-dx*a[...,0]+dy*a[...,1])/a[...,2]
    return (slope(observed[4])-slope(observed[0])
            +4.*(slope(observed[3])-slope(observed[1])))/12.


def chords(view,hit,z,cosine,precision,*,stats=None):
    """Stream (3,N) triplets, signed correction and integrated mass.

    Reject gaps and occluded spans. The smallest incidence cosine on
    a span damps inverse projection near a silhouette. A large step in
    the rendered depths also downweights a first-hit discontinuity.
    """
    if view.normal is None:
        return
    pitch = view.camera.scale
    valid = view.valid & (hit>=0) & (view.normal[:,:,2]>0.)
    if view.confidence is not None:
        valid &= view.confidence>0
    if not valid.any():
        return
    stride = max(1,round(precision.spacing*pitch))
    h,w = valid.shape
    # The four directions sample the directional second derivative.
    # Twice their mean recovers the trace of the Hessian.
    pixel = view.weight*(stride/pitch)**2/len(DIRECTIONS)
    for radius,limit in precision.bands:
        for i,j in DIRECTIONS:
            step = round(.5*radius*pitch/np.hypot(i,j))
            if step<1 or 4*step*abs(i)>=w or 4*step*abs(j)>=h:
                continue
            px,py = step*i,step*j
            gap = 2*step
            y,x = np.mgrid[abs(j)*gap:h-abs(j)*gap:stride,abs(i)*gap:w-abs(i)*gap:stride]
            y,x = y.ravel(),x.ravel()
            ids = np.arange(-gap,gap+1)[:,None]
            q = y+ids*j,x+ids*i
            ok = np.all(valid[q],axis=0)
            if not np.any(ok):
                continue
            y,x = y[ok],x[ok]
            full = y+ids*j,x+ids*i
            loc = (full[0][::step],full[1][::step])
            tri = hit[loc]
            c = cosine[tri]
            observed = view.normal[loc].astype(float)
            pred = height(z[loc].astype(float))
            measured = height(view.z[loc].astype(float))
            dx,dy = 2*px/pitch,2*py/pitch
            slope = integral(observed,dx,dy)
            correction = np.clip(pred,np.minimum(measured,slope),np.maximum(measured,slope))-pred
            peak = np.max(np.abs(np.diff(z[full].astype(float),axis=0)),axis=0)
            tangent = 1./np.sqrt(1.+(pitch*peak)**2/(i*i+j*j))
            incidence = np.minimum(np.min(abs(c),axis=0),tangent)
            normal = np.min(observed[:,:,2],axis=0)
            length = np.hypot(dx,dy)
            # Convert the measured band to its actual discrete sampling distance.
            scale = limit*(length/radius)**2
            weight = pixel*(2*precision.absolute/scale)**2*(incidence*normal)**2
            # A contradiction between the fields is a weak constraint.
            weight /= 1.+((measured-slope)/scale)**2
            if view.confidence is not None:
                weight *= np.min(view.confidence[loc],axis=0)
            active = (correction!=0.) & (weight>0.)
            if stats is not None:
                stats['valid'] += int(len(x))
                stats['active'] += int(active.sum())
                stats['energy'] += float(weight@np.square(correction))
            if active.any():
                yield tuple(u[::2,active] for u in loc),correction[active],weight[active]


def rows(view,vertices,faces,maps,precision,*,occluder=None,planes=None,stats=None):
    """Derivative through the three actual first hits, including subdivision."""
    if view.normal is None:
        return
    h,b,z = view.render(vertices,faces)
    if occluder is not None:
        other,_,depth = view.render(*occluder)
        h = np.where((other>=0)&(depth>z),-1,h)
    n = face_geometry(vertices,faces)[0]
    cosine = n@view.camera.R[2]
    if stats is not None:
        stats.update(valid=0,active=0,energy=0.)
    for triplet,target,weight in chords(view,h,z,cosine,precision,stats=stats):
        ids = h[triplet]
        bary = b[triplet].astype(float)
        bary = np.concatenate(((1.-bary.sum(axis=2))[...,None],bary),axis=-1)
        coeff = bary*(np.array([.5,-1.,.5])[:,None]/cosine[ids])[...,None]
        col = 3*ids[...,None]+np.arange(3)
        def flatten(a):
            return a.transpose(1,0,2).ravel()
        block = sparse.csr_matrix((flatten(coeff),flatten(col),np.arange(len(target)+1)*9),
                                  shape=(len(target),3*len(faces)))
        if planes is None:
            planes = plane_rows(maps,faces,n)
        yield block@planes,target,weight


def retention(view, original, vertices, faces, planes, normals, precision, *, occluder=None):
    """Soft restraint on the movement of initially accurate first hits.

    Allow a larger change for predictions near the centre of their measured
    interval. Limit the stiffness at its edge using the finest measured
    scale. A separate exact coverage guard must still check any export.
    This term never changes the reference range or the evaluation mask.
    """
    def rays(v):
        h,b,z = view.render(v,faces)
        if occluder is not None:
            e,_,d = view.render(*occluder)
            h = np.where((e>=0)&(d>z),-1,h)
        return h,b,z

    h0,_,z0 = rays(original)
    h,b,z = rays(vertices)
    error = abs(view.z-z0)
    limit = precision.absolute
    valid = (h>=0)&(h0>=0)&view.valid&(error<=limit)
    i = h[valid]
    if not len(i):
        return
    uv = b[valid].astype(float)
    bary = np.c_[1.-uv.sum(1),uv]
    distance = z0[valid]-z[valid]
    room = np.maximum(limit-error[valid],min(tol for _,tol in precision.bands))
    incidence = normals[i]@view.camera.R[2]
    inv = 1./np.maximum(abs(incidence),precision.grazing)
    w = (view.weight/view.camera.scale**2)*(limit*inv/room)**2
    if view.confidence is not None:
        w *= view.confidence[valid]
    index = 3*i[:,None]+np.arange(3)
    J = sparse.csr_matrix((bary.ravel(),index.ravel(),np.arange(len(i)+1)*3),shape=(len(i),planes.shape[0]))
    yield J@planes,distance*incidence,w


def constraints(vertices,faces,views,maps,precision,*,original=None,occluder=None,stats=None):
    """Optional terms for fusion.increment or relative.increment.

    A sensor with no normals can still protect an earlier range estimate.
    Omit original on consistent, synthetic fields where there is no prior.
    """
    n = face_geometry(vertices,faces)[0]
    planes = plane_rows(maps,faces,n)
    if original is not None:
        for view in views:
            yield from retention(view,original,vertices,faces,planes,n,precision,occluder=occluder)
    for view in views:
        row = dict(valid=0,active=0,energy=0.)
        if stats is not None:
            stats[view.name] = row
        yield from rows(view,vertices,faces,maps,precision,occluder=occluder,planes=planes,stats=row)

