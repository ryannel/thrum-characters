"""Close a range sheet while retaining its front samples and triangle IDs.

Use a separate multi-view model to estimate the far side. This branch is
a two-layer approximation. It cannot represent a deeper layer behind an
occluding foreground feature. All non-front measurements require rescoring.
"""
import numpy as np
from scipy import ndimage as ndi

from depth.section import raster_camera
from .sequence import on_grid
from .surface import Surface


def far_depth(camera, model, shape):
    projected = camera.project(model.xyz)
    projected[:,2] *= -1
    hit,_,z = raster_camera(camera,projected,model.faces,*shape[::-1])
    return hit>=0,-z


def limits(mask, scale):
    """Approximate local section radii by inscribed discs at several scales."""
    d = ndi.distance_transform_edt(mask)
    radius = d.copy()
    # Only use a disc where it fits. A nearby large torso must not inflate a finger.
    for r in np.geomspace(2., max(2., d.max()), 14):
        centres = d>=r
        if not centres.any():
            break
        inside = ndi.distance_transform_edt(~centres)<r
        radius[mask & inside] = np.maximum(radius[mask & inside],r)
    radius = ndi.gaussian_filter(radius,1.) / np.maximum(ndi.gaussian_filter(mask.astype(float),1.),.01)
    d = np.maximum(0,d-.5)
    radius = np.maximum(d,radius)
    return 2.*np.sqrt(d*(2.*radius-d))/scale


def estimate(camera, mask, front, model):
    """Keep the back fit where observed and estimate missing thickness locally."""
    has,z = far_depth(camera,model,mask.shape)
    pitch = 1./camera.scale
    valid = has & mask & (z<front-pitch)
    if not valid.any():
        raise ValueError("No compatible rear support")
    dist,near = ndi.distance_transform_edt(~valid,return_indices=True)
    thickness = limits(mask,camera.scale)
    projected = front-z[tuple(near)]
    conf = np.clip(1.-dist/7.,0.,1.)
    # Fade to a locally round cross-section outside the registered back.
    width = np.clip(projected,.28*thickness,1.48*thickness)
    width = conf*width+(1.-conf)*.83*thickness
    far = front-np.maximum(width,pitch)
    smooth = ndi.gaussian_filter(np.where(mask,far,0.),1.2)
    weight = ndi.gaussian_filter(mask.astype(float),1.2)
    far = np.minimum(smooth/np.maximum(weight,.01),front-pitch)
    return far,valid


def opposite_depth(camera, mask, rear):
    """Sample an exactly opposing parallel exposure on front sensor rays.

    The roll, image scale, two image origins and depth gauges may all differ.
    Reject partial interpolation footprints rather than mix ground with skin.
    """
    other = rear.camera
    if (not np.allclose(camera.R[2],-other.R[2],atol=1.e-7,rtol=0.)
            or any(getattr(c,"inverse_distance",0.) for c in (camera,other))):
        raise ValueError("Require antipodal parallel cameras")
    y,x = np.where(mask)
    points = camera.unproject(np.c_[x,y,np.zeros(len(y))])
    p = other.project(points)
    def sample(field):
        return ndi.map_coordinates(field,p[:,[1,0]].T,order=1,mode="constant",cval=0.)
    ok = np.zeros_like(mask)
    z = np.zeros(mask.shape)
    ok[mask] = sample(rear.valid.astype('f'))>=.999999
    z[mask] = p[:,2]-sample(np.where(rear.valid,rear.z,0.))
    return ok,z


def register_range(camera, region, outer, rear):
    """Remove only a low-order gauge difference on overlapping far samples."""
    y,x = np.where(region)
    if len(x)<32:
        raise ValueError("Insufficient supported rear overlap")
    # Subsample uniformly in row-major order. Explicitly hold out every fifth
    # sample, leaving the check photographs entirely separate.
    step = max(1,len(x)//30000)
    x,y = x[::step],y[::step]
    d = (outer-rear)[y,x]
    xy = (np.c_[x,y]-camera.offset[:2])/camera.scale
    design = np.c_[np.ones(len(x)),xy]
    check = np.arange(len(x))%5==0
    a,b = design[~check],d[~check]
    initial = float(np.median(b))
    c = np.array([initial,0.,0.])
    for _ in range(5):
        w = 1./np.sqrt(1.+((a@c-b)/.012)**2)
        c = np.linalg.lstsq(a*w[:,None],b*w,rcond=None)[0]
        c[1:] = np.clip(c[1:],-.08,.08)
    def residual(coeff):
        return float(np.median(np.abs(d[check]-design[check]@coeff)))
    measure = residual(np.zeros(3))
    after = residual(c)
    accepted = bool(after<measure and abs(c[0])<.08)
    if not accepted:
        c = np.zeros(3)
    v,u = np.ogrid[:region.shape[0],:region.shape[1]]
    field = c[0]+((u-camera.offset[0])*c[1]+(v-camera.offset[1])*c[2])/camera.scale
    return rear+field,dict(samples=len(x),check=int(check.sum()),before=measure,
                           after=after,used=accepted,plane=c.tolist())


def registered(camera, mask, front, model, rear):
    """Preserve broad multi-view shape and use the opposing map for relief.

    A local radius is a fallback for unsupported rays. Using it as a hard
    upper bound on observed thickness flattens the crown and extrudes ears.
    """
    has,outer = far_depth(camera,model,mask.shape)
    pitch = 1./camera.scale
    valid = has & mask & (outer<front-pitch)
    ok,z = opposite_depth(camera,mask,rear)
    inset = ndi.distance_transform_edt(mask)
    region = valid & ok & (inset*pitch>.008)
    z,info = register_range(camera,region,outer,z)
    ok &= z<front-pitch
    # Prefer the independent shell when a different pose projects the arm
    # onto a different body part. Do not copy a discontinuity into the back.
    w = np.where(ok, .75/(1.+((z-outer)/.024)**2),0.)
    measured = np.where(valid,outer+w*(z-outer),z)
    support = valid|ok
    if not support.any():
        raise ValueError("No compatible rear support")
    distance,near = ndi.distance_transform_edt(~support,return_indices=True)
    projected = measured[tuple(near)]
    radius = limits(mask,camera.scale)
    fallback = front-.83*radius
    fraction = np.exp(-.5*(distance*pitch/.006)**2)
    far = fallback+fraction*(projected-fallback)
    # Taper the width to meet the exact shared boundary. Keep observed
    # interior samples free of the local thickness heuristic.
    taper = np.sqrt(np.clip((inset-.5)*pitch/.008,0.,1.))
    far = front-(front-far)*taper
    sigma = max(1.,.0016*camera.scale)
    smooth = ndi.gaussian_filter(np.where(mask,far,0.),sigma)
    weight = ndi.gaussian_filter(mask.astype(float),sigma)
    far = np.minimum(smooth/np.maximum(weight,.001),front-pitch)
    stats = dict(registration=info,shell=int(valid.sum()),opposite=int(ok.sum()),
                 common=int((valid&ok).sum()),fallback=int((mask&~support).sum()))
    return far,support,stats


def join(front, camera, mask, far):
    """The measured samples come first. The added rim is shared by both sides."""
    n = int(mask.sum())
    points = camera.project(front.xyz)
    if (len(points)<=n or not np.allclose(points[:n,:2],np.stack(np.where(mask)[::-1],axis=1),
                                          atol=1e-4,rtol=0.)):
        raise ValueError("Use a full range stamp with a half-pixel rim")
    if np.any(~np.isfinite(far[mask])) or np.any(far[mask]>=points[:n,2]):
        raise ValueError("Back must remain behind the front")
    back = points[:n].copy()
    back[:,2] = far[mask]
    indices = np.arange(len(points))
    indices[:n] += len(points)
    xyz = np.vstack((front.xyz,camera.unproject(back).astype('f')))
    faces = np.vstack((front.faces,indices[front.faces[:,[0,2,1]]])).astype(np.int32)
    return Surface(xyz,faces,np.r_[front.prior,np.ones(n,'f')])


def compare_front(front, after, camera, shape):
    results = {}
    for scale in (1,2):
        hit,z = on_grid(camera,front,shape,scale)
        idx,d = on_grid(camera,after,shape,scale)
        changed = (hit!=idx)|((hit>=0)&(z!=d))
        results[str(scale)] = dict(occupied=int((hit>=0).sum()),changed=int(changed.sum()))
        if changed.any():
            raise ValueError(f"{changed.sum()} front rays changed at {scale}x")
    return results


def close(front, camera, mask, model, *, rear=None):
    hit,z = on_grid(camera,front,mask.shape)
    if not np.array_equal(hit>=0,mask):
        raise ValueError("Front silhouette changed")
    extra = {}
    if rear is None:
        far,valid = estimate(camera,mask,z,model)
    else:
        far,valid,extra['back'] = registered(camera,mask,z,model,rear)
    mesh = join(front,camera,mask,far)
    return mesh,dict(missingRear=int((mask&~valid).sum()),
                     rays=compare_front(front,mesh,camera,mask.shape),**extra)
