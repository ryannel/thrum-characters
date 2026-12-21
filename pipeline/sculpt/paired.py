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


def close(front, camera, mask, model):
    hit,z = on_grid(camera,front,mask.shape)
    if not np.array_equal(hit>=0,mask):
        raise ValueError("Front silhouette changed")
    far,valid = estimate(camera,mask,z,model)
    mesh = join(front,camera,mask,far)
    return mesh,dict(missingRear=int((mask&~valid).sum()),rays=compare_front(front,mesh,camera,mask.shape))
