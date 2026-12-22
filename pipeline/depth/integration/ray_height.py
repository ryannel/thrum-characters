"""Integrate pinhole measurements with a parallel height-field solver.

Let D be the distance to the reference plane, f the focal length in pixels,
and z the height towards the eye relative to that plane. Parameterise every
view ray by h = -D log(1-z/D). Its derivatives in units of pixel pitch are
(-nx, ny) / (nz - x nx / f + y ny / f), for image coordinates right/down
relative to the principal point. No differentiation of a noisy depth map is
needed. The original measurements remain in camera coordinates for scoring.
"""
import numpy as np

from depth.section import Portrait


def _distance(camera):
    if (type(camera) is not Portrait or camera.offset[2]!=0. or
            not np.isfinite(camera.inverse_distance)):
        raise ValueError("Expected an isotropic reference-plane camera")
    return camera.inverse_distance


def encode(camera, z):
    """Axial metres to log heights. Preserve the parallel limit."""
    k = _distance(camera)
    if not np.isfinite(z).all() or np.any(k*z>=1.):
        raise ValueError("Measured points must lie in front of the camera")
    return -np.log1p(-k*z)/k if k else z.copy()


def decode(camera, h):
    """Restore axial metres before evaluating or exporting a surface."""
    k = _distance(camera)
    z = -np.expm1(-k*h)/k if k else h.copy()
    if not np.isfinite(z).all() or np.any(k*z>=1.):
        raise ValueError("Invalid ray height")
    return z


def slopes(camera, normal, shape, *, size=None, box=None, minimum=.055):
    """Return solver directions and a mask of grazing or unsupported rays.

    'shape' is the reference chart. A field in a crop uses the same camera
    through its own pixel centres. Saturate grazing incidence only for the
    provisional solve. Count those samples, keep the scored field unchanged.
    """
    k = _distance(camera)
    h,w = shape
    width,height = (w,h) if size is None else size
    a,b,c,d = (0,0,width,height) if box is None else box
    if (min(h,w,width,height)<1 or not 0<=a<c<=width or not 0<=b<d<=height
            or normal.ndim!=3 or normal.shape[2]!=3 or min(normal.shape)<1
            or normal.dtype.kind!="f" or not 0<minimum<1):
        raise ValueError("Check normal field, chart and sample box")
    ny,nx = normal.shape[:2]
    x = (a+(np.arange(nx)+.5)*(c-a)/nx)*w/width-.5-camera.center[0]
    y = (b+(np.arange(ny)+.5)*(d-b)/ny)*h/height-.5-camera.center[1]
    result = normal.copy()
    result[...,2] -= (x[None,:]*normal[...,0]-y[:,None]*normal[...,1])*(k/camera.scale)
    saturated = result[...,2]<minimum
    result[...,2] = np.maximum(result[...,2],minimum)
    result /= np.linalg.norm(result,axis=2,keepdims=True)
    return result,saturated
