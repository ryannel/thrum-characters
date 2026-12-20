"""Z-buffered observations on immutable source pixels, at any sampling scale."""
from dataclasses import dataclass
from hashlib import sha256
import cv2
import numpy as np
from raster import raster
from .camera import Camera


def digest(a):
    x = np.ascontiguousarray(a)
    h = sha256(str((x.shape, x.dtype.str)).encode())
    h.update(x.view(np.uint8))
    return h.hexdigest()


@dataclass(frozen=True)
class View:
    name: str
    camera: Camera
    z: np.ndarray
    valid: np.ndarray
    normal: np.ndarray | None = None  # optional, in the camera frame with Y up
    weight: float = 1.               # fit only. Never reduces the evaluation domain
    confidence: np.ndarray | None = None
    range_confidence: np.ndarray | None = None  # independent of the normal observation
    foreground: np.ndarray | None = None  # includes the rim and unavailable field pixels

    def __post_init__(self):
        if (self.z.ndim != 2 or self.valid.shape != self.z.shape or self.valid.dtype != bool
                or not np.isfinite(self.z[self.valid]).all() or not self.valid.any()
                or not np.isfinite(self.weight) or self.weight < 0):
            raise ValueError('Invalid depth map or source domain')
        if self.normal is not None and (self.normal.shape != (*self.z.shape, 3)
                                        or not np.isfinite(self.normal[self.valid]).all()):
            raise ValueError('Invalid normal map')
        for c in (self.confidence,self.range_confidence):
            if c is not None and (c.shape != self.z.shape or not np.isfinite(c).all()
                                  or c.min() < 0 or c.max() > 1):
                raise ValueError('Invalid fit confidence')
        if self.foreground is not None and (self.foreground.shape != self.valid.shape
                or self.foreground.dtype != bool or np.any(self.valid & ~self.foreground)):
            raise ValueError('Expected visible depth inside the observed silhouette')
        for field in (self.z, self.valid, self.normal, self.confidence, self.range_confidence,
                      self.foreground):
            if field is not None:
                field.setflags(write=False)

    def render(self, v, t):
        h, w = self.z.shape
        return raster(self.camera.project(v), t, w, h)

    def record(self):
        return dict(camera=self.camera.record(), shape=list(self.z.shape), depth=digest(self.z),
                    mask=digest(self.valid), valid=int(self.valid.sum()), weight=float(self.weight),
                    confidence=digest(self.confidence) if self.confidence is not None else None,
                    rangeConfidence=digest(self.range_confidence) if self.range_confidence is not None else None,
                    foreground=digest(self.foreground) if self.foreground is not None else None,
                    normal=digest(self.normal) if self.normal is not None else None)


def interior(mask, pixels=1):
    if int(pixels) != pixels or pixels < 0:
        raise ValueError('Expected a non-negative pixel margin')
    return cv2.erode(mask.astype('uint8'), np.ones((3, 3), 'uint8'), iterations=int(pixels),
                     borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)


def face_geometry(v, t):
    a, b, c = v[t].transpose(1, 0, 2)
    f = np.cross(b-a, c-a)
    lengths = np.linalg.norm(f, axis=1)
    if not np.isfinite(lengths).all() or (lengths == 0).any():
        raise ValueError('Invalid surface triangles')
    return f/lengths[:, None], lengths*.5


def smooth_image(z, good, sigma):
    """Normalised convolution, with zero contribution from missing samples."""
    def blur(a):
        return cv2.GaussianBlur(a, (0, 0), sigma, borderType=cv2.BORDER_CONSTANT)
    return blur(np.where(good, z, 0.))/np.maximum(blur(good.astype('f')), 1.e-7)


def coverage(v, t, views):
    """Support per triangle in model units. Reject hidden and grazing samples.

    Count fractions from visible projected area rather than marking an
    entire large triangle observed just because one corner was visible.
    """
    n, area = face_geometry(v, t)
    support = {}
    for view in views:
        hit = view.render(v, t)[0]
        good = (hit >= 0) & view.valid
        count = np.bincount(hit[good], minlength=len(t))
        nz = n @ view.camera.R[2]
        ratio = count/np.maximum(1., area*view.camera.scale**2*nz)
        support[view.name] = np.where(nz > 0, np.minimum(1., ratio), 0.)
    return area, support
