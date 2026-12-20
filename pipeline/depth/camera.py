"""Rigid weak-perspective cameras. Image Y points down, depth increases towards us."""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class Camera:
    R: np.ndarray
    scale: float
    offset: np.ndarray

    def __post_init__(self):
        rot = np.array(self.R, dtype=float, copy=True)
        off = np.array(self.offset, dtype=float, copy=True)
        if (rot.shape != (3, 3) or off.shape != (3,) or not np.isfinite(off).all()
                or not np.isfinite(self.scale) or self.scale <= 0
                or not np.allclose(rot @ rot.T, np.eye(3), atol=1e-7)
                or not np.isclose(np.linalg.det(rot), 1.)):
            raise ValueError('Expected proper rotation, positive scale and finite translation')
        rot.setflags(write=False)
        off.setflags(write=False)
        object.__setattr__(self, 'R', rot)
        object.__setattr__(self, 'offset', off)

    def project(self, v):
        return (np.asarray(v) @ self.R.T) * [self.scale, -self.scale, 1.] + self.offset

    def unproject(self, xyz):
        return ((xyz - self.offset) / [self.scale, -self.scale, 1.]) @ self.R

    def resample(self, factor, origin=(0., 0.)):
        """Convert pixel centres to another sampling rate, then crop there."""
        offset = self.offset.copy()
        offset[:2] = factor * (offset[:2]+.5) - .5 - origin
        return Camera(self.R, self.scale*factor, offset)

    def record(self):
        return dict(R=self.R.tolist(), scale=float(self.scale), offset=self.offset.tolist())


def register(points, pixels):
    """Rigid resection using noncoplanar correspondences, independent of view labels.

    Translation along the camera axis is a gauge, fixed at zero. The same
    translation convention must be used for subsequent range calibration.
    """
    p = np.asarray(points, float)
    q = np.asarray(pixels, float)
    if (p.ndim != 2 or p.shape[1] != 3 or len(p) < 4 or q.shape != (len(p), 2)
            or not np.isfinite(p).all() or not np.isfinite(q).all()):
        raise ValueError('Invalid correspondences')
    center = p.mean(0)
    p = p-center
    image = q*[1., -1.]
    linear, _, rank, _ = np.linalg.lstsq(p, image-image.mean(0), rcond=None)
    u, s, vt = np.linalg.svd(linear.T, full_matrices=False)
    if rank != 3 or s.min() <= np.finfo(float).eps:
        raise ValueError('Unobservable camera')
    x, y = u @ vt
    seed = Rotation.from_matrix([x, y, np.cross(x, y)]).as_rotvec()

    def residual(a):
        return (Rotation.from_rotvec(a[:3]).apply(p)[:, :2]*np.exp(a[3])+a[4:]-image).ravel()

    fit = least_squares(residual, np.r_[seed, np.log(s.mean()), image.mean(0)],
                        loss='soft_l1', x_scale='jac')
    rot = Rotation.from_rotvec(fit.x[:3]).as_matrix()
    scale = np.exp(fit.x[3])
    xy = (fit.x[4:]-scale*(rot[:2]@center))*[1., -1.]
    return Camera(rot, scale, np.r_[xy, 0.])


def affine(raw, metric):
    """One positive, robust slope and intercept over a whole view.

    Use a fixed set of calibration rays. Never call this on a candidate.
    The held residual is a diagnostic of the calibration prior alone.
    """
    x, y = np.asarray(raw, float).ravel(), np.asarray(metric, float).ravel()
    if len(x) < 8 or x.shape != y.shape or not np.isfinite([x, y]).all():
        raise ValueError('Insufficient finite calibration samples')
    train = np.arange(len(x)) % 5 != 0
    a, b = x[train], y[train]
    if np.ptp(a) <= 0 or np.ptp(b) <= 0:
        raise ValueError('Unobservable depth range')
    s, t = a.mean(), b.mean()
    u, v = a-s, b-t
    w = np.ones_like(u)
    for _ in range(10):
        wx = np.average(u, weights=w)
        wy = np.average(v, weights=w)
        slope = (w*(u-wx)) @ (v-wy) / ((w*(u-wx)) @ (u-wx))
        intercept = t+wy-slope*(s+wx)
        err = slope*a+intercept-b
        mad = np.median(abs(err-np.median(err)))
        width = max(2.5*1.4826*mad, 1e-8*np.ptp(b))
        w = 1/(1+(err/width)**2)
    if not np.isfinite(slope) or slope <= 0:
        raise ValueError('Flat or reversed range')
    residual = abs(x*slope+intercept-y)

    def describe(mask):
        return dict(count=int(mask.sum()), median=float(np.median(residual[mask])),
                    p95=float(np.percentile(residual[mask], 95)))

    return dict(scale=float(slope), bias=float(intercept), raw=np.percentile(x, [1, 50, 99]).tolist(),
                correlation=float(np.corrcoef(a, b)[0, 1]), fitted=describe(train), held=describe(~train))
