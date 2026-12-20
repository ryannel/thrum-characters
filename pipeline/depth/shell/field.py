"""Build a metric signed distance field from fixed, calibrated cameras.

All input maps remain on their native pixel grid. Only the working field is
sampled more coarsely, using support-weighted averages before downsampling.
An occluded view cannot vote against a point far behind its first hit.
"""
import ctypes
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .contour_layers import Ordering

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as ndi

from base import ROOT
from native_build import shared_object
from ..accumulate import projective
from ..registration import distance


@dataclass(frozen=True)
class Exposure:
    name: str
    camera: object
    domain: np.ndarray
    z: np.ndarray
    normal: np.ndarray
    valid: np.ndarray
    gain: float = 1.
    silhouette: bool = True
    luminance: np.ndarray | None = None
    ordering: 'Ordering | None' = None

    def __post_init__(self):
        if self.z.ndim != 2 or self.domain.shape != self.z.shape or self.valid.shape != self.z.shape:
            raise ValueError("Mismatched sensor grids")
        if self.normal.shape != (*self.z.shape, 3) or min(self.z.shape) < 3:
            raise ValueError("Invalid normal map")
        if self.luminance is not None and self.luminance.shape != self.z.shape:
            raise ValueError("Luminance and depth must share a camera grid")
        if self.ordering is not None and self.ordering.raw.shape != self.z.shape:
            raise ValueError('Depth ordering must share the source pixel grid')
        if self.gain <= 0 or not np.isfinite(self.gain):
            raise ValueError("Invalid sensor weight")

    def cloud(self, stride):
        ys, xs = np.nonzero((self.valid & self.domain)[::stride, ::stride])
        x, y = stride * xs, stride * ys
        return self.camera.unproject(np.c_[x, y, self.z[y, x]])

    def reduce(self, spacing):
        """One matrix per image, preserving aspect, lens and pixel centres."""
        cam = self.camera
        h, w = self.z.shape
        factor = min(1., 1 / (spacing * cam.scale))
        out = max(3, round(w * factor)), max(3, round(h * factor))
        u, v = out[0] / w, out[1] / h
        matrix = projective(cam)
        matrix[0] = matrix[0] * u + (u - 1) * 0.5 * matrix[3]
        matrix[1] = matrix[1] * v + (v - 1) * 0.5 * matrix[3]
        pitch = 1. / (cam.scale * np.sqrt(u*v*getattr(cam, "aspect", 1.)))

        def small(a):
            return cv2.resize(np.float32(a), out, interpolation=cv2.INTER_AREA)

        ok = self.domain & self.valid & np.isfinite(self.z)
        if not np.any(ok):
            raise ValueError("No range support for " + self.name)
        coverage = small(self.domain)
        mass = small(ok)
        den = np.maximum(mass, 1.e-6)
        dep = small(np.where(ok, self.z, 0.)) / den
        n = small(np.where(ok[..., None], self.normal, 0.)) / den[..., None]
        length = np.linalg.norm(n, axis=2)
        reliability = np.clip(length, 0., 1.)
        cos = (n[..., 2] / np.maximum(length, 1.e-5)).clip(0, 1)
        # Interpolate just across the silhouette. Coverage remains independent.
        nearest = tuple(ndi.distance_transform_edt(mass < 0.25, return_distances=False,
                                                   return_indices=True))
        sdf = (-distance(coverage >= 0.5) + (coverage >= .5) - 0.5) * pitch
        info = np.stack((sdf, dep[nearest], cos[nearest], mass * reliability), axis=2)
        return matrix, np.ascontiguousarray(info, np.float32)


def grid(exposures, spacing, span):
    """Bounds from observed geometry. Suppress isolated outliers in range."""
    clouds = [o.cloud(max(1, round(2. * o.camera.scale * spacing))) for o in exposures]
    boxes = np.stack([np.percentile(c, [0.1, 99.9], axis=0) for c in clouds])
    lo = boxes[:, 0].min(axis=0) - 0.12 * span
    hi = boxes[:, 1].max(axis=0) + 0.12 * span
    start = np.floor(lo / spacing) * spacing
    shape = np.ceil((hi - start) / spacing).astype(np.int32) + 1
    if not np.isfinite(boxes).all() or shape.min() < 5 or np.prod(shape.astype(float)) > 240e6:
        raise ValueError(f"Check range calibration and grid dimensions {shape}")
    return start, tuple(map(int, shape))


def library(source):
    cpp = Path(__file__).with_name(source + ".cpp")
    lib = shared_object(cpp, ROOT/(".cache/libshell_" + source + ".so"),
                        ["-std=c++17", "-O3", "-shared", "-fPIC"], stdlib=True)
    return ctypes.CDLL(str(lib))


def field(exposures, spacing, span, *, truncation=0.16, slack=0.05, jobs=3):
    if not (2 <= len(exposures) <= 32 and 0 < spacing < span and
            0 < truncation <= 1 and 0 <= slack <= 1 and 0 < jobs <= 16):
        raise ValueError("Invalid field parameters")
    if len(set(o.name for o in exposures)) != len(exposures):
        raise ValueError("Duplicate view")
    start, shape = grid(exposures, spacing, span)
    data = [o.reduce(spacing * 0.7) for o in exposures]
    lenses = np.ascontiguousarray([m for m, _ in data], dtype="f")
    images = [i for _, i in data]
    ptr = np.array([i.ctypes.data for i in images], np.uintp)
    dims = np.array([i.shape[1::-1] for i in images], "i")
    weights = np.array([[o.gain, float(o.silhouette)] for o in exposures], "f")
    result = np.empty(shape, dtype="f")
    ext = np.array([*start, spacing, span * truncation, span * slack], "f")
    integrate = library("field").integrate
    integrate.argtypes = [ctypes.c_int] * 5 + [ctypes.c_void_p] * 6
    integrate.restype = None
    integrate(*shape, len(exposures), jobs, *(a.ctypes.data for a in
              [lenses, ptr, dims, weights, ext, result]))
    if not np.isfinite(result).all():
        raise ValueError("Non-finite volume")
    return result, start
