"""Integrate pose-relative normal residuals at a specified physical scale.

The camera supplies rays. The motion sensor supplies both neutral and posed
normals, twice, with independent image orientation. Integrate changes only.
The depth channel is evaluated separately and never used as absolute height.
"""

import cv2
import numpy as np
from scipy.fft import dctn, idctn
from base import ramp
from harness.surface_response import slopes
from inspection.projection import unit
from inspection.measure import blur, support


def screened(slope, step, radius):
    """Solve min ||D h - g||² + ||h / radius||² with free edge values.

    D uses physical forward differences, g uses edge averages. The cosine
    basis diagonalises DᵀD with Neumann end points, without a periodic seam.
    """
    if (
        slope.ndim != 3
        or slope.shape[-1] != 2
        or min(slope.shape[:2]) < 4
        or not 0.0 < step < 10.0
        or not 0.0 < radius < 500.0
        or not np.isfinite(slope).all()
    ):
        raise ValueError("Check gradient and physical scale")
    h, w = slope.shape[:2]
    dtype = np.result_type(slope.dtype, np.float32)
    b = np.zeros((h, w), dtype=dtype)
    for k in (0, 1):
        a = b.T if k == 1 else b
        g = slope[..., k].T if k == 1 else slope[..., k]
        edges = (g[:, :-1] + g[:, 1:]) * (0.5 / step)
        a[:, 1:] += edges
        a[:, :-1] -= edges

    def diag(n):
        return (2.0 / step * np.sin(np.pi / (2.0 * n) * np.arange(n, dtype=dtype))) ** 2

    eigen = diag(h)[:, None] + diag(w)[None, :] + radius**-2
    return idctn(dctn(b, norm="ortho") / eigen, norm="ortho")


def residual(
    pair, frames, *, fine=0.38, wide=2.65, radius=2.1, clip=0.52, weight=1.0, state=None
):
    """Convert fixed-ray slope discrepancies into signed normal displacement.

    Subtract the current evaluated motion, including any previous layers. At
    oblique incidence a millimetre of optical depth takes less than that in
    the material normal direction. No projection onto the hidden rear skin.
    """
    if (
        len(pair.reference) != 2
        or len(frames) != 2
        or not (0.0 < fine < wide and 0.0 < clip < 3.0)
    ):
        raise ValueError("Need two readings and two surfaces")
    cam = pair.camera
    plane = pair.plane
    step = plane.step
    shape = frames[0].part.shape
    if tuple(shape[::-1]) != plane.size:
        raise ValueError("Mismatched surface")
    mask = np.logical_and.reduce(
        [r.valid for seq in pair.reference for r in seq]
        + [(x.part == 1) & (x.normal[..., 2] > 0.41) for x in frames]
    )
    y, x = np.nonzero(mask)
    if len(x) < 100:
        raise ValueError("No visible differential surface")
    pix = (
        np.c_[x, y] - (np.array(plane.size) - 1.0) * 0.5
    ) * step / plane.pitch + plane.center
    grad = []
    confidence = []
    coat = None
    for i, fr in enumerate(frames):

        def g(n):
            sm = unit(blur(n, mask, max(0.35, fine / step)))
            a, _, b = slopes(cam, pix, fr.depth[y, x], sm[y, x])
            return a / plane.pitch, b, sm[y, x]

        model, cosine, normal = g(fr.normal)
        a, b = [g(obs[i].normal) for obs in pair.reference]
        agreement = np.linalg.norm(a[2] - b[2], axis=1)
        conf = ramp(0.36, 0.79, np.minimum(np.minimum(a[1], b[1]), cosine))
        conf *= 1.0 / (1.0 + (agreement / 0.17) ** 2)
        conf *= ramp(0.62, 0.27, np.linalg.norm(0.5 * (a[2] + b[2]) - normal, axis=1))
        confidence.append(conf)
        grad.append((a[0] + b[0]) * 0.5 - model)
        coat = cosine
    s = np.zeros(shape + (2,), dtype="f")
    if state is not None and state not in (0, 1):
        raise ValueError("Check endpoint")
    s[y, x] = grad[1] - grad[0] if state is None else grad[state]
    s -= blur(s, mask, wide / step)
    good = np.zeros(shape, dtype="f")
    good[y, x] = (
        np.sqrt(confidence[0] * confidence[1]) if state is None else confidence[state]
    )
    margin = cv2.distanceTransform(mask.astype("u1"), cv2.DIST_L2, 5) * step
    good *= ramp(0.65, 2.4, margin)
    sm = screened(s * good[..., None], step, radius)
    height = np.zeros(shape, dtype="f")
    height[y, x] = sm[y, x] * coat
    out = clip * np.tanh(height * weight / clip) * np.sqrt(good)
    out[~support(mask, step, 0.55)] = 0.0
    return out, good
