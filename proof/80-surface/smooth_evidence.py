"""Cross-check a fold against local tangents in the fixed views.

Only a visible sample with low dispersion of the reference normals can
contradict a fold. A tangent continuation is inferred from surrounding
reliable surface points. The trapezoid rule below is exact on a plane and
on a sphere with true normals. The source and test pixel grids never move.
"""

from dataclasses import replace
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from base import unit, ramp
from depth.section import raster_camera
from depth.shell.field_axis import field_axis
from depth.shell.normal_fit import at_scale, scalar
from depth.shell.surface import normals
from raster import interp
from relief_support import mean
from surface_flow import distribute


def image(x, t, n, axis, e, span, *, pitch, window, quiet, power, detect):
    c = e.camera
    h, bc, d = raster_camera(
        c, np.float32(c.project(x)), t, *e.z.shape[::-1], exterior_only=True
    )
    visible = (h >= 0) & e.domain & e.valid
    if not visible.any():
        return None
    a = np.zeros_like(e.normal, dtype="f")
    a[visible] = unit(interp(np.float32(n @ c.R.T), t, h[visible], bc[visible]))
    src = replace(e, valid=visible)
    rendered = replace(src, normal=a, z=d)
    z, ref, valid, _, ratio = at_scale(src, pitch * span)
    model_z, obs, _, _, _ = at_scale(rendered, pitch * span)
    mask = valid > 0.93
    size = span * c.scale * np.sqrt(float(np.prod(ratio)))
    smooth, mass = mean(ref, mask, max(0.68, size * window))
    spread = np.sqrt(np.maximum(0.0, 1.0 - np.sum(smooth * smooth, axis=2)))
    ij = np.where(mask)
    centres = np.rint((np.column_stack(ij[::-1]) + 0.5) / ratio - 0.5).astype(int)
    ok = visible[tuple(centres[:, ::-1].T)]
    if not ok.any():
        return None
    j = tuple(centres[ok, ::-1].T)
    ij = tuple(k[ok] for k in ij)
    local = unit(interp(axis, t, h[j], bc[j]))
    ray = unit(
        c.unproject(np.column_stack([centres[ok], d[j] + span]))
        - c.unproject(np.column_stack([centres[ok], d[j]]))
    )
    target = unit(smooth[ij] @ c.R)
    broad = np.maximum(0.0, scalar(local, ray))
    facing = ramp(0.12, 0.62, scalar(target, ray))
    w = (broad**power) * facing / (size * size)
    # Agreement on a complex surface opposes removal. Unsupported depth
    # or silhouettes cannot establish a smoothly observed patch.
    practical = ramp(0.54, 0.91, mass[ij]) / (1.0 + (spread[ij] / quiet) ** 6)
    weight = w * practical
    mismatch = np.linalg.norm(ref[ij] - obs[ij], axis=1)
    excess = ramp(0.0, detect, np.maximum(0.0, mismatch - spread[ij]))
    dz = (model_z[ij] - z[ij]) / span
    vec = np.column_stack(
        [w, weight, weight * excess, weight * dz, weight[:, None] * target]
    )
    out = np.zeros((len(x), 7), "f")
    distribute(out, t[h[j]], bc[j], vec)
    return out


def area(v, t):
    p, q, r = v[t.T]
    a = np.linalg.norm(np.cross(q - p, r - p), axis=1) / 6.0
    return np.float32(sum(np.bincount(u, a, minlength=len(v)) for u in t.T))


class Kernel:
    """Surface quadrature in space so a folded flap cannot isolate its tip."""

    def __init__(self, x, radius, rate=3.0):
        if radius <= 0.0:
            raise ValueError("Nonpositive scale")
        dx = max(radius / rate, np.ptp(x, axis=0).max() / 190)
        p = np.float32((x - x.min(0)) / dx + 1.0)
        self.shape = tuple((np.ceil(p.max(0)) + 2).astype(int))
        self.coords = p.T.copy()
        self.sigma = radius / dx
        base = np.floor(p).astype(np.int32)
        part = p - base
        self.splats = []
        for k in np.ndindex(2, 2, 2):
            idx = np.ravel_multi_index(tuple((base + k).T), self.shape)
            w = np.prod(np.where(k, part, 1.0 - part), axis=1)
            self.splats.append((idx.astype("i"), np.float32(w)))

    def __call__(self, f):
        if f.ndim == 2:
            return np.column_stack([self(c) for c in f.T])
        z = np.zeros(self.shape, "f")
        for idx, w in self.splats:
            np.add.at(z.ravel(), idx, w * f)
        blur = gaussian_filter(z, self.sigma, mode="constant", truncate=3.5)
        return map_coordinates(blur, self.coords, order=1)


def plane_error(x, axis, target, anchors, op):
    den = op(anchors)

    def avg(f):
        if f.ndim == 1:
            return op(anchors * f) / np.maximum(den, 1.0e-12)
        return op(anchors[:, None] * f) / np.maximum(den[:, None], 1.0e-12)

    centroid = avg(x)
    mean_n = avg(target)
    rhs = scalar(centroid - x, target) + avg(scalar(x, target)) - scalar(mean_n, x)
    lhs = scalar(mean_n + target, axis)
    return rhs / np.maximum(1.0, lhs), den


def correct(
    v,
    t,
    images,
    span,
    *,
    pitch=0.009,
    guide=0.24,
    window=0.075,
    quiet=0.158,
    power=2.0,
    detect=0.45,
    spread=0.095,
    radius=0.23,
    floor=0.042,
    reach=0.24,
    gain=1.0,
    limit=0.12,
    tangent=0.25,
    diagnostics=None,
):
    if (
        min(
            span,
            pitch,
            guide,
            window,
            quiet,
            power,
            detect,
            spread,
            radius,
            reach,
            limit,
        )
        <= 0.0
        or not 0 < floor < 1
    ):
        raise ValueError("Invalid continuity scale")
    x = np.float32(v)
    n = normals(x, t)
    axis = field_axis(x, t, guide * span)
    fields = np.zeros((len(v), 7), "f")
    for e in images:
        obs = image(
            x,
            t,
            n,
            axis,
            e,
            span,
            pitch=pitch,
            window=window,
            quiet=quiet,
            power=power,
            detect=detect,
        )
        if obs is not None:
            fields += obs
    if not np.any(fields[:, 2] > 0):
        return np.zeros_like(v), dict(affected=0)
    x = np.float32((v - np.mean(v, axis=0)) / span)
    broad = Kernel(x, radius)
    near = Kernel(x, spread)
    avg = near(fields)
    support = avg[:, 1] / np.maximum(1.0e-12, avg[:, 0])
    strength = avg[:, 2] / np.maximum(1.0e-12, avg[:, 0])
    target = unit(avg[:, 4:])
    consistency = np.linalg.norm(avg[:, 4:], axis=1) / np.maximum(1.0e-12, avg[:, 1])
    directness = ramp(0.36, 0.8, scalar(target, axis)) * ramp(0.68, 0.95, consistency)
    gate = ramp(floor, reach, strength) * ramp(0.32, 0.68, support) * directness
    mass = area(x, t)
    anchors = mass * support * directness / (1.0 + (strength / 0.15) ** 2)
    shift, den = plane_error(x, axis, target, anchors, broad)
    gate *= ramp(0.025, 0.20, den / np.maximum(1.0e-12, broad(mass)))
    # Direction of the correction stays independent of an erroneous fold.
    delta = axis * (limit * np.tanh(shift / limit))[:, None]
    if tangent:
        centre = near(x * mass[:, None]) / np.maximum(near(mass)[:, None], 1.0e-12)
        d = centre - x
        delta += tangent * (d - axis * scalar(axis, d)[:, None])
    result = np.float32(delta * (gain * span * gate[:, None]))
    if diagnostics is not None:
        diagnostics.update(
            shift=shift,
            weight=gate,
            predicted=target,
            axis=axis,
            den=den,
            strength=strength,
            support=support,
            consistency=consistency,
        )
    return result, dict(
        affected=int((gate > 0.5).sum()),
        peak=float(gate.max()),
        maxMm=float(np.linalg.norm(result, axis=1).max()),
    )
