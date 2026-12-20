"""Condition under-resolved bends and close the open attachment reversibly.

There are no region labels. All length controls are relative to the same
scale as the solve. Crease support is measured only on the visible surface.
"""

import cv2
import numpy as np
from base import unit, ramp
from scipy.ndimage import gaussian_filter1d
from depth.shell.base_disk import bridge, loop, seal, frequencies
from depth.shell.normal_fit import scalar
from depth.shell.turns import bends
from depth.shell.safety import safe
from depth.shell.surface import average, normals
from depth.shell.outline import constraints
from depth.shell.evidence import render, share
from depth.shell.match import dot
from depth.shell.fairing import smooth, iterations
from depth.shell.screen import lowpass


def strength(
    v,
    t,
    images,
    span,
    g,
    *,
    pitch=0.0058,
    scale=0.033,
    support=0.013,
    angle=19.0,
    head=0.65,
):
    """Where would rounding a crease destroy an observed change in slope?"""
    n = normals(v, t)
    k = iterations(v, t, support * span)
    keep = np.zeros(len(v), "f")
    for e in images:
        c, m, sdf, z, target, valid, ratio = constraints(e, pitch * span)
        a = render(v, t, n, c, m.shape)
        sig = max(0.75, scale * span * c.scale)
        use = (a[2] & m & (valid > 0.55)).astype("f")
        # A match requires correlated changes *and* similar amplitude.
        p = a[0] - lowpass(a[0], use, sig)
        q = target - lowpass(target, use, sig)
        stats = np.stack([2 * dot(p, q), dot(p, p) + dot(q, q)], -1)
        num, den = cv2.GaussianBlur(
            use[..., None] * stats, (0, 0), sig * 0.67
        ).transpose(2, 0, 1)
        match = ramp(0.12, 0.77, num / (den + 0.0001))
        facing = ramp(0.15, head, np.minimum(a[0][..., 2], target[..., 2]))
        similar = ramp(
            np.cos(1.8 * np.deg2rad(angle)),
            np.cos(np.deg2rad(0.5 * angle)),
            dot(a[0], target),
        )
        w = match * facing * similar * use
        # Sum over the real first-hit footprint, with one vote per camera.
        mass = np.zeros((len(v), 2), "d")
        share(mass, a, np.stack([w, np.float32(a[2])], -1), np.ones_like(w), t)
        m1, m2 = smooth(g, np.float32(mass), k).T
        keep = np.maximum(keep, m1 / np.maximum(0.05, m2))
    return keep


def flow(
    v,
    t,
    images,
    span,
    *,
    radius=0.044,
    softness=0.89,
    sweeps=5,
    conservative=True,
    high=0.46,
    retain=0.49,
    protect=0.95,
    expand=0.87,
    max_speed=0.009,
    **kw,
):
    """Short steps along a parallel surface reduce sharp bends without global smoothing."""
    if not sweeps >= 1 or not radius > 0.0 or not max_speed > 0.0 or not span > 0.0:
        raise ValueError("Invalid curvature controls")
    g = average(t, len(v))
    k = iterations(v, t, radius * span)
    cosine = bends(v, t)
    risk = cosine < 0.0
    if not np.any(risk):
        return np.zeros_like(v), dict(affected=0)
    support = strength(v, t, images, span, g, **kw)
    n = normals(v, t)
    mean = smooth(g, np.float32(n), k)
    curved = 1.0 - np.minimum(1.0, np.linalg.norm(mean, axis=1))
    # Drive a field in a geodesic neighbourhood, never across a layer.
    # Large bends in poorly observed material need more correction.
    eye = images[0].camera
    direct = ramp(0.23, 0.72, mean @ eye.R[2]) * ramp(0.3, 0.72, support)
    thin = ramp(0.018, high, curved)
    respond = (
        thin * (1.0 - protect * direct) * (1.0 - softness * ramp(0.36, 0.88, support))
    )
    influence = np.float32(smooth(g, np.float32(respond), max(2, k // 9)))
    # Full treatment close to singularities.
    sharp = np.zeros(len(v), "f")
    sharp[t[cosine < 0.42]] = 1.0
    for _ in range(4):
        sharp = np.maximum(sharp, g @ sharp)
    influence = np.maximum(influence, smooth(g, sharp, k // 12))
    if conservative:
        # Seed at under-resolved bends, then diffuse in arc length, so
        # regions with the same turning radius but adequate tessellation
        # remain untouched. Normalize the small heat seed without a global
        # maximum which would couple independent components.
        seed = np.zeros(len(v), "f")
        seed[t[cosine < 0.23]] = 1.0
        near = smooth(g, seed, k)
        use = ramp(0.001, 0.036, near) * (0.36 + 0.64 * ramp(0.01, 0.52, influence))
        use = (np.float32(use)) * (1.0 - 0.6 * direct)
        use = smooth(g, use, max(2, k // 10))
    else:
        use = ramp(0.01, 0.52, influence)
    # Integrate short steps. A single long proposal can invert at a fold,
    # causing an orientation guard to shorten the whole neighbourhood.
    x = v.copy()
    history = []
    for _ in range(sweeps):
        nf = normals(x, t)
        steps = max(3, k // sweeps)
        center = smooth(g, np.float32(x), steps)
        wind = smooth(g, np.float32(nf), steps)
        # Work on an inward parallel surface. The return to its exterior
        # gives a rounded profile with less contraction on a narrow ridge.
        change = center - x
        change -= retain * smooth(g, np.float32(change), steps)
        axis = unit(wind)
        turn = 1.0 - np.linalg.norm(wind, axis=1)
        change += axis * (turn * span * radius * expand / np.sqrt(sweeps))[:, None]
        change *= use[:, None] / np.sqrt(
            1.0 + np.sum(change**2, axis=1, keepdims=True) / (max_speed * span) ** 2
        )
        x, log = safe(x, t, change)
        history.append([log["orientation"], log["initialContacts"]])
    seed = np.zeros(len(v), "f")
    seed[t[risk]] = 1.0
    heat = smooth(g, seed, iterations(v, t, 0.04 * span))
    weight = ramp(0.0004, 0.012, heat)
    return weight[:, None] * (x - v), dict(
        active=int((weight > 0).sum()), prior=int(risk.sum()), passes=history
    )


def periodic(x, u, p):
    return np.column_stack([np.interp(u, x, np.r_[row, row[0]]) for row in p.T])


def harmonic(p, radius, attenuation=1.0):
    coeff = np.fft.rfft(p, axis=0)
    return np.fft.irfft(
        coeff * (radius ** frequencies(len(coeff), attenuation))[:, None],
        n=len(p),
        axis=0,
    )


def rounded(
    v,
    t,
    span,
    *,
    radius=0.022,
    spacing=0.006,
    blur=0.025,
    layers=8,
    pitch=0.017,
    attenuation=1.0,
):
    """Continue from the tangent of the body and turn to a smooth cap.

    A straight line to the first interior ring flips the vertex normals
    wherever the cut passes through a flared surface. Insert a circular
    arc in each boundary-normal plane, then use a harmonic extension of
    its inner rim. Every new vertex and triangle belongs to the disk.
    """
    if (
        min(radius, spacing, blur, pitch, span) <= 0
        or layers < 3
        or not 0.0 < attenuation <= 1.0
    ):
        raise ValueError("Invalid closure dimensions")
    rim = loop(t, len(v))
    raw = v[rim].astype(float)
    lengths = np.linalg.norm(np.roll(raw, -1, 0) - raw, axis=1)
    if np.min(lengths) <= 0.0:
        raise ValueError("Collapsed opening")
    s = np.r_[0.0, np.cumsum(lengths)]
    length = s[-1]
    s /= length
    count = max(48, int(round(length / (spacing * span))))
    q = np.linspace(0.0, 1.0, count + 1)
    ring = periodic(s, q[:-1], raw)

    def low(a):
        return gaussian_filter1d(a, blur * span * count / length, axis=0, mode="wrap")

    arc = low(ring)
    tangent = unit(np.roll(arc, -1, 0) - np.roll(arc, 1, 0))
    n = low(periodic(s, q[:-1], normals(v, t)[rim]))
    forward = unit(np.cross(tangent, n))
    outward = unit(np.cross(forward, tangent))
    radial = harmonic(arc, 0.978, attenuation) - arc
    end = unit(np.cross(radial, tangent))
    angle = np.arctan2(scalar(end, forward), scalar(end, outward))
    angle = np.where(angle < -0.5 * np.pi, angle + 2 * np.pi, angle)
    angle = np.clip(low(angle), 0.32, np.pi)
    # The first short ring uses original arclength samples. Every
    # boundary edge keeps its two endpoints and the cut is reversible.
    res = [v]
    tri = [t]
    offset = len(v)
    u = s
    prev = rim
    for layer in range(1, layers + 1):
        frac = layer / layers
        a = angle[:, None] * frac
        change = (np.sin(a) * forward + (np.cos(a) - 1.0) * outward) * (radius * span)
        base = ring + (arc - ring) * (frac * frac * (3.0 - 2.0 * frac))
        if layer == 1:
            xy = raw + periodic(q, s[:-1], change)
            w = s
        else:
            xy = base + change
            w = q
        new = np.arange(offset, offset + len(xy), dtype="i")
        tri.append(bridge(prev, new, u, w))
        res.append(xy)
        offset += len(xy)
        u = w
        prev = new
    opened = np.vstack(res)
    skin = np.int32(np.vstack(tri))
    z, f, record = seal(
        opened, skin, span, pitch=pitch, rounding=0.0, attenuation=attenuation
    )
    if attenuation != 1.0:
        record["attenuation"] = attenuation
    record.update(
        vertices=len(v),
        triangles=len(t),
        inferredFaces=len(f) - len(t),
        attachmentEdges=len(rim),
        roundOverMm=radius * span,
        arcLayers=layers,
    )
    return z, f, record


def soften(
    v,
    t,
    images,
    span,
    *,
    radius=0.061,
    low=0.113,
    high=0.33,
    sweeps=6,
    sweep=0.026,
    retain=0.23,
    expand=0.82,
    hold=0.78,
    limit=0.008,
):
    """Estimate integrated surface turn using two heat radii on the actual mesh.
    No motion in smooth material. Redistribute area on a ridge by compensating
    local mean curvature without contracting the full object.
    """
    g = average(t, len(v))
    k = iterations(v, t, radius * span)
    n = normals(v, t)
    mean = smooth(g, np.float32(n), k)
    curved = 1.0 - np.minimum(1.0, np.linalg.norm(mean, axis=1))
    risk = ramp(low, high, curved)
    if not risk.any():
        return np.zeros_like(v), dict(affected=0)
    # Protect a high curvature patch that matches the same turning in the capture.
    support = strength(v, t, images, span, g)
    direct = ramp(0.12, 0.82, mean @ images[0].camera.R[2]) * ramp(0.3, 0.72, support)
    thin = risk * (1.0 - hold * direct) * (1.0 - hold * ramp(0.36, 0.88, support))
    influence = np.float32(smooth(g, np.float32(thin), max(2, k // 9)))
    k = iterations(v, t, sweep * span)
    x = v.astype(float)
    history = []
    for _ in range(sweeps):
        nf = normals(x, t)
        center = smooth(g, np.float32(x), k)
        wind = smooth(g, np.float32(nf), k)
        change = center - x
        change -= retain * smooth(g, np.float32(change), k)
        # Reinflate gently in the local mean direction. Saturate curvature
        # at a half turn, where the normal becomes undefined.
        spread = 1.0 - np.linalg.norm(wind, axis=1)
        change += wind * (spread * span * sweep * expand)[:, None]
        change *= influence[:, None] / np.hypot(
            1.0, np.linalg.norm(change, axis=1, keepdims=True) / (limit * span)
        )
        x, log = safe(x, t, change)
        history.append([log["orientation"], log["initialContacts"]])
    return x - v, dict(
        active=int((influence > 0).sum()),
        high=int((influence > 0.5).sum()),
        passes=history,
    )
