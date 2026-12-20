"""Cross-camera support for a fold, independent of subject and anatomy.

The change of direction across a patch has a sign. A second feature can
create the right *amount* of curvature in the wrong direction or location.
Compare the vector change on identical pixels, then integrate the winning
observations as a displacement of the shared triangulation.
"""

import numpy as np
from base import unit, ramp
from raster import interp
from depth.section import raster_camera
from depth.shell.screen import differential, lowpass
from depth.shell.normal_fit import scalar
from depth.shell.outline import constraints
from depth.shell.strain_fit import principal, motion_axis
from depth.shell.surface import normals
from depth.shell.field_axis import field_axis
from relief_field import project_field
from surface_flow import distribute, walk, heat


def support(a, b, noise=0.067):
    """Fraction of a measured vector corroborated by the second vector."""
    if noise <= 0:
        raise ValueError("Invalid uncertainty")
    square = scalar(a, a)
    return np.clip(scalar(a, b) / np.maximum(noise**2, square), 0.0, 1.0)


def observe(
    x,
    t,
    n,
    broad,
    e,
    span,
    *,
    pitch,
    band,
    margin,
    angle,
    detail,
    tilt,
    incidence,
    noise,
):
    c, m, sdf, z, target, reliable, _ = constraints(e, pitch * span)
    hit, bar, d = raster_camera(
        c, np.float32(c.project(x)), t, *m.shape[::-1], exterior_only=True
    )
    visible = hit >= 0
    common = m & visible & (reliable > 0.56)
    ij = np.where(common)
    count = len(ij[0])
    out = np.zeros((len(x), 7), "f")
    if not count:
        return out, 0
    size = c.scale * span
    actual = np.zeros_like(target, dtype="f")
    actual[ij] = unit(interp(n, t, hit[ij], bar[ij])) @ np.float32(c.R.T)
    a = actual[ij]
    b = target[ij]
    # The same neighbourhood on the two grids. Subtract the same field
    # before comparing turns. A smooth tilt should not create a ridge.
    sigma = max(0.68, size * band)
    low = lowpass(actual, common, sigma)[ij]
    ref = lowpass(target, common, sigma)[ij]
    turn = a - low
    desired = b - ref
    align = support(turn, desired, noise)
    residual = b - a
    dc = ref - low
    delta = tilt * dc + detail * (residual - dc)
    amount = np.linalg.norm(residual, axis=1)
    view = unit(differential(c, np.stack([ij[1], ij[0], d[ij]], axis=1))[2])
    carrier = interp(broad, t, hit[ij], bar[ij])
    facing = np.clip(scalar(view, carrier), 0.0, 1.0)
    cosine = scalar(a, b)
    # A bad match can reject an existing line, but cannot stamp one
    # into the other surface. Retain its negative evidence below.
    active = ramp(0.0, margin, sdf[ij] / size) * ramp(-0.18, 0.39, b[:, 2])
    weight = active * ramp(-0.36, 0.42, cosine) / np.hypot(1.0, amount / angle)
    merit = (0.12 + 0.88 * facing**incidence) * np.sqrt(np.clip(a[:, 2], 0.0, 1.0))
    weight *= merit
    power = np.linalg.norm(turn, axis=1)
    evidence = active * ramp(noise, noise * 3.0, power)
    test = evidence * ramp(noise, noise * 3.0, amount)
    # The sign is in the common camera, and the proposed rotation
    # is back in object space before different cameras meet.
    values = np.column_stack(
        [
            weight,
            weight[:, None] * (delta @ np.float32(c.R)),
            evidence * align,
            test * (1.0 - align),
            active,
        ]
    )
    distribute(out, t[hit[ij]], bar[ij], values)
    return out / (size**2), count


def choose(score, power):
    """Relative precision over a neighbourhood, not a per-pixel winner."""
    if power < 0 or (score < 0).any():
        raise ValueError("Invalid precision")
    top = score.max(axis=1, keepdims=True)
    return (score / np.maximum(1.0e-12, top)) ** power


def refine(
    v,
    t,
    images,
    span,
    *,
    pitch=0.0048,
    band=0.05,
    margin=0.047,
    angle=0.43,
    noise=0.058,
    detail=1.22,
    tilt=0.56,
    incidence=2.0,
    cardinal=4.5,
    reserve=0.23,
    authority=2.1,
    local=0.09,
    winner=2.5,
    window=0.191,
    reach=0.089,
    vertex=0.73,
    stretch=0.064,
    clip=0.021,
    prior=0.51,
    guard=0.88,
    rounding=0.043,
    rays=0.68,
    power=5.0,
    floor=0.04,
    equations=False,
):
    if (
        min(
            span,
            pitch,
            band,
            margin,
            noise,
            angle,
            authority,
            local,
            rounding,
            reach,
            clip,
            window,
            floor,
        )
        <= 0
    ):
        raise ValueError("Invalid spatial or angular scale")
    if min(incidence, tilt, detail, stretch, prior) < 0 or any(
        not 0 <= z <= 1 for z in [guard, rays, vertex]
    ):
        raise ValueError("Invalid evidence weights")
    x = np.float32(v)
    n = normals(x, t)
    g = walk(x, t)
    broad = field_axis(x, t, span * window)
    views = principal(images, cardinal, reserve)
    scale = span**2 / g[1]
    strength = np.zeros((len(v), len(views)), "f")
    measures = []
    protected = np.zeros(len(v), "f")
    contrary = np.zeros(len(v), "f")
    stats = {}
    for i, e in enumerate(views):
        r, count = observe(
            x,
            t,
            n,
            broad,
            e,
            span,
            pitch=pitch,
            band=band,
            margin=margin,
            angle=angle,
            detail=detail,
            tilt=tilt,
            incidence=incidence,
            noise=noise,
        )
        stats[e.name] = count
        r *= scale
        vote = e.gain * (authority if i == 0 else 1.0)
        if vote <= 0:
            measures.append((np.zeros(0, int), np.zeros((0, 4), "f")))
            continue
        strength[:, i] = r[:, 0] * vote
        keep = r[:, 0] > 0
        measures.append((np.where(keep)[0], r[keep, :4] * vote))
        protected = np.maximum(protected, r[:, 4] / np.maximum(0.17, r[:, 6]))
        contrary = np.maximum(contrary, r[:, 5] / np.maximum(0.17, r[:, 6]))
    score = np.maximum(0.0, heat(g, strength, local * span))
    fractions = choose(score, winner)
    data = np.zeros((len(v), 4), "f")
    for i, (ids, row) in enumerate(measures):
        data[ids] += row * fractions[ids, i, None]
    del strength, measures
    certainty = data[:, 0] / (data[:, 0] + floor)
    proposal = data[:, 1:] / np.maximum(1.0e-10, data[:, :1])
    variation = heat(g, np.column_stack([protected, contrary, n]), span * rounding)
    # A coherent change seen in even one view may be real. Only remove
    # detail if there is conflicting evidence and no aligned observation.
    lost = ramp(0.055, 0.4, variation[:, 1]) * (
        1.0 - guard * ramp(0.028, 0.28, variation[:, 0])
    )
    lost *= prior
    guide = unit(variation[:, 2:])
    w = certainty + lost
    change = proposal * certainty[:, None] + (guide - n) * lost[:, None]
    target = unit(n + change / np.maximum(w[:, None], 1.0e-9))
    if equations:
        return n, target, w, stats
    radial = motion_axis(x, views, broad, authority=authority, power=power)
    mix = rays * ramp(0.13, 0.74, scalar(guide, radial))
    axis = unit(guide + mix[:, None] * (radial - guide))
    update, report = project_field(
        x,
        t,
        axis,
        n,
        target,
        w,
        span,
        reach=reach,
        stretch=stretch,
        vertex=vertex,
        range_delta=0.0,
        clip=clip,
    )
    return update, dict(samples=stats, unsupported=int(np.sum(lost > 0.15)), **report)
