"""Motion signals evaluated along independently tracked pieces of skin.

A fixed ray can see different material after a cheek rises. Here we retain
the original barycentric location, test its continued visibility and follow
both the photo and mesh tracks to their respective destinations.
"""

from dataclasses import dataclass
import cv2
import numpy as np
from .projection import draw, unit
from .markers import View, Markers, detect, rows, pairs, norm, strain
from .measure import blur, support, chord


def values(image, xy):
    return cv2.remap(
        image.astype("f", copy=False), xy[:, None].astype("f"), None, cv2.INTER_LINEAR
    )[:, 0]


def anchors(lens, screen, tri, start, xy):
    """Integer pixel centres, perspective-correct interpolation."""
    x, y = xy.T
    if xy.dtype.kind not in "ui" or np.any(
        (x < 0) | (x >= screen.hit.shape[1]) | (y < 0) | (y >= screen.hit.shape[0])
    ):
        raise ValueError("Check anchor coordinates")
    hit = screen.hit[y, x]
    ids = tri[hit.clip(min=0)]
    uv = screen.bary[y, x]
    w = np.c_[1 - uv.sum(1), uv]
    w[hit < 0] = [1, 0, 0]
    z = lens.project(start)[:, 2][ids]
    a = w / (1 - z * lens.inverse)
    return ids, a / a.sum(1, keepdims=True)


def interpolate(mesh, binding):
    ix, b = binding
    return np.einsum("ijk,ij->ik", mesh[ix], b)


def original(plane, xy):
    return (
        xy - (np.array(plane.size) - 1) * 0.5
    ) * plane.step / plane.pitch + plane.center


@dataclass(frozen=True)
class Surface:
    basis: View
    marks: Markers
    links: np.ndarray
    support: np.ndarray
    dz: np.ndarray
    dn: np.ndarray
    space: np.ndarray
    normal_noise: np.ndarray
    depth_noise: np.ndarray
    stretch: np.ndarray
    disagreement: np.ndarray
    screen: np.ndarray


def survey(pair, v, t):
    """Everything up to here depends on the captures and their frozen template."""
    plane, cam = pair.plane, pair.camera
    s = draw(cam, plane, v, t, np.ones(len(t), "u1"))
    m = detect(pair.rest, pair.live, plane.step, (pair.regions.ids > 0) & (s.hit >= 0))
    p = m.xy
    q = p + m.travel / plane.step
    x, y = p.astype(int).T
    P = interpolate(v, anchors(cam, s, t, v, p.astype(int)))
    zone = pair.regions.ids[y, x]
    use = m.usable & (s.normal[y, x, 2] > 0.37)
    observed = []
    sigma = 0.8 / plane.step
    for a, b in pair.reference:

        def take(r, xy):
            ok = support(r.valid, plane.step, 1.0)
            z = blur(r.z, r.valid, sigma)
            n = unit(values(blur(r.normal, r.valid, sigma), xy))
            keep = values(ok, xy) > 0.99
            return z, n, keep & (n[:, 2] > 0.36)

        z0, n0, first = take(a, p)
        z1, n1, last = take(b, q)
        region = a.valid & b.valid & pair.regions.anchor & (s.hit >= 0)
        if region.sum() < max(70, 0.28 * pair.regions.anchor.sum()):
            raise ValueError("Missing range anchor")
        d0 = values(z0, p) - np.median((z0 - s.depth)[region])
        d1 = values(z1, q) - np.median((z1 - s.depth)[region])
        space = np.stack(
            [cam.back(np.c_[original(plane, xy), z]) for xy, z in [(p, d0), (q, d1)]]
        )
        observed.append((d1 - d0, n1 - n0, first & last, space))
    (za, na, ga, sa), (zb, nb, gb, sb) = observed
    usable = ga & gb & use
    view = View(P, rows(cam, P, m.travel, plane.pitch), m.travel, zone, use)
    links = pairs(view, plane.step, p)
    a, b = [strain(*space, links) for space in (sa, sb)]
    return Surface(
        view,
        m,
        links,
        usable,
        0.5 * (za + zb),
        0.5 * (na + nb),
        0.5 * (sa + sb),
        0.5 * chord(na - nb),
        0.5 * abs(za - zb),
        0.5 * (a + b),
        0.5 * abs(a - b),
        strain(p, q, links),
    )


@dataclass(frozen=True)
class Performance:
    motion: np.ndarray
    visible: np.ndarray
    dz: np.ndarray
    dn: np.ndarray
    space: np.ndarray
    stretch: np.ndarray
    screen: np.ndarray


def performance(pair, surface, screens, rest, action, t):
    """The sculpt can remove support, but cannot select new reference sites."""
    a, b = screens
    cam, plane = pair.camera, pair.plane
    m = surface.marks
    x, y = m.xy.astype(int).T
    anchor = anchors(cam, a, t, rest, m.xy.astype(int))
    A, B = [interpolate(v, anchor) for v in (rest, action)]
    q = cam.project(B)
    dest = plane.uv(q[:, :2])
    d = (dest - m.xy) * plane.step
    ix, iy = np.rint(dest).astype(int).T
    h, w = a.hit.shape
    bounds = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
    i, j = ix.clip(0, w - 1), iy.clip(0, h - 1)
    # A different lip or a fold may be in front of this material point.
    same = abs(b.depth[j, i] - q[:, 2]) < max(1.05, 2.7 * plane.step)
    on = (
        bounds
        & same
        & (a.part[y, x] == 1)
        & (b.part[j, i] == 1)
        & (a.normal[y, x, 2] > 0.37)
        & (b.normal[j, i, 2] > 0.32)
        & surface.basis.valid
    )
    sigma = 0.8 / plane.step
    first, last = [
        unit(values(blur(u.normal, u.part == 1, sigma), p))
        for u, p in ((a, m.xy), (b, dest))
    ]
    ref = pair.regions.anchor & (a.part == 1) & (b.part == 1)
    if ref.sum() < max(70, 0.28 * pair.regions.anchor.sum()):
        raise ValueError("Missing mesh range anchor")
    offset = np.median((b.depth - a.depth)[ref])
    dz = q[:, 2] - cam.project(A)[:, 2] - offset
    # Invalid anchors do not have a meaningful length. Leave these links
    # ungraded, even when both endpoint positions happen to coincide.
    links = surface.links
    eligible = on[links[:, 0]] & on[links[:, 1]]
    stretch = np.full(len(links), np.nan)
    stretch[eligible] = strain(A, B, links[eligible])
    return Performance(
        d, on, dz, last - first, np.stack([A, B]), stretch, strain(m.xy, dest, links)
    )


def compatibility(surfaces):
    """Return counts per marker. A second camera can support one component
    of travel. It cannot certify the full vector, a strain or identity.
    """
    from .markers import compare

    names = list(surfaces)
    counts = {n: np.zeros((len(surfaces[n].marks.xy), 2), int) for n in names}
    matches = {}
    for i, name in enumerate(names):
        for other in names[i + 1 :]:
            m = compare(surfaces[name].basis, surfaces[other].basis)
            matches[name, other] = m
            for key, idx in ((name, m.first), (other, m.second)):
                counts[key][idx, m.accepted.astype(int)] += 1
    return counts, matches


def differential(surface, fit, zone, at_least=20):
    """Report sensitivity to common translation without overwriting raw tracks.

    A broad anchor can move too. Retain its own scatter and motion in each
    measurement. Fail closed if too little reference area remains visible.
    """
    s = surface
    valid = s.basis.valid & (s.basis.zone == zone)
    use = valid & fit.visible
    n = int(use.sum())
    diag = dict(anchor_sites=n, anchor_candidates=int(valid.sum()))
    if n < at_least or n < 0.9 * valid.sum():
        return None, None, diag
    a, b = s.marks.travel, fit.motion
    x, y = [np.median(t[use], axis=0) for t in (a, b)]
    diag.update(
        photo_anchor=x.tolist(),
        mesh_anchor=y.tolist(),
        photo_scatter=float(np.median(norm(a[use] - x))),
        mesh_scatter=float(np.median(norm(b[use] - y))),
    )
    return a - x, b - y, diag


def lanes(surface, fit, checks, anchor=None):
    """Metric samples and stable station ids before aggregation."""
    s = surface
    m = s.marks
    ok = s.basis.valid
    shown = fit.visible
    ids = np.arange(len(ok))
    if (
        checks.shape != (len(ok), 2)
        or checks.dtype.kind not in "iu"
        or np.any(checks < 0)
    ):
        raise ValueError("Check view agreement")
    shared = (checks[:, 0] == 0) & (checks[:, 1] > 0)

    def one(name, take, valid, source, result, cost):
        return name, s.basis.zone, ids, take, valid, source, result, cost

    miss = norm(fit.motion - m.travel)
    yield one("travel", ok, shown, norm(m.travel), norm(fit.motion), miss)
    if anchor is not None:
        a, b, meta = differential(s, fit, anchor)
        if a is None:
            yield one(
                "relative",
                ok & (s.basis.zone != anchor),
                np.zeros_like(shown),
                miss,
                miss,
                miss,
            )
        else:
            yield one(
                "relative",
                ok & (s.basis.zone != anchor),
                shown,
                norm(a),
                norm(b),
                norm(a - b),
            )
    yield one("paired", ok & shared, shown, norm(m.travel), norm(fit.motion), miss)
    yield one(
        "lift",
        ok,
        shown,
        -m.travel[:, 1],
        -fit.motion[:, 1],
        abs(fit.motion[:, 1] - m.travel[:, 1]),
    )
    yield one(
        "depth",
        s.support & (s.depth_noise < 1.6),
        shown,
        s.dz,
        fit.dz,
        abs(s.dz - fit.dz),
    )
    yield one(
        "turn",
        s.support & (s.normal_noise < 6.0),
        shown,
        chord(s.dn),
        chord(fit.dn),
        chord(s.dn - fit.dn),
    )
    i, j, axis = s.links.T
    seen = shown[i] & shown[j]
    both = s.support[i] & s.support[j] & (s.disagreement < 5.0)
    for key, side in (("lateral", 0), ("vertical", 1)):
        subset = axis == side
        code = i * len(ok) + j
        yield key, s.basis.zone[i], code, subset, seen, s.screen, fit.screen, abs(
            s.screen - fit.screen
        )
        yield key + "3d", s.basis.zone[
            i
        ], code, subset & both, seen, s.stretch, fit.stretch, abs(
            s.stretch - fit.stretch
        )
