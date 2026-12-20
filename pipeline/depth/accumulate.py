"""Grow a surface behind all previously accepted projections.

The proposed range at a new pixel is a scalar on its own calibrated camera
ray. Test the surrounding depth constraints before triangulation and again
on the actual faces. The first view has an additional continuous envelope.
The new view may remain incomplete where the evidence conflicts.
"""

import numpy as np
from pathlib import Path
import cv2, ctypes
from native_build import shared_object
from base import ROOT, unit, ramp
from .locks import History
from .junction import settle
from .section import raster_camera
from .membrane import solve
from .occlusion import Shadow
from .turn import apron
from .extension import pack, stitch
from .overlap import slope_map
from .reconcile import EDGES
from types import SimpleNamespace
from raster import interp


def projective(cam):
    k = getattr(cam, "inverse_distance", 0.0)
    center = getattr(cam, "center", cam.offset[:2])
    origin = cam.unproject(np.r_[center, cam.offset[2]])
    rt = np.column_stack([cam.R, -cam.R @ origin])
    constant = np.float64([0.0, 0.0, 0.0, 1.0])
    denom = constant - k * rt[2]
    return np.stack(
        [
            cam.scale * rt[0] + center[0] * denom,
            -cam.scale * getattr(cam, 'aspect', 1.0) * rt[1] + center[1] * denom,
            rt[2] + cam.offset[2] * constant,
            denom,
        ]
    )


def seek(camera, xy, z, history, low, high, *, stride=1.0, margin=0.5, shrink=1, iterations=6):
    z = np.asarray(z)
    xy = np.asarray(xy)
    if (
        z.ndim != 1
        or xy.shape != (len(z), 2)
        or not np.isfinite(xy).all()
        or not np.isfinite(z).all()
        or not np.isfinite(stride)
        or stride <= 0
        or shrink < 0
        or not history.locks
        or len(history.locks) > 16
    ):
        raise ValueError("Invalid ray search")
    source = Path(__file__).with_suffix(".cpp")
    lib = shared_object(
        source,
        ROOT / ".cache/libaccumulate.so",
        ["-std=c++17", "-O3", "-shared", "-fPIC"],
        stdlib=True,
    )
    test = ctypes.CDLL(str(lib)).cap_rays
    test.argtypes = (
        [ctypes.c_int] * 2 + [ctypes.c_void_p] * 6 + [ctypes.c_float, ctypes.c_int, ctypes.c_void_p]
    )
    test.restype = ctypes.c_int
    matrices = np.ascontiguousarray([projective(k.camera) for k in history.locks], dtype=float)
    dims = np.ascontiguousarray([k.depth.shape[::-1] for k in history.locks], dtype="i")

    def blocked(lock):
        d = lock.depth
        if shrink:
            d = cv2.erode(d, np.ones((2 * shrink + 1,) * 2, "uint8"))
        return np.ascontiguousarray(d - margin / lock.camera.scale, "f")

    arrays = [blocked(k) for k in history.locks]
    ptr = np.array([a.ctypes.data for a in arrays], dtype=np.uintp)
    q = np.column_stack([xy, z])
    xyz = camera.unproject(q)
    slopes = camera.unproject(q + np.array([0.0, 0.0, 1.0])) - xyz
    xyz = np.ascontiguousarray(xyz, "f")
    slopes = np.ascontiguousarray(slopes, "f")
    limits = np.ascontiguousarray(
        np.column_stack([np.broadcast_to(low, z.shape), np.broadcast_to(high, z.shape)]), "f"
    )
    if not np.isfinite(limits).all():
        raise ValueError("Unbounded search interval")
    out = np.empty(len(q), "f")
    status = test(
        len(q),
        len(arrays),
        *(a.ctypes.data for a in [matrices, dims, ptr, xyz, slopes, limits]),
        stride,
        iterations,
        out.ctypes.data,
    )
    if status:
        raise RuntimeError("Invalid number of committed cameras")
    return out


def lock(f, mesh, views):
    q, t, n = mesh
    hist = History(f)
    for name, lens, domain in views:
        hist.accept(name, lens, q, t, np.zeros_like(domain, bool))
    return hist


def project(f, cam, mesh, domain):
    q, t, n = mesh
    hit, bar, d = raster_camera(cam, cam.project(f.unproject(q)), t, *domain.shape[::-1])
    ok = hit >= 0
    m = np.zeros((*domain.shape, 3), "f")
    m[ok] = (
        ((interp(n, t, hit[ok], bar[ok]) - 127.5) / np.float32([-127.5, 127.5, 127.5]))
        @ f.R
        @ cam.R.T
    )
    return ok, d, unit(m)


def smooth(d, valid, pitch, span, w, *, length=0.08, prior=0.02):
    pairs = [(np.s_[:, :-1], np.s_[:, 1:]), (np.s_[:-1], np.s_[1:])]
    edges = [valid[a] & valid[b] for a, b in pairs]
    return solve(
        d * w / (w + prior),
        (w + prior) / (pitch * span * length) ** 2,
        (0.0, 0.0),
        edges,
        iterations=32,
    )


def target(cam, z, domain, d, m, observed, span, *, length=0.055):
    sim = np.sum(observed * m, axis=2)
    diff = d - z
    w = (
        (d > -9999)
        * domain
        * ramp(0.72, 0.97, sim)
        * ramp(0.01, 0.38, observed[:, :, 2])
        / (1 + (diff / (span * 0.20)) ** 4)
    )
    field = smooth(diff, domain, cam.scale, span, w, length=length, prior=0.012)
    return z + field


def probe(
    f,
    cam,
    mesh,
    domain,
    z,
    n,
    span,
    hist,
    *,
    length=0.055,
    eps=0.04,
    reach=0.6,
    shrink=1,
    more=0.0,
    debug=True,
):
    if not (span > 0 and domain.any() and np.isfinite(z[domain]).all()):
        raise ValueError("Missing range in observation")
    ok, d, m = project(f, cam, mesh, domain)
    goal = target(cam, z, domain, d, m, unit(n), span, length=length)
    request = domain & ((~ok) | (goal > d - eps))
    if more:
        request = domain & ((~ok) | (goal > d - more * span))
    y, x = np.nonzero(request)
    lower = np.maximum(-reach * span, d[y, x] - goal[y, x] + 0.01)
    upper = np.minimum(reach * span, np.maximum(0.05 * span, lower + 0.02 * span))
    delta = seek(
        cam, np.c_[x, y], goal[y, x], hist, lower, upper, shrink=shrink, stride=0.006 * span
    )
    new = np.zeros_like(request)
    new[y, x] = np.isfinite(delta)
    g = np.zeros_like(goal)
    g[y, x] = np.nan_to_num(delta)
    if debug:
        count = np.isfinite(delta)
        print(
            "rays",
            domain.sum(),
            "visible",
            (domain & ok).sum(),
            "hidden",
            (~ok & domain).sum(),
            "requested",
            len(y),
            "legal",
            new.sum(),
            "fresh",
            (new & ~ok).sum(),
            "blocked",
            (domain & ~ok & ~new).sum(),
            "shift",
            np.percentile(delta[count], [0, 2, 10, 50, 90, 98, 100]).round(2)
            if count.any()
            else [],
        )
    return (ok, d, m), goal, new, g


def restrict(
    camera, desired, mask, history, span, *, shrink=1, reach=0.7, padding=0.75, stride=0.004
):
    y, x = np.nonzero(mask)
    offsets = seek(
        camera,
        np.c_[x, y],
        desired[y, x],
        history,
        -span * reach,
        span * reach,
        stride=stride * span,
        margin=padding,
        shrink=shrink,
    )
    field = np.zeros_like(desired)
    field[y, x] = offsets
    allowed = mask & np.isfinite(field)
    return allowed, np.nan_to_num(field)


def dilate(mask, size):
    return cv2.dilate(np.uint8(mask), np.ones((2 * size + 1,) * 2, "uint8")) > 0


def integrate(
    cam,
    goal,
    old,
    cover,
    fresh,
    codes,
    history,
    span,
    *,
    length=0.086,
    width=0.08,
    attachment=0.025,
    cut=6.0,
    amount=0.98,
    soften=1.6,
    stages=(0.001, 0.008, 0.040),
    margin=0.39,
    shrink=1,
    reach=0.7,
    safe=0.29,
):
    """Integrate observed slopes with soft upper and lower bounds.

    Rays can hit more than one admissible interval. Project to the nearest
    interval again after each relaxation. The bounds here are a prior only.
    All resulting triangles are still subject to the geometric veto.
    """
    if not fresh.any():
        return goal.copy(), np.zeros_like(cover)
    # Perform all integration in a bounding rectangle with 1 sample halo.
    # Gradients are determined by the camera-space reference slopes,
    # and old geometry supplies a range constraint on shared edges only.
    pitch = cam.scale
    dx, dy, inc = slope_map(cam, goal, unit(codes), 0.18)
    fixed = (old > -9999.0) & (~fresh) & dilate(fresh, 1)
    valid = fresh | fixed
    yy, xx = np.nonzero(valid)
    sl = np.s_[yy.min() : yy.max() + 1, xx.min() : xx.max() + 1]
    measured = goal[sl]
    new = fresh[sl]
    active = valid[sl]
    touched = fixed[sl]
    source = np.where(touched, old[sl], measured)
    links = []
    gradients = []
    for (a, b), g in zip(EDGES, [dx[sl], dy[sl]]):
        both = active[a] & active[b] & (new[a] | new[b])
        tg = 0.5 * (g[a] + g[b])
        diff = measured[b] - measured[a]
        wt = 1.0 / (1.0 + ((diff - tg) * pitch / cut) ** 4)
        boundary = touched[a] | touched[b]
        wt[boundary] *= attachment / (
            1.0 + ((source[b] - source[a])[boundary] / (span * width)) ** 4
        )
        cos = np.minimum(inc[sl][a], inc[sl][b])
        gradients.append(diff + amount * ramp(0.04, 0.19, cos) * (tg - diff))
        links.append(both * wt)
    weight = np.where(new, 1.0 / (length * span * pitch) ** 2, 1.0e4).astype("f")
    ans = solve(source, weight, gradients, links, iterations=36)
    ceiling = np.where(new, np.inf, source)
    floor = np.where(new, -np.inf, source)
    for fidelity in stages:
        dst = goal.copy()
        dst[sl][new] = ans[new]
        # Determine the boundary of the allowed interval, aiming *inside*
        # the previous silhouettes. This margin is only a solver prior.
        _, dz = restrict(
            cam, dst, fresh, history, span, reach=reach, padding=margin, shrink=shrink, stride=0.006
        )
        dr = dz[sl]
        hi = (dr < 0.0) & new
        lo = (dr > 0.0) & new
        ceiling[hi] = np.minimum(ceiling[hi], ans[hi] + dr[hi] - soften / pitch)
        floor[lo] = np.maximum(floor[lo], ans[lo] + dr[lo] + soften / pitch)
        cross = floor >= ceiling
        ceiling[cross & lo] = np.inf
        floor[cross & hi] = -np.inf
        over = (ans > ceiling) | (ans < floor)
        w = over * fidelity
        allowed = np.maximum(floor, np.minimum(ans, ceiling))
        target = (source * weight + w * allowed) / (weight + w)
        ans = solve(target, weight + w, gradients, links, initial=ans, iterations=32)

    dst = goal.copy()
    dst[sl][new] = ans[new]
    ok, dz = restrict(
        cam, dst, cover, history, span, reach=reach, padding=safe, shrink=shrink, stride=0.003
    )
    dst[ok] += dz[ok]
    return dst, ok


def fuse(
    f,
    cam,
    mesh,
    domain,
    goal,
    n,
    span,
    hist,
    status,
    new,
    g,
    base_count,
    *,
    overlap=6,
    shrink=1,
    blend=2.0,
    damp=0.8,
    passes=2,
    tangents=False,
    horizon=0.7,
    padding=0.5,
    edge=0.25,
    midpoint=True,
):
    ok, d, m = status
    request = domain & (~ok | new)
    support = domain & dilate(request, overlap)
    filled = new.copy()
    outer = support & ~new
    dz = g.copy()
    if outer.any():
        here, away = restrict(
            cam, goal, outer, hist, span, shrink=shrink, reach=horizon, padding=padding
        )
        filled |= here
        dz[here] = away[here]
    # Spread the change in range away from occupied rays.
    if not filled.any():
        return mesh
    if tangents:
        corrected, there = integrate(
            cam, goal, d, filled, filled & new, n, hist, span, shrink=shrink, reach=horizon
        )
        lost = filled & ~there
        corrected[lost] = goal[lost] + dz[lost]
        # A first search deliberately keeps clear of the earlier rims.
        # Retry unresolved samples with subpixel steps. This only proposes
        # triangles. The unchanged front shadow and visibility gates follow.
        extra = domain & ~ok & ~filled
        if extra.any():
            here, away = restrict(
                cam, goal, extra, hist, span, shrink=0, reach=0.90, padding=0.25, stride=0.001
            )
            corrected[here] = goal[here] + away[here]
            filled |= here
    else:
        field = dz.copy()
        for _ in range(passes):
            gate = filled & (abs(field) > 0.001)
            smooth_d = smooth(
                field, filled, cam.scale, span, gate.astype("f"), length=0.018, prior=0.03
            )
            field = np.minimum(dz, smooth_d)
            field = np.where(dz > 0, np.maximum(dz, field), field)
        corrected = goal + field
        if passes:
            here, away = restrict(
                cam, corrected, filled, hist, span, shrink=shrink, reach=0.1, padding=padding
            )
            filled &= here
            corrected[here] += away[here]
    pos, t, codes = apron(cam, corrected, n, filled, domain, edge)
    q = np.float32(f.project(pos))
    n1 = np.uint8(
        np.rint(
            np.clip(127.5 + (codes @ cam.R @ f.R.T) * np.float32([-127.5, 127.5, 127.5]), 0, 255)
        )
    )
    shadow = Shadow(f, hist.locks[0].depth.shape[::-1], mesh[0], mesh[1][:base_count])
    blocked = shadow.test(q, t)
    initial = len(t)
    t = t[~blocked]
    t, removed = hist.clip(q, t, single_pass=True)
    if midpoint:
        for i, k in enumerate(hist.locks[1:]):
            scale = 2
            depth = History(f)
            cam2 = k.camera.resample(scale, origin=(0.5 * (scale - 1),) * 2)
            depth.accept(
                k.name,
                cam2,
                *mesh[:2],
                np.zeros(tuple((np.array(k.depth.shape) - 1) * scale + 1), bool),
            )
            t, drops = depth.clip(q, t, single_pass=True)
            print("midpoint", drops)
            del depth
    print("candidate", initial, "outside", blocked.sum(), "too close", removed, "accepted", len(t))
    if not len(t):
        return mesh
    full = pack(mesh, (q, t, n1))
    proxy = SimpleNamespace(
        f=f, c=cam, domain=domain, tri=mesh[1], w=domain.shape[1], h=domain.shape[0], normalb=n
    )
    result = stitch(proxy, full, length=blend, limit=1.6, smooth=damp) if blend else full
    return result


def extend(f, cam, mesh, views, domain, z, n, span, base_count, *, reconcile=False, **options):
    """Commit a single observation with previously sampled backgrounds locked."""
    if not views or views[0][1] is not f:
        raise ValueError("First view must identify the organised front grid")
    if len(views) > 16 or not (0 < base_count <= len(mesh[1])):
        raise ValueError("Invalid prior surface")
    history = lock(f, mesh, views)
    status, goal, new, g = probe(f, cam, mesh, domain, z, n, span, history)
    patch = fuse(
        f, cam, mesh, domain, goal, n, span, history, status, new, g, base_count, **options
    )
    if not reconcile or len(patch[1]) == len(mesh[1]):
        return patch
    finished = settle(f, cam, mesh, patch, history, base_count, domain, z, n, span)
    if finished is patch or not options.get("blend", 2.0):
        return finished
    # The geometry solve may expose different faces along a previous silhouette.
    # Run the same normal continuation at the new boundary, preserving the old codes.
    return stitch(
        SimpleNamespace(
            f=f, c=cam, domain=domain, tri=mesh[1], w=domain.shape[1], h=domain.shape[0], normalb=n
        ),
        finished,
        length=options.get("blend", 2.0),
        limit=1.6,
        smooth=options.get("damp", 0.8),
    )
