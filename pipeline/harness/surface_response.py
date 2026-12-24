"""Fit one continuous soft-tissue response in space from the change at each camera.

Input is the same tracked material at rest and in the current pose, with
2+ independent image pairs. No optimisation of the camera or neutral surface.
Lengths in millimetres. See proof/101-alignment/RESPONSE.md.
"""

from dataclasses import dataclass
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree
from inspection.projection import draw
from inspection.measure import Reading, delta, blur, chord
from inspection.flow import texture_motion, material
from base import unit, ramp


def basis(points, free, radius=8.0):
    """Sparse moving average over a regular material-space scaffold.

    Proxy nodes near a pinned edge remain in the solve. The displacement
    always reaches zero on the fixed rim and on hidden internal sheets.
    """
    if (
        points.ndim != 2
        or points.shape[1] != 3
        or free.shape != (len(points),)
        or not np.isfinite(points).all()
        or not np.isfinite(free).all()
        or not np.all((0 <= free) & (free <= 1))
        or radius <= 0.0
    ):
        raise ValueError("Check scaffold coordinates")
    use = np.flatnonzero(free > 1.0e-6)
    if len(use) < 12:
        raise ValueError("Insufficient editable surface")
    # Use centroids so the field also follows a curved shell.
    v = points[use]
    _, ix = np.unique(np.floor((v - v.mean(0)) / radius), axis=0, return_inverse=True)
    ix = ix.ravel()
    centers = (
        np.stack([np.bincount(ix, c) for c in v.T], axis=1) / np.bincount(ix)[:, None]
    )
    pairs = cKDTree(v).sparse_distance_matrix(
        cKDTree(centers), radius * 2.52, output_type="coo_matrix"
    )
    a = np.exp(-0.5 * (pairs.data / (radius * 0.91)) ** 2) * ramp(
        2.52, 1.4, pairs.data / radius
    )
    w = sparse.csr_matrix(
        (a, (use[pairs.row], pairs.col)), shape=(len(points), len(centers))
    )
    w = sparse.diags(free / np.maximum(np.asarray(w.sum(1)).ravel(), 1.0e-9)) @ w
    return w.tocsr(), centers


def axes(matrix, vectors):
    """Rows of a scalar interpolation, dotted with a per-sample 3-vector."""
    if len(vectors) != matrix.shape[0] or vectors.shape[1] != 3:
        raise ValueError("Incompatible sample axes")
    return sparse.hstack([matrix.multiply(k[:, None]) for k in vectors.T], format="csr")


def slopes(lens, uv, z, n):
    """Optical depth derivative in mm per original pixel. +y on screen is down.

    Holding an image coordinate fixed, differentiate the perspective ray
    with respect to optical depth. Its dot with n is the foreshortening term.
    """
    direction = (uv - lens.center) * [-1, 1] * lens.inverse / lens.focal
    denom = n[:, 2] + np.sum(direction * n[:, :2], axis=1)
    # Reject grazing samples outside this helper.
    normal = n / np.maximum(0.17, denom[:, None])
    grad = normal[:, :2] * [-1.0, 1.0] * (1.0 - lens.inverse * z[:, None]) / lens.focal
    return grad, normal @ lens.R, denom


def sample(lens, mesh, screen, tri, xy):
    i, j = xy.T
    hit = screen.hit[j, i]
    if np.any(hit < 0):
        raise ValueError("Sample outside surface")
    v = tri[hit]
    a = screen.bary[j, i]
    r = np.c_[1.0 - a.sum(1), a]
    z = lens.project(mesh)[:, 2]
    inv = r / (1.0 - z[v] * lens.inverse)
    b = inv / inv.sum(1, keepdims=True)
    return sparse.csr_matrix(
        (b.ravel(), (np.arange(len(v)).repeat(3), v.ravel())), shape=(len(v), len(mesh))
    )


@dataclass
class Constraint:
    name: str
    a: sparse.csr_matrix
    b: np.ndarray
    weight: np.ndarray
    scale: float


def observe(pair, tri, rest, current, weights, *, grid=2.1, tracks=True):
    """Linearised optical thickness, slope and independent skin-track equations.

    Slope responds to *spatial gradients* of ray displacement, including surface
    advection. Skin tracks constrain the otherwise ambiguous tangential part.
    """
    cam = pair.camera
    plane = pair.plane
    images = [
        draw(cam, plane, p, tri, np.ones(len(tri), dtype="u1")) for p in (rest, current)
    ]
    model = [
        Reading(
            im.normal, im.depth, (im.hit >= 0) & (im.normal[:, :, 2] > 0.19), plane.step
        )
        for im in images
    ]
    error = max(0.2, pair.row["residual_px"][0] * pair.row["pitch"])
    m = delta(
        plane, pair.reference, model, pair.regions.anchor, sigma=1.0, registration=error
    )
    # Align to the reference sensor's spatial bandwidth. The first-order
    # position row uses the posed tangent, not the neutral image normal.
    smooth = lambda a, mask: unit(blur(a, mask, 1.0 / plane.step))
    first, last = images
    nr = [
        unit(sum(smooth(r[j].normal, r[j].valid) for r in pair.reference))
        for j in (0, 1)
    ]
    nm = [smooth(x.normal, x.valid) for x in model]
    step = max(2, round(grid / plane.step))
    iy, ix = np.indices(m["ok"].shape)
    editable = np.asarray(weights.sum(1)).ravel()
    ok = m["overlap"] & (last.normal[:, :, 2] > 0.47) & (first.normal[:, :, 2] > 0.43)
    ok &= last.sample(editable[:, None], tri).reshape(ok.shape) > 0.035
    ok &= (ix % step == 0) & (iy % step == 0)
    y, x = np.where(ok)
    xy = np.c_[x, y]
    if len(xy) < 30:
        raise ValueError("No visible editable surface")
    pix = (
        xy - (np.array(plane.size) - 1) * 0.5
    ) * plane.step / plane.pitch + plane.center
    s = sample(cam, current, last, tri, xy) @ weights
    z0, z1 = [f.depth[y, x] for f in images]
    g0, _, _ = slopes(cam, pix, z0, nm[0][y, x])
    g1, r, foreshorten = slopes(cam, pix, z1, nm[1][y, x])
    u0, _, _ = slopes(cam, pix, z0, nr[0][y, x])
    u1, _, _ = slopes(cam, pix, z1, nr[1][y, x])
    dg = (u1 - u0 - g1 + g0) / plane.pitch
    dz = (m["ref_z"] - m["mesh_z"])[y, x]
    G = axes(s, r)
    angle = m["rest_normal"][y, x]
    visible = ramp(0.37, 0.84, foreshorten) * ramp(34.0, 12.0, angle)
    # Mirror disagreement and head registration supply a per-ray precision.
    nz = np.hypot(m["noise_z"][y, x], m["stress_z"][y, x])
    nz = np.hypot(nz, max(m["anchor_mad"][:2]))
    na = np.hypot(m["noise_normal"][y, x], m["stress_normal"][y, x])
    precision = visible / (1.0 + (nz / 2.5) ** 2)
    slope = visible / (1.0 + (na / 9.0) ** 2)
    name = pair.bearing
    yield Constraint(name + "/z", G, dz, precision, 2.1)
    back = np.full(ok.shape, -1, int)
    back[y, x] = np.arange(len(xy))
    for k in (0, 1):
        nextp = xy.copy()
        nextp[:, k] += step
        keep = (nextp < plane.size).all(1)
        a = np.flatnonzero(keep)
        b = back[nextp[a, 1], nextp[a, 0]]
        use = (
            (b >= 0)
            & (abs(z1[b] - z1[a]) < step * plane.step * 1.65)
            & (abs(z0[b] - z0[a]) < step * plane.step * 1.65)
        )
        a, b = a[use], b[use]
        gain = np.sqrt(slope[a] * slope[b])
        grad = 0.5 * (dg[a, k] + dg[b, k])
        yield Constraint(
            name + "/g" + str(k), (G[b] - G[a]) / (step * plane.step), grad, gain, 0.135
        )
    if not tracks:
        return
    try:
        tr = texture_motion(pair.rest, pair.live, plane.step)
    except ValueError as exc:
        if str(exc) not in ("No visible texture", "Insufficient reversible tracks"):
            raise
        return
    motion, seen = material(cam, plane, tri, *images, (rest, current), tr)
    sel = (tr.confidence > 0.34) & seen
    if sel.sum() < 6:
        return
    P = sample(cam, rest, first, tri, tr.xy[sel].round().astype(int))
    ds = cam.differential(P @ current) * plane.pitch
    d = (tr.delta - motion)[sel]
    weight = tr.confidence[sel]
    active = P @ editable > 0.04
    for k in (0, 1):
        yield Constraint(
            name + "/flow" + str(k),
            axes((P @ weights)[active], ds[active, k, :]),
            d[active, k],
            weight[active],
            1.25,
        )


def penalty(weights, tri, pose, gauge):
    """Membrane change, orientation-sensitive stretch and fixed boundary."""
    edges = np.sort(np.column_stack([tri.ravel(), np.roll(tri, 1, 1).ravel()]), axis=1)
    i, j = np.unique(edges, axis=0).T
    active = np.asarray(weights.sum(1)).ravel() > 1.0e-5
    i, j = i[active[i] | active[j]], j[active[i] | active[j]]
    side = pose[i] - pose[j]
    length = np.linalg.norm(side, axis=1)
    D = sparse.diags(1.0 / np.maximum(1.0, length)) @ (weights[i] - weights[j])
    normal = axes(D, unit(side))
    cont = sparse.block_diag([D] * 3, format="csr")
    return (
        normal.T @ normal * (gauge / 0.185) ** 2
        + cont.T @ cont * (gauge / 0.33) ** 2
        + sparse.eye(weights.shape[1] * 3) * (0.64 * gauge) ** 2
    ).tocsr()


def solve(
    weights,
    tri,
    current,
    terms,
    *,
    regularity=0.48,
    flow_gain=2.0,
    depth_gain=1.0,
    iterations=4,
    max_motion=8.0
):
    """Robust weighted fit of all observations in one material frame."""
    if (
        min(regularity, max_motion, iterations) <= 0
        or not terms
        or min(depth_gain, flow_gain) < 0
        or any(t.scale <= 0 for t in terms)
    ):
        raise ValueError("Check prior and solve budget")
    K = penalty(weights, tri, current, regularity)
    x = np.zeros(weights.shape[1] * 3)
    A = sparse.vstack([t.a / t.scale for t in terms], format="csr")
    rhs = np.concatenate([t.b / t.scale for t in terms])

    def influence(key):
        if "/flow" in key:
            return flow_gain
        if key.endswith("/z"):
            return depth_gain
        return 1.0

    w = np.concatenate([t.weight * influence(t.name) for t in terms])
    if (
        not (np.isfinite(w + rhs).all() and np.isfinite(A.data).all())
        or np.min(w) < 0
        or not np.any(w > 0.0)
    ):
        raise ValueError("No reliable observations")
    for step in range(iterations):
        influence_now = w / np.sqrt(1.0 + ((A @ x - rhs) / 1.26) ** 2)
        H = A.T @ sparse.diags(influence_now)
        x = spsolve((K + H @ A).tocsc(), H @ rhs)
        if not np.isfinite(x).all():
            raise ValueError("Response solve failed")
    d = weights @ x.reshape(3, -1).T
    peak = float(np.linalg.norm(d, axis=1).max())
    gain = min(1.0, max_motion / max(1.0e-7, peak))
    report = dict(count=len(w), nodes=weights.shape[1], peak=peak, gain=gain)
    rows = {}
    for t in terms:
        wt = t.weight
        if wt.sum() < 1.0e-6:
            continue
        row = [len(wt), float(wt.sum())]
        for e in [t.b, t.b - t.a @ x * gain]:
            row.append(float(np.sqrt(np.average(e**2, weights=wt))))
        rows[t.name] = row
    report["linear"] = rows
    return d * gain, report


def gradient(p, tri):
    """Two orthonormal derivatives per triangle in the *original* tangent.

    The largest singular value of (D@motion) bounds length change in all
    directions, including shear invisible to single edge tests.
    """
    a, b, c = p[tri].transpose(1, 0, 2)
    u = unit(b - a)
    w = unit(np.cross(u, c - a))
    v = np.cross(w, u)
    h = np.sum(v * (c - a), axis=1)
    if np.min(h) < 1.0e-6:
        raise ValueError("Degenerate original triangle")
    length = np.linalg.norm(b - a, axis=1)
    f = np.sum(u * (c - a), axis=1) / length
    dx = np.c_[-1.0 / length, 1.0 / length, np.zeros(len(a))]
    dy = np.c_[f - 1.0, -f, np.ones(len(a))] / h[:, None]
    return sparse.csr_matrix(
        (
            np.stack((dx, dy), axis=1).ravel(),
            (np.arange(2 * len(a)).repeat(3), np.repeat(tri, 2, axis=0).ravel()),
        ),
        shape=(2 * len(a), len(p)),
    )


def bounded(p, tri, motion, free, limit=0.33, cap=5.0, iterations=175):
    """Project the correction to a bounded displacement gradient.

    A bound on the Frobenius norm is conservative but local. Clamp node
    travel separately and keep the original pins exact. We do not limit
    motion of the *whole expression*, only the additional correction.
    """
    from scipy.sparse.linalg import splu

    if not (
        0 < limit < 1 and 0 < cap and iterations >= 1 and np.isfinite(motion).all()
    ):
        raise ValueError("Invalid change budget")
    ix = np.flatnonzero(free > 1.0e-5)
    active = tri[(free[tri] > 1.0e-5).any(1)]
    D = gradient(p, active)[:, ix]
    opt = np.asarray(motion[ix], float)
    alpha = 2.2
    lu = splu(((1.0 + alpha) * sparse.eye(len(ix)) + alpha * (D.T @ D)).tocsc())

    def clamp(v, bound):
        sizes = np.linalg.norm(v, axis=1)
        return v * np.minimum(1.0, bound / np.maximum(sizes, 1.0e-10))[:, None]

    def gradient_limit(u):
        return clamp(u.reshape(-1, 6), limit).reshape(-1, 3)

    v = clamp(opt, cap)
    e = gradient_limit(D @ v)
    aux = np.zeros_like(e)
    u = np.zeros_like(v)
    for it in range(iterations):
        out = lu.solve(opt + alpha * (v - u + D.T @ (e - aux)))
        a = D @ out + aux
        e = gradient_limit(a)
        aux = a - e
        b = out + u
        v = clamp(b, cap)
        u = b - v
    before = np.linalg.norm((D @ opt).reshape(-1, 6), axis=1)
    after = np.linalg.norm((D @ v).reshape(-1, 6), axis=1)
    factor = min(1.0, float(limit / max(1.0e-12, after.max())))
    change = np.zeros(p.shape, float)
    change[ix] = v * factor
    return change, dict(
        gradient_before=float(before.max()),
        gradient_after=float(after.max() * factor),
        global_scale=factor,
        affected=int((before > limit).sum()),
        peak_after=float(np.linalg.norm(change, axis=1).max()),
    )
