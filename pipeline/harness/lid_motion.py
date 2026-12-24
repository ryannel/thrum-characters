"""Motion in millimetres on a welded orbit.

Distribute blink motion between the plates, preserve the contact strip, and
penalize strain on the cage and the smooth limit at several closure fractions.
"""

import numpy as np
from scipy import sparse
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation
from base import unit, ramp, triangles, catmull
from harness.socket import lining, triangle_nearest
from harness.elastic import all_halves, jacobian, limit_operator, penalty, stretches
from harness.separation import candidates, axes
from harness.surface import dot


def glide(x, r, amount):
    """Raise the closed seam along the globe, tapering to zero at either corner."""
    a, b, z = (x / r).T
    w = ramp(1.08, 0.04, abs(a)) * ramp(0.02, 0.86, z) * ramp(1.14, 0.33, abs(b + 0.25))
    theta = amount * w / r[1]
    c, s = np.cos(theta), np.sin(theta)
    return np.column_stack((a, b * c + z * s, z * c - b * s)) * r


class Planes:
    """Soft unilateral constraints in vertex coordinates of the active patch."""

    def __init__(self, n):
        self.n = n
        self.blocks = []
        self.goal = []
        self.weight = []

    def matrix(self, A, normals):
        if A.shape != (len(normals), self.n) or normals.shape != (len(normals), 3):
            raise ValueError("Check constraint dimensions")
        a = A.tocoo()
        J = sparse.csr_matrix(
            (
                (a.data[:, None] * normals[a.row]).ravel(),
                (a.row.repeat(3), (3 * a.col[:, None] + np.arange(3)).ravel()),
            ),
            shape=(len(normals), 3 * self.n),
        )
        return J

    def add(self, A, normals, rhs, weight):
        if len(rhs):
            self.record(self.matrix(A, normals), rhs, weight)

    def record(self, J, rhs, weight):
        self.blocks.append(J)
        self.goal.append(rhs)
        self.weight.append(np.broadcast_to(weight, rhs.shape))

    def seal(self):
        self.A = sparse.vstack(self.blocks, format="csr")
        self.rhs = np.concatenate(self.goal)
        self.w = np.concatenate(self.weight)
        self.AT = self.A.T.tocsr()
        return np.asarray(self.AT.power(2) @ self.w).reshape(-1, 3)

    def evaluate(self, x):
        short = np.minimum(0.0, self.A @ x.ravel() - self.rhs)
        g = self.w * short
        return float(short @ g) * 0.5, (self.AT @ g).reshape(-1, 3)


def shell(planes, p, motion, r, tri, guess, t, margin, strength):
    """Use a tangent to the sphere in scaled coordinates at the closest point.

    Constrain the three corners of the entire facet against this common plane.
    """
    base = p / r
    pos = base + t * (motion @ guess) / r
    close, bary = triangle_nearest(pos[tri])
    active = np.linalg.norm(close, axis=1) < 1 + (margin + 1.5) / r.min()
    n = unit(close[active]).repeat(3, 0)
    ids = tri[active].ravel()
    target = 1 + margin / r.min() - dot(base[ids], n)
    scale = r.min() / t
    planes.add(motion[ids], n * scale * t / r, target * scale, strength * t * t)


def contacts(planes, ref, A, tri, labels, guess, radius, space, strength):
    """Linear separators of the upper and lower plates, including inside the rim."""
    v = ref + A @ guess
    pair = candidates(v, tri, labels, radius)
    if not len(pair):
        return
    a, b = tri[pair].transpose(1, 0, 2)
    n, gap = axes(v[a], v[b])
    # Rescue a violated plane with the axis of the last known unbroken closure.
    bad = gap < 1e-5
    if bad.any():
        n[bad], gap[bad] = axes(ref[a[bad]], ref[b[bad]])
    use = (gap > 0) & (gap < radius)
    a, b, n = [x[use] for x in (a, b, n)]
    i, j = np.repeat(a, 3, 1).ravel(), np.tile(b, (1, 3)).ravel()
    n = n.repeat(9, 0)
    target = space - dot(ref[i] - ref[j], n)
    keep = target - dot((A[i] - A[j]) @ guess, n) > -radius
    planes.add((A[i[keep]] - A[j[keep]]), n[keep], target[keep], strength)


def spline(t):
    """Uniform cubic B-spline basis in one regular face."""
    a = np.floor(t).astype(int)
    z = t - a
    w = (
        np.stack(
            [
                (1 - z) ** 3,
                4 - 6 * z * z + 3 * z**3,
                1 + 3 * z + 3 * z * z - 3 * z**3,
                z**3,
            ],
            -1,
        )
        / 6
    )
    return a[..., None] + np.arange(-1, 3), w


def strips(outer, inside, n, k=4):
    """Dense limit strips on either side of the common closure.

    The regular charts across the free margin have no extraordinary points.
    A bicubic evaluation avoids linearizing the arc through the control net.
    """
    rings = np.r_[inside[3:0:-1], outer[:7]]
    for a, b in [(0, 13), (13, 28)]:
        row, col = np.meshgrid(
            np.linspace(-0.75, 3.75, 19), np.arange(k * a, k * b + 1) / k, indexing="ij"
        )
        i, x = spline(row.ravel() + 3.0)
        j, y = spline(col.ravel())
        dest = rings[i[:, :, None], j[:, None, :] % 28]
        w = x[:, :, None] * y[:, None, :]
        op = sparse.csr_matrix(
            (w.ravel(), (np.arange(row.size).repeat(16), dest.ravel())),
            shape=(row.size, n),
        )
        yield op, row.shape


def extremum(vertices, shape, sign, abscissa):
    line = np.arange(len(vertices)).reshape(shape)
    i = line[:, :-1].ravel()
    dx = vertices[i + 1, 0] - vertices[i, 0]
    slope = np.divide(
        vertices[i + 1, 1] - vertices[i, 1],
        dx,
        out=np.zeros_like(dx),
        where=abs(dx) > 1.0e-6,
    )
    row, j = np.nonzero(
        (abscissa[:, None] >= np.minimum(vertices[i, 0], vertices[i + 1, 0]))
        & (abscissa[:, None] < np.maximum(vertices[i, 0], vertices[i + 1, 0]))
        & (abs(dx) > 1e-6)
    )
    frac = (abscissa[row] - vertices[i[j], 0]) / dx[j]
    h = vertices[i[j], 1] + frac * dx[j] * slope[j]
    # First hit at each sample after sorting by extremum, with an explicit
    # empty mask near the ends of the interval.
    rank = np.lexsort((h * sign, row))
    _, take = np.unique(row[rank], return_index=True)
    hit = rank[take]
    use = row[hit]
    active = np.zeros(len(abscissa), bool)
    active[use] = True
    grad = np.zeros(len(abscissa))
    grad[use] = slope[j[hit]]
    A = sparse.csr_matrix(
        (
            np.c_[1 - frac[hit], frac[hit]].ravel(),
            (use.repeat(2), (i[j[hit], None] + [0, 1]).ravel()),
        ),
        shape=(len(abscissa), len(vertices)),
    )
    return A, active, grad


def rims(charts, x, abscissa):
    table = []
    for sign, (base, motion, shape) in zip((1, -1), charts):
        H, active, tangent = extremum(base + motion @ x, shape, sign, abscissa)
        table.append((H @ base, H @ motion, active, tangent))
    return table


def projection(
    planes, charts, x, r, overlap, gain, arc, guide, rotation=None, slip=0.0
):
    if rotation is None:
        rotation = np.eye(3)
    charts = [(p @ rotation.T, op, shape) for p, op, shape in charts]
    x = x @ rotation.T
    sx = np.linspace(-r[0] * 1.12, r[0] * 1.12, 181)
    a, b = rims(charts, x, sx)
    use = a[2] & b[2]
    # A ray reaching the globe through the aperture has to pass through
    # every closed loop. Near a corner a foreshortened loop can block it.
    if not np.allclose(rotation, np.eye(3)):
        u = np.hstack(
            [(p[:, 0] + op @ x[:, 0]).reshape(shape) for p, op, shape in charts]
        )
        use &= (sx >= u.min(1).max()) & (sx <= u.max(1).min())
    base = (b[0] - a[0])[use]
    op = (b[1] - a[1])[use]
    slope = np.clip(0.5 * (a[3] + b[3])[use], -0.85, 0.85)
    vertical = np.stack((-slope, np.ones_like(slope), np.zeros_like(slope)), 1)
    if overlap > 0 and slip > 0 and len(base):
        pa, pb = a[1][use], b[1][use]

        # At a fixed projected abscissa x, the derivative of the visible
        # edge is dy - slope*dx. The two sides can have different tangents.
        def side(P, s):
            d = vertical.copy()
            d[:, 0] = -np.clip(s[use], -slip, slip)
            return planes.matrix(P, d @ rotation)

        H = side(pb, b[3]) - side(pa, a[3])
        h = (base + op @ x)[:, 1]
        planes.record(H, overlap - h + H @ (x @ rotation).ravel(), gain)
    elif overlap > 0:
        planes.add(op, vertical @ rotation, overlap - dot(base, vertical), gain)
    if arc > 0:
        # Fit an arc derived from the incoming lid width and the preferred lift.
        smooth = ramp(0.96, 0.72, abs(sx[use] / r[0]))
        y = np.polyval(guide, sx[use])
        pos = (a[0] + b[0])[use] * 0.5
        H = (a[1] + b[1])[use] * 0.5
        for sign in (-1, 1):
            planes.add(H, vertical * sign, (y - pos[:, 1]) * sign, smooth * arc)


def optimize(
    v,
    q,
    d,
    c,
    r,
    ring,
    *,
    raise_mm=1.6,
    floor=0.47,
    ceiling=1.71,
    pin=0.10,
    edge=0.45,
    match=3.0,
    margin=0.27,
    contact=0.05,
    hardness=140.0,
    rounds=3,
    steps=87,
    overlap=0.0,
    seal=1.0,
    arc=0.0,
    dense=0.0,
    fan=0.0,
    turn=1.0,
    slip=0.0,
    envelope=0.0,
    spread=0.0,
):
    """Refine a single blink delta. The neutral cage and all other keys stay fixed."""
    if floor <= 0 or ceiling <= 1 or floor >= 1 or margin < 0 or contact <= 0:
        raise ValueError("Invalid lid constraints")
    pocket = lining(q, ring[0])
    ids = np.unique(np.r_[ring[:10].ravel(), pocket[:8].ravel()])
    nq = q[np.isin(q, ids).any(1)]
    f = triangles(nq)
    sides = np.full(len(v), -12)
    both = np.vstack([ring, pocket])
    sides[both[:, 1:13]] = 1
    sides[both[:, 14:]] = 0
    sides[both[:, [0, 13]]] = 2
    labels = np.min(sides[f], 1)
    labels[labels == 2] = -1
    returns = np.full(len(f), -1)
    returns[np.isin(f, pocket[1:4]).any(1)] = 1
    returns[np.isin(f, ring[1:5]).any(1)] = 0
    tri = all_halves(nq)
    L = limit_operator(q, len(v))
    eye = sparse.eye(len(v), format="csr")
    rest = v - c
    dest = rest + d
    base = glide(dest[ids], r, raise_mm) - dest[ids]
    # Preserve the shape and spacing of the arc, with room for tangential slip.
    locate = np.full(len(v), -1)
    locate[ids] = np.arange(len(ids))
    gain = np.full(len(ids), pin)
    gain[locate[ring[:4]]] += np.array([0.35, 0.8, 0.83, 0.40])[:, None] * edge
    paired = np.stack((ring[:3, 1:13], ring[:3, 26:14:-1]), -1).reshape(-1, 2)
    tie = (eye[paired[:, 0]] - eye[paired[:, 1]])[:, ids]
    support = sparse.diags(gain) + match * (tie.T @ tie)
    tensors = []
    diag = support.diagonal().copy()
    samples = [(eye, 1.0, tri), (L, 1.3, tri)]
    guards = []
    if dense > 0 or envelope > 0:
        refined, children = catmull(len(v), q)
        shell_q = children.reshape(-1, 4, 4)[
            np.isin(q, np.r_[ring[:5].ravel(), pocket[:2].ravel()]).any(1)
        ].reshape(-1, 4)
        matrix = limit_operator(children, refined.shape[0]) @ refined
        if dense > 0:
            samples.append((matrix, dense, all_halves(shell_q)))
        if envelope > 0:
            # At the corners the limit can cut inside both cage facets. Guard
            # two additional overlapping sets of the actual regular cells.
            selected = np.isin(q, np.r_[ring[:4].ravel(), pocket[:2].ravel()]).any(1)
            lab = np.min(sides[q[selected]], 1)
            lab[lab == 2] = -1
            for scale in [1, 2]:
                net = children.reshape(-1, 4**scale, 4)[selected].reshape(-1, 4)
                inds, inv = np.unique(net, return_inverse=True)
                constraints = np.tile(lab.repeat(4**scale), 2)
                guards.append(
                    (
                        matrix[inds] @ dest,
                        matrix[inds][:, ids],
                        triangles(inv.reshape(-1, 4)),
                        constraints,
                    )
                )
                if scale == 1:
                    nxt, children = catmull(refined.shape[0], children)
                    refined = nxt @ refined
                    matrix = limit_operator(children, refined.shape[0]) @ refined
    for P, a, triangles_at_level in samples:
        J, area = jacobian(P @ rest, triangles_at_level)
        J = (J @ P).tocsr()
        JD = J[:, ids]
        w = a * 0.27 * np.clip(area**0.4, 0.60, 1.6)
        for t, k in ((1.0, 1.0), (0.55, 0.38)):
            target = J @ (rest + d * t)
            n = unit(np.cross(target[::2], target[1::2]))
            tensors.append((target, JD * t, (JD * t).T.tocsr(), n, w * k))
            diag += JD.T.power(2) @ (w * k * t * t).repeat(2)
    x = np.zeros_like(base)
    charts = [
        (op @ dest, op[:, ids], shape) for op, shape in strips(ring, pocket, len(v))
    ]
    guide_points = dest[ring[1, :14]]
    gx = guide_points[:, 0]
    guide = np.polyfit(
        gx, guide_points[:, 1] + raise_mm * np.maximum(0.0, 1 - (gx / r[0]) ** 2), 2
    )
    logs = []
    for step in range(rounds):
        planes = Planes(len(ids))
        for P in [eye, L]:
            ref = P @ dest
            A = P[:, ids]
            contacts(planes, ref, A, f, labels, x, 0.65, contact, hardness)
            contacts(planes, ref, A, f, returns, x, 0.60, contact, hardness)
            for t in (0.5, 0.76, 1.0):
                shell(
                    planes, P @ (rest + d * t), A, r, f, x, t, margin, hardness * 0.26
                )
        if (overlap > 0 or arc > 0) and step:
            projection(planes, charts, x, r, overlap, seal, arc, guide)
            if fan > 0 and step > 1:
                angles = (
                    ((-38, 0), (38, 0), (0, -18), (-25, -15), (25, -15))
                    if slip
                    else ((-38, 0), (32, 0), (0, -18), (-25, -15), (25, -15))
                )
                if spread > 0:
                    angles = (
                        (-36, 0),
                        (36, 0),
                        (-29, 0),
                        (29, 0),
                        (0, -18),
                        (-25, -15),
                        (25, -15),
                        (-13, -17),
                        (13, -17),
                    )
                for yaw, pitch in angles:
                    rot = Rotation.from_euler(
                        "yx", [yaw * turn, pitch * turn], degrees=True
                    ).as_matrix()
                    projection(
                        planes,
                        charts,
                        x,
                        r,
                        spread if spread else min(0.115, overlap * 0.62),
                        fan,
                        0.0,
                        guide,
                        rot,
                        slip,
                    )
        if envelope > 0 and step > 1:
            for ref, P, ff, lab in guards:
                contacts(planes, ref, P, ff, lab, x, 0.108, envelope, hardness * 0.8)
        lam = planes.seal()
        S = 1 / np.sqrt(diag[:, None] + 0.013 * lam)

        def fun(z):
            y = z.reshape(-1, 3) * S
            diff = y - base
            g = support @ diff
            value = 0.5 * float(np.sum(diff * g))
            for a, B, BT, n, w in tensors:
                e, m = penalty(a + B @ y, w, n, floor, ceiling)
                g += BT @ m
                value += e
            ex, dx = planes.evaluate(y)
            return value + ex, ((g + dx) * S).ravel()

        result = minimize(
            fun,
            (x / S).ravel(),
            method="L-BFGS-B",
            jac=True,
            options=dict(maxiter=steps, ftol=1.0e-10, maxcor=14, gtol=5.0e-6),
        )
        x = result.x.reshape(-1, 3) * S
        lo, hi, *_ = stretches(tensors[0][0] + tensors[0][1] @ x)
        logs.append(
            dict(
                value=float(result.fun),
                steps=int(result.nit),
                constraints=len(planes.rhs),
                largest=float(hi.max()),
                smallest=float(lo.min()),
                plane_error=planes.evaluate(x)[0],
            )
        )
    out = d.copy()
    out[ids] += x
    return out, logs


def cage_guard(v, q, baseline, d, ring, *, margin=0.026, passes=3):
    """Separate returns inside each plate, including either exported diagonal.

    Solve a minimum norm correction in mm. Keep a separate constraint bank
    at multiple times so an intermediate contact cannot be hidden by closure.
    """
    inside = lining(q, ring[0])
    selected = np.unique(np.r_[ring[:6].ravel(), inside[:3].ravel()])
    local = np.full(len(v), -1)
    local[selected] = np.arange(len(selected))
    f = all_halves(local[q[np.isin(q, selected).all(1)]])
    ref = v[selected] - v[ring[0, 0]]
    old = baseline[selected]
    delta = d[selected]
    times = np.linspace(0.5, 1.0, 11)
    Iden = sparse.eye(len(ref), format="csr")
    x = np.zeros_like(ref)
    labels = np.arange(2).repeat(len(f))
    both = np.vstack([f, f])
    log = []
    for step in range(passes):
        planes = Planes(len(selected))
        for t in times:
            origin = ref + t * delta
            y = origin + t * x
            ix = candidates(y, both, labels, 0.087)
            a, b = ix.T
            use = a < b - len(f)
            i, j = both[a[use]], both[b[use]]
            if not len(i):
                continue
            n, space = axes(y[i], y[j])
            trouble = space < 0.075
            i, j, n, space = [arr[trouble] for arr in (i, j, n, space)]
            if not len(i):
                continue
            # Find a nearby valid separator when the current trial crosses.
            for scale in (0.035, 0.1, 0.23, 0.5, 1.0):
                bad = space < 0.002
                if not bad.any():
                    break
                check = y + scale * (ref + t * old - y)
                n[bad], space[bad] = axes(check[i[bad]], check[j[bad]])
            use = space > 0
            i = i[use].repeat(3, 1).ravel()
            j = np.tile(j[use], (1, 3)).ravel()
            n = n[use].repeat(9, 0)
            target = (margin - dot(origin[i] - origin[j], n)) / t
            use = target - dot(x[i] - x[j], n) > -0.08
            planes.add(Iden[i[use]] - Iden[j[use]], n[use], target[use], 600.0)
        if not planes.blocks:
            break
        scale = 1.0 / np.sqrt(1.0 + 0.014 * planes.seal())

        def fun(z):
            dx = z.reshape(-1, 3) * scale
            cost, g = planes.evaluate(dx)
            return cost + 0.5 * np.sum(dx**2), ((g + dx) * scale).ravel()

        result = minimize(
            fun,
            (x / scale).ravel(),
            jac=True,
            method="L-BFGS-B",
            options=dict(maxiter=120, ftol=1.0e-13),
        )
        x = result.x.reshape(-1, 3) * scale
        log.append(
            dict(
                peak=float(np.linalg.norm(x, axis=1).max()),
                planes=len(planes.rhs),
                energy=float(result.fun),
            )
        )
    output = d.copy()
    output[selected] += x
    return output, log
