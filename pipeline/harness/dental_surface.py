"""Sculpt dental meshes once in the neutral skull frame.

Every pose shares the same bound deformation. At fitting time the rest
surface is editable. During a performance each crown is completely rigid.
All distances in mm in an upright head looking along positive z.
"""

from dataclasses import dataclass
import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree
from scipy.sparse.linalg import splu
import cv2
from raster import raster
from harness.surface_response import basis, gradient, sample
from harness.sliding_contact import separate, Bounds, clip_derivative
from harness.lid_motion import Planes
from inspection.crown_address import crown_ids
from inspection.contacts import Contacts


@dataclass
class Arch:
    idx: np.ndarray
    rest: np.ndarray
    tri: np.ndarray
    material: np.ndarray
    slots: np.ndarray
    moving: np.ndarray

    @classmethod
    def from_open(cls, pose):
        live = np.isin(pose.part, [5, 6, 8])
        idx, t = np.unique(pose.tri[live], return_inverse=True)
        t = t.reshape(-1, 3)
        p, q = pose.neutral[idx], pose.action[idx]
        moving = np.linalg.norm(q - p, axis=1) > 0.05
        mat = pose.part[live]
        if (
            np.any(moving[t[mat == 5]])
            or not np.all(moving[t[mat == 6]])
            or not moving[t[mat == 8]].any()
            or moving[t[mat == 8]].all()
            or np.any(np.ptp(moving[t].astype(int), axis=1))
        ):
            raise ValueError("Provide an open pose with two rigid arches")
        obj = cls(idx, p, t, mat, crown_ids(pose)[live], moving)
        obj.placement(pose.action)
        return obj

    def placement(self, vertices):
        p, q = self.rest, vertices[self.idx]
        a = p[self.moving]
        b = q[self.moving]
        u, _, v = np.linalg.svd((a - a.mean(0)).T @ (b - b.mean(0)))
        rot = u @ v
        error = np.max(abs((a - a.mean(0)) @ rot + b.mean(0) - b))
        if (
            not np.isfinite(q).all()
            or np.linalg.det(rot) < 0.99
            or max(error, np.max(abs(q[~self.moving] - p[~self.moving]))) > 0.004
        ):
            raise ValueError("Dental pose is not a rigid articulation")
        return rot

    def motion(self, d, rot):
        if d.shape != self.rest.shape:
            raise ValueError("Check dental vertices")
        q = d.copy()
        q[self.moving] = q[self.moving] @ rot
        return q

    def deform(self, pose, d):
        q = pose.action.copy()
        q[self.idx] += self.motion(d, self.placement(q))
        return q


@dataclass
class Raster:
    hit: np.ndarray
    bary: np.ndarray
    slot: np.ndarray


def exposed(shot, arch, v):
    clip = shot.plane.clip(shot.camera.project(v))
    hit, bary, _ = raster(clip, arch.tri, *shot.plane.size)
    return Raster(hit, bary, np.where(hit >= 0, arch.slots[hit], 0))


def boundary(mask, step):
    inner = cv2.erode(mask.astype("B"), np.ones((3, 3), "B"))
    yy, xx = np.nonzero(mask & (inner == 0))
    if not len(xx):
        return np.empty((0, 2), int), np.empty((0, 2))
    smooth = cv2.GaussianBlur(mask.astype("f"), (0, 0), 0.37 / step)
    dy, dx = np.gradient(smooth)
    n = -np.stack([dx[yy, xx], dy[yy, xx]], axis=1)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1.0e-6)
    return np.c_[xx, yy], n


def correspondence(projected, reference, open_distance, step):
    """Match only borders in the opening. The outline at a lip is the
    silhouette of the lip and must not cut a tooth short. Use directions
    to avoid snapping an edge to the wrong side of a crown.
    """
    lhs, ln = boundary(projected, step)
    rhs, rn = boundary(reference, step)
    if min(len(lhs), len(rhs)) < 6:
        return
    free = open_distance[rhs[:, 1], rhs[:, 0]] > 0.52
    if np.count_nonzero(free) < 4:
        return
    pairs = []
    for reverse in (False, True):
        if reverse:
            j = np.flatnonzero(free)
            dist, i = cKDTree(lhs).query(rhs[j])
            good = dist * step < 4.0
        else:
            i = np.arange(len(lhs))
            dist, j = cKDTree(rhs).query(lhs)
            clear = open_distance[lhs[:, 1], lhs[:, 0]] > 0.39
            good = clear & free[j] & (dist * step < 4.0)
        cosine = np.einsum("ni,ni->n", ln[i], rn[j])
        good &= cosine > 0.42
        i, j = i[good], j[good]
        error = (rhs[j] - lhs[i]) * step
        normal = ln[i] + rn[j]
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1.0e-8)
        d = np.sum(normal * error, axis=1)
        w = cosine[good] ** 2 / np.sqrt(1.0 + (dist[good] * step / 1.15) ** 2)
        pairs.append((lhs[i], normal, d, w * step * 0.5))
    if sum(len(r[2]) for r in pairs) < 5:
        return
    return tuple(np.concatenate(a) for a in zip(*pairs, strict=True))


def incisal_span(shot, arch, v, rot, sc, key, m, d, opening, gain):
    # Height of the visible crown is a lower bound whenever one edge
    # terminates under a lip. Measure the unoccluded dental projection
    # and tie superior and inferior tangents together so a translation
    # of the camera cannot be mistaken for crown height.
    yy, xx = np.nonzero(m)
    y, x = np.nonzero(sc.slot == key)
    step = shot.plane.step
    if len(xx) * step**2 < 20 or len(x) * step**2 < 10:
        return
    top, bottom = np.percentile(yy, [3.0, 97.0])
    if (bottom - top) * step < 4.0:
        return
    hi, lo = np.percentile(y, [3.0, 97.0])
    delta = ((bottom - top) - (lo - hi)) * step
    if abs(delta) > 3.8:
        return
    a = opening[yy[yy <= top], xx[yy <= top]]
    b = opening[yy[yy >= bottom], xx[yy >= bottom]]
    occluded = min(np.median(a), np.median(b)) < 0.57
    if occluded and delta <= 0:
        return
    idx = np.r_[np.flatnonzero(y <= hi), np.flatnonzero(y >= lo)]
    xy = np.c_[x[idx], y[idx]]
    top = y[idx] <= hi
    B = sample(shot.camera, v, sc, arch.tri, xy)
    jac = shot.camera.differential(B @ v)[:, 1] * shot.plane.pitch
    if key > 10:
        jac = jac @ rot.T
    weights = np.where(top, -1.0 / top.sum(), 1.0 / (~top).sum())
    op = sparse.csr_matrix(weights[None]) @ Planes(len(v)).matrix(B, jac)
    weight = gain * (0.72 if occluded else 1.0)
    return op * weight, (op @ d.ravel() + delta) * weight


@dataclass
class Target:
    shot: object
    opening: np.ndarray
    patches: list
    span: float = 0.0

    @staticmethod
    def exclusion(shot, number, info):
        """Keep the original fit policy observable to the evidence receipt."""
        if info["chroma"] == "failed":
            return "chroma"
        side = number if number < 10 else number - 20
        # The legacy test is rank-dependent. Multiple distant teeth can
        # share a contour, particularly at three-quarter angles.
        if side * shot.camera.R[2, 0] < -0.40:
            return "far_side"

    @classmethod
    def gather(cls, shot, g, ids, info, *, outline=0.36, span=0.0):
        if not (0 <= span <= 30 and 0 <= outline <= 20):
            raise ValueError("Check border weights")
        if shot.split != "fit":
            raise ValueError("Never fit on reserved views")
        if info["chroma"] == "failed":
            return
        step = shot.plane.step
        patches = []
        for i, r in ids.items():
            if cls.exclusion(shot, i, info):
                continue
            if (r.arch == 5) != (i < 10):
                raise ValueError("Wrong arch")
            patches.append((i, r.likely, r.agreement))
        for arch, k in [(5, "upper_teeth"), (6, "lower_teeth")]:
            a = g[k]
            if outline > 0 and a.core.sum() * step**2 >= 24 and a.split_dice >= 0.7:
                patches.append((0 if arch == 5 else 20, a.likely, outline))
        if patches:
            open_distance = (
                cv2.distanceTransform(g["opening"].likely.astype("B"), cv2.DIST_L2, 5)
                * step
            )
            return cls(shot, open_distance, patches, span)

    def rows(self, arch, pose, d):
        shot = self.shot
        rot = arch.placement(pose.action)
        v = pose.action[arch.idx] + arch.motion(d, rot)
        sc = exposed(shot, arch, v)
        obs = []
        features = []
        for key, m, weight in self.patches:
            if key == 0:
                a = (sc.slot != 0) & (sc.slot < 10)
            elif key == 20:
                a = sc.slot > 10
            else:
                a = sc.slot == key
            if self.span and key not in (0, 20):
                row = incisal_span(
                    shot, arch, v, rot, sc, key, m, d, self.opening, self.span
                )
                if row:
                    features.append(row)
            pair = correspondence(a, m, self.opening, shot.plane.step)
            if pair is None:
                continue
            xy, n, off, w = pair
            obs.append((xy, n, off, w * weight))
        if not obs:
            return
        xy, n, off, w = (np.concatenate(z) for z in zip(*obs, strict=True))
        b = sample(shot.camera, v, sc, arch.tri, xy)
        jac = shot.camera.differential(b @ v) * shot.plane.pitch
        vec = np.einsum("ni,nij->nj", n, jac)
        lower = sc.slot[xy[:, 1], xy[:, 0]] > 10
        vec[lower] = vec[lower] @ rot.T
        op = Planes(len(v)).matrix(b, vec)
        w = np.sqrt(w / np.hypot(1.0, 0.52 * shot.residual))
        features.append((op.multiply(w[:, None]).tocsr(), (op @ d.ravel() + off) * w))
        return sparse.vstack([q[0] for q in features], format="csr"), np.concatenate(
            [q[1] for q in features]
        )


def system(arch, targets, poses, d):
    rows = []
    names = set()
    views = set()
    for c in targets:
        k = c.shot.action
        v = c.rows(arch, poses[k], d)
        if v:
            rows.append(v)
            names.add(k)
            views.add(c.shot.bearing)
    if len(views) < 2 or len(names) < 2:
        raise ValueError("Need several poses and bearings")
    return sparse.vstack([q[0] for q in rows], format="csr"), np.concatenate(
        [q[1] for q in rows]
    )


def energy(arch, radius, regularity):
    if not 1.3 <= radius <= 10.0 or not 0.01 <= regularity <= 50:
        raise ValueError("Check shape prior")
    p = arch.rest
    w, nodes = basis(p, np.ones(len(p)), radius)
    D = gradient(p, arch.tri)
    # A single material field around crowns and gum keeps adjacent
    # sheets together. Smooth across more than just connected triangles.
    i, j = cKDTree(nodes).query_pairs(1.65 * radius, output_type="ndarray").T
    e = sparse.eye(len(nodes), format="csr")
    edge = e[i] - e[j]
    strain = D @ w
    H = 0.032 * w.T @ w + 0.62 * strain.T @ strain + 0.115 * edge.T @ edge + 0.024 * e
    return w, D, sparse.kron(regularity * H, sparse.eye(3), format="csc")


class Protected:
    """Collect contacts involving a fitted tooth or a gum. Only same-row
    gum insertions are exempt. Include direct crown-to-crown contacts.
    """

    def __init__(self, arch, pose):
        self.arch = arch
        active = np.isin(pose.part, [1, 5, 6, 7, 8])
        # Do not cut the other side of a moving mouth open in a profile.
        self.tri = pose.tri[active]
        mat = pose.part[active]
        self.hard = np.isin(mat, [5, 6, 8])
        self.gum = mat == 8
        self.mobile = np.zeros(len(pose.neutral), bool)
        self.lower = np.zeros_like(self.mobile)
        self.mobile[arch.idx] = True
        self.lower[arch.idx] = arch.moving
        self.is_lower = self.lower[self.tri[:, 0]]
        self.tree = Contacts(pose.neutral, self.tri)
        if not np.all(np.diff(arch.idx) > 0) or not np.array_equal(
            self.tri[self.hard], arch.idx[arch.tri]
        ):
            raise ValueError("Check correspondence")

    def close(self):
        self.tree.close()

    def collisions(self, p):
        hits = self.tree.pairs(p)
        either = np.any(self.hard[hits], axis=1)
        insertion = (
            self.hard[hits].all(1)
            & (self.gum[hits].sum(1) == 1)
            & (self.is_lower[hits].sum(1) != 1)
        )
        return hits[either & ~insertion]

    def cuts(self, states, d):
        rows = []
        counts = {}
        for name, p in states.items():
            R = self.arch.placement(p)
            trial = p.copy()
            trial[self.arch.idx] += self.arch.motion(d, R)
            pairs = self.collisions(trial)
            if not len(pairs):
                continue
            counts[name] = len(pairs)
            planes = separate(p, self.tri, pairs, self.mobile, margin=0.11)
            L = sparse.diags(self.arch.moving.astype(float))
            motion = sparse.eye(3 * len(self.arch.idx)) + sparse.kron(
                L, R.T - np.eye(3)
            )
            rows.append(Bounds((planes.rows @ motion).tocsr(), planes.floor))
        return counts, rows


def constrained(lhs, rhs, W, x0, D, cuts, limit, iterations=100):
    """ADMM. Keep linear separating planes and differential lengths
    bounded. Always recheck the actual triangles after this step.
    """
    g = D @ W
    z0 = x0.reshape(-1, 3)
    scale = 2.2
    shape = lhs + scale * sparse.kron(g.T @ g, sparse.eye(3), format="csc")
    matrix = sparse.kron(W, sparse.eye(3), format="csr")
    if cuts:
        b = Bounds.stack(cuts)
        mat = b.rows @ matrix
        floor = b.floor
        shape = shape + 36.0 * mat.T @ mat
        y = np.zeros_like(floor)
        z = np.maximum(floor, mat @ x0)
    solver = splu(shape.tocsc())
    v = clip_derivative(g @ z0, limit)
    u = np.zeros_like(v)
    for it in range(iterations):
        f = rhs + scale * (g.T @ (v - u)).ravel()
        if cuts:
            f += 36.0 * (mat.T @ (z - y))
        x = solver.solve(f)
        temp = g @ x.reshape(-1, 3) + u
        v = clip_derivative(temp, limit)
        u = temp - v
        if cuts:
            a = mat @ x + y
            z = np.maximum(floor, a)
            y = a - z
    return x


def fit(
    arch,
    poses,
    targets,
    states,
    *,
    radius=3.8,
    regularity=0.42,
    limit=0.40,
    n=4,
    step=0.88,
    verbose=False
):
    if (
        not 1 <= n <= 18
        or not 0.03 <= limit < 0.9
        or not 0.05 <= step <= 1.0
        or not len(states)
    ):
        raise ValueError("Check sculpt settings")
    W, D, H = energy(arch, radius, regularity)
    matrix = sparse.kron(W, sparse.eye(3), format="csr")
    d = np.zeros_like(arch.rest)
    x = np.zeros(H.shape[0])
    cuts = []
    history = []
    guard = Protected(arch, next(iter(poses.values())))
    try:
        for k, p in states.items():
            if len(guard.collisions(p)):
                raise ValueError("Original has dental collisions in " + k)
        if verbose:
            print(
                "controls",
                W.shape[1],
                "exposures",
                len(targets),
                "contact poses",
                len(states),
            )
        for i in range(n):
            op, y = system(arch, targets, poses, d)
            A = op @ matrix
            lhs = (A.T @ A + H).tocsc()
            rhs = A.T @ y
            before = float(np.linalg.norm(A @ x - y))
            log = []
            for j in range(10):
                if not cuts:
                    sol = splu(lhs).solve(rhs)
                    grad = np.linalg.norm(
                        (D @ (W @ sol.reshape(-1, 3))).reshape(-1, 6), axis=1
                    )
                    if grad.max() > limit:
                        sol = constrained(lhs, rhs, W, sol, D, cuts, limit, 48)
                else:
                    sol = constrained(lhs, rhs, W, x, D, cuts, limit, 62 + 18 * j)
                trial = step * sol + (1.0 - step) * x
                dent = W @ trial.reshape(-1, 3)
                peak = float(np.linalg.norm((D @ dent).reshape(-1, 6), axis=1).max())
                if peak > limit:
                    trial *= limit / peak
                dent = W @ trial.reshape(-1, 3)
                clash, walls = guard.cuts(states, dent)
                if not clash:
                    break
                if verbose:
                    print("collisions", i, j, clash)
                log.append(clash)
                cuts += walls
            else:
                raise ValueError("Collision failure")
            x, d = trial, dent
            report = dict(
                rows=len(y),
                before=before,
                after=float(np.linalg.norm(A @ x - y)),
                max_mm=float(np.linalg.norm(d, axis=1).max()),
                gradient=float(np.linalg.norm((D @ d).reshape(-1, 6), axis=1).max()),
                crossings=log,
            )
            history.append(report)
            if verbose:
                print(
                    i, {k: round(v, 5) for k, v in report.items() if k != "crossings"}
                )
        return d, history
    finally:
        guard.close()
