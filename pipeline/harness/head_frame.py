"""One smooth neutral surface seen by several cameras.

The increments are expressed in the model's rest frame. Screen-space
orientation measurements are advected by the projected surface motion.
Only the cameras have per-view columns. All cameras see the same field.
"""

from dataclasses import dataclass
import cv2
import numpy as np
from scipy.linalg import solve
from scipy.spatial.distance import cdist
from harness.rigid_marker import Landmarks
from harness.pivot_frame import step, differential
from inspection.projection import directions, unit
from inspection.measure import blur
from raster import raster, sample


@dataclass(frozen=True)
class Parameters:
    contour: float = 1.0
    direction: float = 1.0
    depth: float = 0.36
    points: int = 0
    sigma: float = 29.0
    spread: float = 3.0
    iters: int = 15
    grid: int = 5

    def __post_init__(self):
        if (
            not all(isinstance(p, int) for p in (self.points, self.iters, self.grid))
            or not 0 <= self.points <= 180
            or not 1 <= self.iters <= 72
            or not 2 <= self.grid <= 14
            or not 10 <= self.sigma <= 100
            or not 0.0 < self.spread <= 15.0
            or not all(0 <= v <= 10 for v in (self.contour, self.direction, self.depth))
            or self.contour + self.direction + self.depth <= 0
        ):
            raise ValueError("Check neutral fit settings")


class Field:
    """Smooth displacement shared by the head and unobserved interior.
    This is a geometric hypothesis. Never apply the warp to a tooth as a rig.
    """

    def __init__(self, centers, sigma):
        if (
            centers.ndim != 2
            or centers.shape[1] != 3
            or not 10 <= sigma <= 100
            or not np.isfinite(centers).all()
        ):
            raise ValueError("Check field support")
        self.centers = centers.copy()
        self.sigma = sigma
        self.n = len(centers)

    @classmethod
    def covering(cls, skin, anchor, count, sigma):
        local = skin - anchor
        ok = (local[:, 1] > -65) & (local[:, 2] > -222) & (np.abs(local[:, 0]) < 120)
        candidates = skin[ok][::3]
        if count > len(candidates) or len(candidates) == 0:
            raise ValueError("Check head region")
        a = anchor + np.array([0.0, 40.0, 0.0])
        dist = np.full(len(candidates), np.inf)
        ids = []
        for i in range(count):
            if i == 0:
                j = np.argmin(((candidates - a) ** 2).sum(1))
            else:
                j = np.argmax(dist)
            ids.append(j)
            dist = np.minimum(dist, ((candidates - candidates[j]) ** 2).sum(1))
        return cls(candidates[ids], sigma)

    def evaluate(self, v, grad=False):
        if v.ndim != 2 or v.shape[1] != 3 or not np.isfinite(v).all():
            raise ValueError("Check material coordinates")
        r = cdist(v, self.centers, "sqeuclidean")
        r *= -0.5 / self.sigma**2
        np.exp(r, out=r)
        # Vanish outside the head without normalizing distant weights to one.
        r /= 0.04 + r.sum(1, keepdims=True)
        if not grad:
            return r
        q = (self.centers[None, :, :] - v[:, None, :]) / self.sigma**2
        g = r[:, :, None] * (q - np.sum(r[:, :, None] * q, 1, keepdims=True))
        return r, g

    def change(self, material, coeff, normals):
        """Differential of unit normal under the current deformation.
        Use inverse transpose, allowing for an already displaced base."""
        w, dw = self.evaluate(material, True)
        D = np.eye(3) + np.einsum("nkc,kd->ndc", dw, coeff, optimize=True)
        if np.linalg.det(D).min(initial=1.0) < 0.30:
            raise ValueError("Fold in deformation")
        gradient = dw @ np.linalg.inv(D)
        tangent = (
            gradient
            - (gradient * normals[:, None, :]).sum(2, keepdims=True)
            * normals[:, None, :]
        )
        return w, -tangent.swapaxes(1, 2)

    def quality(self, v, coeff):
        _, dw = self.evaluate(v, True)
        D = np.einsum("nkc,kd->ndc", dw, coeff, optimize=True)
        return dict(
            gradient=float(np.linalg.svd(D, compute_uv=False).max(initial=0.0)),
            volume=float(np.linalg.det(np.eye(3) + D).min(initial=1.0)),
        )


def smooth_gradient(a):
    a = np.asarray(a, dtype="f")
    gx, gy = (
        cv2.Sobel(a, cv2.CV_32F, i, j, ksize=3, scale=0.125)
        for i, j in [(1, 0), (0, 1)]
    )
    return np.stack((gx, gy), -1)


def silhouette(mask, step_mm):
    if (
        mask.ndim != 2
        or mask.dtype != bool
        or not mask.any()
        or mask.all()
        or not 0.0 < step_mm < 3.0
    ):
        raise ValueError("Invalid contour")

    def distance(x):
        return cv2.distanceTransform(x.astype("B"), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)

    s = (
        distance(mask) - distance(~mask) + np.where(mask, -0.5, 0.5).astype("f")
    ) * step_mm
    return np.dstack((s, smooth_gradient(s)))


def border(inside):
    pieces = []
    for y, x in ((1, 0), (0, 1)):
        mask = inside[0 : len(inside) - y, 0 : inside.shape[1] - x] != inside[y:, x:]
        i, j = np.where(mask)
        m = ~inside[i, j]
        pieces.append(np.c_[i + y * m, j + x * m, j + 0.5 * x, i + 0.5 * y])
    z = np.concatenate(pieces, 0)
    return z[:, :2].astype(int).T, z[:, 2:]


def interpolate(v, t, screen, where):
    hit, bar = screen
    ids = t[hit[where]]
    b = bar[where]
    return np.einsum("ni,nij->nj", np.c_[1.0 - b.sum(1), b], v[ids])


class View:
    def __init__(self, obs):
        self.obs = obs
        self.plane = obs.plane
        self.valid = obs.valid.all(0) & obs.foreground
        self.dist = (
            cv2.distanceTransform(self.valid.astype("B"), cv2.DIST_L2, 5)
            * self.plane.step
        )
        self.edge = silhouette(obs.foreground, self.plane.step)
        good = unit(obs.normals.mean(0))
        reliability = np.linalg.norm(obs.normals[0] - obs.normals[1], axis=2)
        self.conf = 1.0 / np.sqrt(1.0 + (reliability / 0.22) ** 2)
        self.raw = np.dstack((good, obs.depths.mean(0))).astype("f")
        if not np.isfinite(self.raw).all():
            raise ValueError("Check observation fields")
        self.width = None

    def prepare(self, width):
        if self.width != width:
            self.width = width
            self.field = blur(self.raw, self.valid, width / self.plane.step)
            self.field[:, :, :3] = unit(self.field[:, :, :3])
            self.gradient = smooth_gradient(self.field)
        return self

    def visible(self, c, mesh, v, anchor, cfg):
        """Store only visible neutral skin and its foreground edge."""
        pl = self.plane
        hit, b, z = raster(pl.clip(c.project(v)), mesh.tri, *pl.size)
        skin = (hit >= 0) & (mesh.part[hit] == 1)
        ij, xy = border(hit >= 0)
        edge = skin[tuple(ij)]
        rows = tuple(ij[:, edge])
        p = interpolate(v, mesh.tri, (hit, b), rows)
        a = interpolate(mesh.neutral, mesh.tri, (hit, b), rows)
        good = a[:, 1] > anchor[1] - 54.0
        self.line = (p[good], a[good], sample(self.edge, xy[edge][good]).astype(float))
        if good.sum() < 30:
            raise ValueError("Insufficient contour")
        use = skin & (self.dist > max(0.68, self.width * 0.48))
        h = cfg.grid
        i, j = np.where(use[::h, ::h])
        where = (i * h, j * h)
        a = interpolate(mesh.neutral, mesh.tri, (hit, b), where)
        included = a[:, 1] > anchor[1] - 54.0
        return hit, b, tuple(idx[included] for idx in where), a[included], skin

    def collect(self, c, mesh, v, n, anchor, cfg):
        hit, b, where, a, skin = self.visible(c, mesh, v, anchor, cfg)
        if len(a) < 180:
            raise ValueError("Too little registered skin")
        tri = mesh.tri
        p = interpolate(v, tri, (hit, b), where)
        # Blur corresponding fields before taking their difference. Do not
        # smooth the mesh or let a normal from the background darken an edge.
        i, j = np.where(skin)
        nn = np.zeros((*hit.shape, 3), "f")
        nn[i, j] = unit(interpolate(n, tri, (hit, b), (i, j)))
        norm = unit(blur(nn, skin, self.width / self.plane.step)[where].astype(float))
        target = self.field[where].astype(float)
        g = self.gradient[where].astype(float)
        keep = (norm @ c.R[2] > 0.23) & (target[:, 2] > 0.18)
        if keep.sum() < 150:
            raise ValueError("Too little surface evidence")
        self.surface = (
            p[keep],
            a[keep],
            norm[keep],
            target[keep],
            g[keep],
            self.conf[where][keep],
        )
        return self


def jacobian(camera, anchor, p, material, field, coeff, normals=None):
    """Jacobian of image-space position, optical z and optional normal.
    Each control is one xyz displacement, flattened control-major.
    """
    is_normal = normals is not None
    d = differential(camera, anchor, p, normals)
    if is_normal:
        xy, dn = d
    else:
        xy = d
    if not field.n:
        return d
    if is_normal:
        w, gradient = field.change(material, coeff, normals)
    else:
        w = field.evaluate(material)
    T = np.empty((len(p), 3, 3))
    T[:, :2] = camera.differential(p)
    T[:, 2] = camera.R[2]
    dx = (T[:, :, None, :] * w[:, None, :, None]).reshape((len(p), 3, -1))
    out = np.concatenate([xy, dx], 2)
    if not is_normal:
        return out
    gn = camera.R @ gradient
    q = (gn[..., None] * normals[:, None, None, :]).reshape(len(p), 3, -1)
    return out, np.concatenate([dn, q], 2)


def reduce_rows(error, J, weight, scale, clip=2.0):
    """Small dense normal block, robustified per measurement."""
    v = error / scale
    norm = np.linalg.norm(v, axis=1)
    a = np.asarray(weight) / scale / np.power(1.0 + (norm / clip) ** 2, 0.25)
    mat = np.concatenate((J, error[:, :, None]), 2)
    mat = (mat * a[:, None, None]).reshape(-1, mat.shape[-1])
    return mat.T @ mat


def equations(view, camera, anchor, cfg, field, coeff):
    pl = view.plane
    factor = pl.pitch / pl.step
    p, a, obs = view.line
    J = jacobian(camera, anchor, p, a, field, coeff)
    L = (obs[:, None, 1:] @ J[:, :2]) * factor
    residual = obs[:, 0:1]
    d = reduce_rows(residual, L, cfg.contour * np.sqrt(145.0 / len(p)), 0.91, 2.4)
    p, a, n, y, g, w = view.surface
    jp, jn = jacobian(camera, anchor, p, a, field, coeff, n)
    g = g * factor
    du = g @ jp[:, :2]
    normal = n @ camera.R.T - y[:, :3]
    rot = jn - du[:, :3]
    d += reduce_rows(normal, rot, w * cfg.direction * np.sqrt(690.0 / len(p)), 0.145)
    dz = (p - anchor) @ camera.R[2] - y[:, 3]
    Z = jp[:, 2] - du[:, 3]
    off = np.median(dz)
    zw = w / (1.0 + ((dz - off) / 4.5) ** 2) ** 0.5
    # Eliminate one free range offset per camera from both halves.
    A = np.column_stack([Z, dz])
    A = (A - np.average(A, 0, weights=zw**2)) * zw[:, None]
    d += A.T @ A * (cfg.depth / 3.5) ** 2 * (270.0 / len(p))
    stats = dict(
        contour=float(np.mean(residual**2) ** 0.5),
        normal=float(np.median(np.linalg.norm(normal, axis=1)) * 180 / np.pi),
        depth=float(np.median(abs(dz - off))),
        samples=len(p),
    )
    return d, stats


def fit(mesh, initial, plates, anchor, cfg, callback=None, *, markers=None):
    if (
        set(initial) != set(plates)
        or len(plates) < 2
        or mesh.tri.shape != (len(mesh.part), 3)
        or not np.isfinite(mesh.neutral).all()
        or np.shape(anchor) != (3,)
    ):
        raise ValueError("Check neutral inputs")
    p = mesh.neutral
    skin = np.unique(mesh.tri[mesh.part == 1])
    keys = list(plates)
    field = Field.covering(p[skin], anchor, cfg.points, cfg.sigma)
    weights = field.evaluate(p)
    coeff = np.zeros((field.n, 3))
    if markers is not None:
        groups, image, weight = markers
        if not 0 < weight <= 20 or set(image) - set(initial):
            raise ValueError("Check landmark settings")
        points = Landmarks(p, weights, groups, image)
    stats = []
    views = {k: View(obs) for k, obs in plates.items()}
    camera = {k: step(c, anchor, np.zeros(6)) for k, c in initial.items()}
    size = 6 * len(plates)
    n = size + 3 * field.n
    x = np.zeros(n)
    prior = np.r_[
        np.tile([15.0, 15.0, 12.0, 16.0, 6.0, 8.0], len(plates)),
        np.full(3 * field.n, cfg.spread),
    ]
    for i in range(cfg.iters + 1):
        frac = i / cfg.iters
        width = 3.4 if frac < 0.32 else 1.65 if frac < 0.6 else 0.76
        v = p + weights @ coeff
        normal = directions(v, mesh.tri)
        active = {}
        if markers is not None:
            points.update(coeff)
        mat = np.zeros((n + 1, n + 1))
        for j, k in enumerate(keys):
            view = views[k].prepare(width)
            c = camera[k]
            view.collect(c, mesh, v, normal, anchor, cfg)
            local, score = equations(view, c, anchor, cfg, field, coeff)
            if markers is not None:
                rows = points.project(k, c, anchor, view.plane.pitch)
                if rows is not None:
                    residual, terms = rows
                    local += reduce_rows(residual, terms, weight, 1.0)
                    score["marker"] = np.linalg.norm(residual, axis=1).tolist()
            indices = np.r_[j * 6 : j * 6 + 6, size : n + 1]
            mat[np.ix_(indices, indices)] += local
            active[k] = score
        quality = field.quality(p[skin[::12]], coeff)
        info = dict(iteration=i, width=width, views=active, **quality)
        stats.append(info)
        if callback:
            callback(i, info, camera, v)
        if i == cfg.iters:
            break
        damping = np.tile([1.5, 1.5, 1.8, 1.8, 1.5, 2.0], len(keys))
        lam = np.r_[damping, np.full(3 * field.n, 3.0 * cfg.spread)]
        penalty = prior**-2
        delta = solve(
            mat[:n, :n] + np.diag(penalty + lam**-2),
            -mat[:n, n] - penalty * x,
            assume_a="pos",
        )
        speed = np.max(
            abs(delta[:size].reshape(-1, 6)) / [4.0, 4.0, 4.0, 4.0, 3.0, 3.0]
        )
        speed = max(1.0, speed, np.max(abs(delta[size:]), initial=0.0) / 2.5)
        update = delta / speed
        x += update
        coeff = x[size:].reshape(-1, 3)
        for j, k in enumerate(keys):
            camera[k] = step(camera[k], anchor, update[6 * j : 6 * j + 6])
        info["step"] = float(np.max(abs(update)))
    return camera, v, field, coeff, stats
