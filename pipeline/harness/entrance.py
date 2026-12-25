"""An analytic entrance pupil on an articulated eye.

Millimetres in eye coordinates. The anterior pole is at 0 and looks toward
+z. Incident rays travel into the eye. These are geometric measurements
of the visible aperture, separate from a surface material or a glint.
"""

from dataclasses import dataclass
import numpy as np


def norm(v):
    return np.linalg.norm(v, axis=-1)


def dot(a, b):
    return np.sum(a * b, axis=-1)


def normalize(v):
    d = norm(v)
    if np.any(d < 1e-10) or not np.isfinite(d).all():
        raise ValueError("Invalid ray direction")
    return v / d[..., None]


@dataclass(frozen=True)
class Surface:
    radius: float
    conic: float
    depth: float

    def __post_init__(self):
        if not (
            4.0 < self.radius < 16.0
            and -1.0 <= self.conic <= 0.8
            and 0.0 <= self.depth < 2.0
        ):
            raise ValueError("Check corneal surface")

    def sag(self, radial):
        a = np.asarray(radial)
        q = 1.0 - (1.0 + self.conic) * (a / self.radius) ** 2
        if not np.all(q > 0.0) or not np.all(a >= 0.0):
            raise ValueError("Outside surface")
        return a**2 / (self.radius * (1.0 + np.sqrt(q)))

    def cross(self, p, d):
        """First intersection with the anterior branch of a conic."""
        k = np.array([1.0, 1.0, 1.0 + self.conic])
        q = p + np.array([0.0, 0.0, self.depth])
        a = dot(d * k, d)
        b = dot(q * k, d) + self.radius * d[..., 2]
        c = dot(q * k, q) + 2.0 * self.radius * q[..., 2]
        disc = b * b - a * c
        # The nearer root. Use the reciprocal product formulation when
        # subtracting two like-signed terms, including the paraboloid limit.
        root = np.sqrt(np.maximum(0.0, disc))
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.where(b < 0.0, c / (-b + root), (-b - root) / a)
        valid = (disc >= 0.0) & np.isfinite(t) & (t >= -1.0e-8)
        x = q + np.where(valid, t, 0.0)[..., None] * d
        grad = k * x + np.array([0.0, 0.0, self.radius])
        valid &= grad[..., 2] > 1.0e-8
        n = grad / np.maximum(norm(grad)[..., None], 1.0e-12)
        return x - np.array([0.0, 0.0, self.depth]), n, valid


def transmit(d, n, start, end):
    """Snell transmission through an incoming interface with outward normal n."""
    if not (1.0 <= start < 2.0 and 1.0 <= end < 2.0):
        raise ValueError("Check index of refraction")
    c = -dot(d, n)
    ratio = start / end
    k = 1.0 - ratio**2 * (1.0 - c * c)
    success = (k >= 0.0) & (c > 0.0)
    out = ratio * d + (ratio * c - np.sqrt(np.maximum(k, 0.0)))[..., None] * n
    return np.where(success[..., None], out, d), success


@dataclass(frozen=True)
class Rays:
    point: np.ndarray
    normal: np.ndarray
    iris: np.ndarray
    passed: np.ndarray


@dataclass(frozen=True)
class Chamber:
    """Simplified unaccommodated schematic eye with a planar iris stop."""

    anterior: Surface = Surface(7.77, -0.15, 0.0)
    posterior: Surface = Surface(6.40, -0.275, 0.55)
    stop: float = 3.70
    cornea: float = 1.376
    aqueous: float = 1.3374

    def __post_init__(self):
        if not (
            0.0 == self.anterior.depth < self.posterior.depth < self.stop
            and 2.4 <= self.stop < 5.0
            and 1.0 <= self.cornea <= 1.55
            and 1.0 <= self.aqueous <= 1.55
        ):
            raise ValueError("Check eye chamber")

    def trace(self, origin, direction):
        p = np.asarray(origin, dtype=float)
        d = normalize(np.asarray(direction, dtype=float))
        if p.shape != d.shape or p.shape[-1:] != (3,) or not np.isfinite(p).all():
            raise ValueError("Check eye rays")
        x, n, hit = self.anterior.cross(p, d)
        dt, inward = transmit(d, n, 1.0, self.cornea)
        y, m, inside = self.posterior.cross(x, dt)
        dq, open_ = transmit(dt, m, self.cornea, self.aqueous)
        good = hit & inward & inside & open_ & (dq[..., 2] < -1.0e-7)
        t = (-self.stop - y[..., 2]) / np.where(good, dq[..., 2], -1.0)
        good &= t > 0.0
        at = y[..., :2] + t[..., None] * dq[..., :2]
        return Rays(x, n, np.where(good[..., None], at, 0.0), good)

    def stop_radius(self, entrance):
        """Physical stop for a desired frontal apparent radius in orthographic view."""
        if not 0.55 <= entrance <= 4.2:
            raise ValueError("Check measured entrance radius")
        ray = self.trace([entrance, 0.0, 20.0], [0.0, 0.0, -1.0])
        if not ray.passed:
            raise ValueError("No transmitted ray")
        return float(ray.iris[0])


@dataclass(frozen=True)
class Cap:
    """Locate a corneal cap from the existing limbus and pupil edge loops."""

    ids: np.ndarray
    center: np.ndarray
    axes: np.ndarray
    radius: float
    entrance: float
    opening: float
    chamber: Chamber

    @classmethod
    def from_mesh(cls, v, t, part, side, chamber=Chamber()):
        if (
            side not in ("L", "R")
            or v.ndim != 2
            or v.shape[1] != 3
            or t.shape != (len(part), 3)
            or not np.isfinite(v).all()
            or t.dtype.kind not in "ui"
            or np.min(t) < 0
            or np.max(t) >= len(v)
        ):
            raise ValueError("Check articulated eye geometry")
        keep = (v[t[:, 0], 0] > 0) == (side == "L")
        sclera, iris, pupil = [np.unique(t[keep & (part == mat)]) for mat in (2, 3, 4)]
        outer = np.intersect1d(sclera, iris)
        inner = np.intersect1d(iris, pupil)
        if min(len(outer), len(inner)) < 16:
            raise ValueError("Need a separate circular iris and pupil")
        a = v[outer].mean(0)
        b = v[inner].mean(0)
        forward = normalize(b - a)
        x = normalize((v[outer[0]] - a) - forward * dot(v[outer[0]] - a, forward))
        axes = np.vstack([x, np.cross(forward, x), forward])

        def radius(points, center):
            q = (v[points] - center) @ axes.T
            d = norm(q[:, :2])
            if np.ptp(d) > 0.12 or np.max(np.abs(q[:, 2])) > 0.28:
                raise ValueError("Eye is distorted or boundaries are ambiguous")
            return float(d.mean())

        r = radius(outer, a)
        p = radius(inner, b)
        if not 4.0 < r < 7.2 or not p < r - 0.7:
            raise ValueError("Check optical units or loops")
        offset = chamber.anterior.sag(r)
        return cls(
            np.union1d(iris, pupil),
            a + offset * forward,
            axes,
            r,
            p,
            chamber.stop_radius(p),
            chamber,
        )

    def surface(self, v):
        local = (v[self.ids] - self.center) @ self.axes.T
        local[:, 2] = -self.chamber.anterior.sag(norm(local[:, :2]))
        return local @ self.axes + self.center

    def rays(self, camera, uv):
        z = camera.project(self.center)[2]
        if uv.ndim != 2 or uv.shape[1] != 2:
            raise ValueError("Check pupil pixels")

        def points(depth):
            a = camera.back(np.column_stack([uv, np.full(len(uv), depth)]))
            return (a - self.center) @ self.axes.T

        start = points(z + 25.0)
        return self.chamber.trace(start, points(z) - start)

    def sample(self, camera, uv):
        bundle = self.rays(camera, uv)
        covered = norm(bundle.point[:, :2]) <= self.radius + 1.0e-5
        pupil = (norm(bundle.iris) < self.opening) & bundle.passed & covered
        return pupil, bundle


def domes(mesh, v):
    """Return a copy, keeping the eyelids, eye pose and all sockets unchanged."""
    caps = {s: Cap.from_mesh(v, mesh.tri, mesh.part, s) for s in ("L", "R")}
    if np.intersect1d(caps["L"].ids, caps["R"].ids).size:
        raise ValueError("Overlapping eyes")
    moved = v.copy()
    for cap in caps.values():
        moved[cap.ids] = cap.surface(v)
    return moved, caps
