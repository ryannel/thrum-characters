"""A reversible shaping basis for the facing sides of rigid dental crowns."""

from dataclasses import dataclass
import numpy as np


def qualities(p, q, tri):
    """Minimum cosine and range of relative triangle area in the material mesh."""

    def areas(v):
        a, b, c = v[tri].transpose((1, 0, 2))
        return np.cross(b - a, c - a)

    f, g = areas(p), areas(q)
    x, y = [np.linalg.norm(t, axis=1) for t in (f, g)]
    if not np.isfinite(x + y).all() or min(x.min(), y.min()) < 1.0e-10:
        raise ValueError("Degenerate surface")
    return dict(
        cosine=float(np.min(np.sum(f * g, axis=1) / (x * y))),
        area_min=float(min(y / x)),
        area_max=float(max(y / x)),
    )


@dataclass(frozen=True)
class Strip:
    vertices: np.ndarray
    push: np.ndarray
    basis: np.ndarray

    def apply(self, weights):
        w = np.asarray(weights, float)
        if (
            w.shape != (self.basis.shape[1],)
            or not np.isfinite(w).all()
            or min(w) < 0
            or max(w) > 1
        ):
            raise ValueError("Check local strength")
        return (self.basis @ w)[:, None] * self.push


def facing_strip(
    facing,
    p,
    a,
    b,
    *,
    reach=1.65,
    vertical=0.32,
    spread=0.32,
    offset=0.16,
    width=0.24,
    gap=0.035
):
    """Return bounded medial motions between one pair of anatomical neighbours.

    Distances local to this pair share the crown's height scale. The smallest
    gap remains at least the lesser of the original clearance and the requested
    floor. The caller must test the assembled arch and moving tissue separately.
    """
    if not (
        0.1 <= reach <= 3
        and 0 <= vertical <= 1
        and 0.05 <= spread <= 1
        and 0 <= offset <= 1
        and 0.05 <= width <= 1
        and 0 < gap <= 1
    ):
        raise ValueError("Check support parameters")
    if np.intersect1d(a, b).size or not len(a) or not len(b):
        raise ValueError("Check independent crowns")
    idx = np.r_[a, b]
    side = np.r_[np.ones(len(a)), -np.ones(len(b))]
    x, y, z = facing.local(p[idx]).T
    height = min(np.ptp(y[: len(a)]), np.ptp(y[len(a) :]))
    if not 3 < height < 20 or max(side * z) > 1.0e-6:
        raise ValueError("Check crown units and facing convention")
    # Keep the lateral arms short relative to crown thickness. At zero
    # distance the residual slope stays positive whenever strength < one.
    d = np.maximum(0.0, -side * z - 0.5 * gap)
    h = y / height
    depth = -x / height
    reach = min(
        reach * height / 10.0, 0.38 * min(np.ptp(z[: len(a)]), np.ptp(z[len(a) :]))
    )
    q = (
        (d / reach) ** 2
        + ((h - vertical) / spread) ** 4
        + ((depth - offset) / width) ** 4
    )
    strength = d * np.exp(-np.minimum(q, 50.0))
    u = np.clip(h, 0, 1)
    v = np.clip(depth / 0.5, 0, 1)
    levels = np.column_stack(((1 - u) ** 2, 2 * u * (1 - u), u * u))
    # Smooth partition of unity. Each side can answer separately.
    key = np.column_stack((levels * (1 - v[:, None]), levels * v[:, None]))
    key = np.column_stack((key * (side[:, None] > 0), key * (side[:, None] < 0)))
    use = strength > 1e-6
    return Strip(
        idx[use], (side[use] * strength[use])[:, None] * facing.axes[:, 2], key[use]
    )


def safe(qualities, *, angle=0.75, scale=(0.55, 1.8)):
    return bool(
        qualities["cosine"] >= angle
        and qualities["area_min"] >= scale[0]
        and qualities["area_max"] <= scale[1]
    )
