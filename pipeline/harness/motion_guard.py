"""Repair isolated intersecting motions on a shared coarse control vector.

Each site has rest positions at the evaluated detail level, an interpolation
operator from the local cage, and a triangle list. Positions and offsets are
in mm. The neutral skin and all other controls stay untouched.
"""

from dataclasses import dataclass
import numpy as np
from scipy import sparse
from scipy.optimize import minimize
from harness.separation import axes
from harness.contact import crossings
from harness.lid_motion import Planes
from harness.surface import dot


@dataclass
class Site:
    rest: np.ndarray
    operator: sparse.csr_matrix
    triangles: np.ndarray
    # Residual measured after applying modifiers in the destination rig.
    bias: np.ndarray | None = None

    def check(self, delta):
        if (
            self.rest.shape != (self.operator.shape[0], 3)
            or delta.shape != (self.operator.shape[1], 3)
            or not np.isfinite(self.rest).all()
            or not np.isfinite(self.operator.data).all()
            or (
                self.bias is not None
                and (
                    self.bias.shape != self.rest.shape
                    or not np.isfinite(self.bias).all()
                )
            )
        ):
            raise ValueError("Check surface motion basis")


def guide_axes(a, b, u, w, margin):
    """Choose the closest earlier non-intersecting configuration.

    a,b are the two triangles at the exercise sample. u,w are their
    displacements from rest. Keep the two halves in their original order.
    """
    selected = np.zeros_like(a[:, 0])
    h = np.zeros(len(a))
    for scale in (0.006, 0.015, 0.03, 0.06, 0.12, 0.25, 0.5, 1.0):
        at = h < 0.25 * margin
        if not at.any():
            break
        n, g = axes(a[at] - scale * u[at], b[at] - scale * w[at])
        selected[at] = n
        h[at] = g
    if np.any(h <= 0):
        raise ValueError("Intersecting rest configuration")
    return selected


def restore(
    sites,
    delta,
    *,
    margin=0.034,
    steps=9,
    times=(0.5, 0.75, 0.875, 0.94, 0.97, 1.0),
    maximum=0.95,
):
    """Add small unilateral constraints until all sampled motions clear."""
    if (
        margin <= 0
        or steps < 1
        or maximum <= 0
        or not len(times)
        or not sites
        or not np.isfinite(delta).all()
        or not np.all((np.asarray(times) > 0) & (np.asarray(times) <= 1))
    ):
        raise ValueError("Invalid motion guard")
    for s in sites:
        s.check(delta)
    n = len(delta)
    lin = Planes(n)
    dx = np.zeros_like(delta, dtype=float)
    report = []
    for step in range(steps + 1):
        active = 0
        for site in sites:
            p, A, tri = site.rest, site.operator, site.triangles
            baseline = A @ delta
            if site.bias is not None:
                baseline += site.bias
            move = baseline + A @ dx
            for t in times:
                state = p + t * move
                hit = crossings(state * 0.001, tri)
                if not len(hit):
                    continue
                active += len(hit)
                i, j = tri[hit].transpose(1, 0, 2)
                axis = guide_axes(state[i], state[j], t * move[i], t * move[j], margin)
                x, y = i.repeat(3, 1).ravel(), np.tile(j, (1, 3)).ravel()
                directions = axis.repeat(9, axis=0)
                c = A[x] - A[y]
                goal = (margin - dot(p[x] - p[y], directions)) / t - dot(
                    baseline[x] - baseline[y], directions
                )
                lin.add(c, directions, goal, 1200.0)
        report.append(active)
        if active == 0:
            return delta + dx, dict(
                pairs=report,
                peak_mm=float(np.linalg.norm(dx, axis=1).max()),
                planes=len(lin.rhs) if lin.blocks else 0,
            )
        if step == steps:
            break
        diag = lin.seal()
        ix = diag.max(1) > 0
        scale = 1.0 / np.sqrt(1 + diag[ix])

        def objective(x):
            z = np.zeros_like(dx)
            z[ix] = x.reshape(-1, 3) * scale
            cost, g = lin.evaluate(z)
            return cost + 0.5 * np.sum(z * z), ((g + z)[ix] * scale).ravel()

        result = minimize(
            objective,
            (dx[ix] / scale).ravel(),
            method="L-BFGS-B",
            jac=True,
            options={"ftol": 1.0e-13, "gtol": 1.0e-10, "maxiter": 280},
        )
        dx[ix] = result.x.reshape(-1, 3) * scale
        peak = np.linalg.norm(dx, axis=1).max()
        if not np.isfinite(peak) or peak > maximum:
            raise ValueError(f"Unstable change {peak} mm")
    raise ValueError(f"Motion still intersects {report}")


def coupled_site(site, weights, neutral_motion):
    """Expose one measured pose to a block of shared control adjustments.

    The baseline is the measured displacement, including jaw, modifier and
    other interactions. The local derivative is repeated in channel order.
    """
    w = np.asarray(weights, dtype=float)
    if w.ndim != 1 or not np.isfinite(w).all() or not w.any():
        raise ValueError("Check pose mixture")
    operator = sparse.hstack(
        [site.operator * x if x else sparse.csr_matrix(site.operator.shape) for x in w],
        format="csr",
    )
    return Site(site.rest, operator, site.triangles, neutral_motion)
