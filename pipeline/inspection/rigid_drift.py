"""Reproject a rigid feature using only spatially separate landmarks.

Use query pixels in the starting photograph. The changed image has already
been registered by a similarity. Fit the residual with a 3-D camera motion.
Keep test marks and the feature itself out of the free fit. Force its measured
vertical motion only in a counterfactual, then check those same test marks.
"""

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from harness.stage import apply


class Head:
    """Millimetres in world space, xy and displacement in registered image pixels."""

    def __init__(
        self,
        lens,
        affine,
        source,
        target,
        query,
        train,
        test,
        dy,
        *,
        zoom=False,
        post=None
    ):
        post = np.eye(2, 3) if post is None else post
        for m in (affine, post):
            if (
                np.shape(m) != (2, 3)
                or not np.isfinite(m).all()
                or abs(np.linalg.det(m[:, :2])) < 0.01
            ):
                raise ValueError("Check registration")
        self.post = post
        if (
            source.ndim != 2
            or source.shape[1] != 3
            or target.shape != (len(source), 2)
            or query.ndim != 2
            or query.shape[1] != 3
            or not len(query)
            or not all(np.isfinite(v).all() for v in (source, target, query, dy))
            or np.ndim(dy)
        ):
            raise ValueError("Check input points")
        if (
            any(m.shape != (len(source),) or m.dtype != bool for m in (train, test))
            or (train & test).any()
            or train.sum() < 8
            or test.sum() < 4
        ):
            raise ValueError("Need distinct fit and test points")
        spread = np.linalg.svd(
            source[train] - source[train].mean(axis=0), compute_uv=False
        )
        if spread[-1] < max(1.0e-4, 0.012 * spread[0]):
            raise ValueError("Insufficient depth variation")
        self.lens = lens
        self.affine = affine
        self.p = source
        self.q = target
        self.t = query
        self.train = train
        self.test = test
        self.dy = dy
        self.zoom = zoom
        self.center = self.p[train].mean(axis=0)
        self.x0 = np.zeros(6 + int(zoom))
        limit = np.r_[np.full(3, np.radians(18.0)), [65.0, 65.0, 350.0]]
        if zoom:
            limit = np.r_[limit, np.log(1.5)]
        self.limit = limit
        self.initial = apply(self.affine, lens.project(self.t)[:, :2])

    def project(self, x, v):
        q = (v - self.center) @ Rotation.from_rotvec(x[:3]).as_matrix().T + self.center
        z = self.lens.project(q + x[3:6] @ self.lens.R)[..., :2]
        if self.zoom:
            z = self.lens.center + np.exp(x[6]) * (z - self.lens.center)
        return apply(self.post, apply(self.affine, z))

    def drift(self, x):
        return self.project(x, self.t) - self.initial

    def solve(self, fixed=False):
        # Enforce the mean shift, leaving the horizontal direction and
        # variation within the feature free to favour the pose hypothesis.
        # Translation along camera Y does not affect perspective depth.
        # Eliminate that variable exactly in the forced solve. A stiff
        # penalty exhausted evaluations in the focal-length sweep.
        active = np.arange(len(self.x0)) != 4 if fixed else np.ones(len(self.x0), bool)

        def unpack(z):
            if not fixed:
                return z
            x = self.x0.copy()
            x[active] = z
            y = self.drift(x)[:, 1].mean()
            x[4] = 1.0
            gain = self.drift(x)[:, 1].mean() - y
            if abs(gain) < 1.0e-6:
                raise ValueError("Degenerate vertical projection")
            x[4] = (self.dy - y) / gain
            return x

        def objective(z):
            return (
                self.project(unpack(z), self.p[self.train]) - self.q[self.train]
            ).ravel()

        limit = self.limit[active]
        s = least_squares(
            objective,
            self.x0[active],
            bounds=(-limit, limit),
            x_scale="jac",
            max_nfev=240,
        )
        x = unpack(s.x)
        delta = self.drift(x)
        norm = np.linalg.norm(self.project(x, self.p) - self.q, axis=1)
        return dict(
            fitted=int(np.count_nonzero(norm[self.train] < 3.0)),
            verified=int(np.count_nonzero(norm[self.test] < 3.0)),
            p90=float(np.quantile(norm[self.test], 0.9)),
            x=x.tolist(),
            angle=float(np.degrees(np.linalg.norm(x[:3]))),
            zoom=float(np.exp(x[6])) if self.zoom else 1.0,
            bound=float(np.max(abs(x) / self.limit)),
            px=float(delta[:, 1].mean()),
            dx=float(delta[:, 0].mean()),
            fit=float(np.median(norm[self.train])),
            held=float(np.median(norm[self.test])),
            valid=bool(s.success and np.all(abs(x) <= self.limit + 1.0e-6)),
        )


def assess(rows, *, tolerance=4.0, minimum=12):
    """Finite sensitivity test. Never use a weak camera as disproof of rigidity."""
    if not rows or not np.isfinite(tolerance) or tolerance <= 0 or minimum < 4:
        raise ValueError("Missing tests or thresholds")
    dy = rows[0]["drift"]
    if any(abs(q["drift"] - dy) > 0.001 for q in rows):
        raise ValueError("Changed probe")
    free = [q["free"] for q in rows]
    fixed = [q["fixed"] for q in rows]
    shift = np.array([v["px"] for v in free])
    cost = np.asarray([v["held"] for v in fixed])
    base = np.asarray([v["held"] for v in free])
    gaps = np.abs(shift - dy)
    output = dict(
        shift=[float(shift.min()), float(shift.max())],
        forced=[float(cost.min()), float(cost.max())],
        baseline=[float(base.min()), float(base.max())],
        least_loss=float(np.min(cost - base)),
        least_difference=float(gaps.min()),
        forced_miss=float(max(abs(x["px"] - dy) for x in fixed)),
    )
    if (
        any(
            q["test"] < minimum
            or q["train"] < minimum
            or q["free"]["verified"] < 0.70 * q["test"]
            for q in rows
        )
        or max(base) > 1.5
        or any(not v["valid"] for v in free + fixed)
        or output["forced_miss"] > 0.25
    ):
        result = "weak"
    elif max(gaps) <= tolerance:
        result = "compatible"
    elif (
        min(gaps) > tolerance
        and np.all(cost >= base * 3)
        and np.all(cost >= base + 1.0)
    ):
        result = "conflict"
    else:
        result = "ambiguous"
    return dict(status=result, **output)
