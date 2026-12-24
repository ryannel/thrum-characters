"""Best possible agreement for corresponding feature positions.

For a fixed pinhole camera, an image tolerance rectangle becomes four
half-spaces in front of the camera. Intersect all these pyramids with
a bounded anatomical search box. Bisection tests the smallest worst
coordinate error permitted by the observations, before choosing a mesh,
regularizer, rig or optimizer. Units are image-plane mm at each view.

Correlated detectors, sliding silhouettes or a wrong camera can all make
the observations inconsistent. The interval is conditional on the supplied
measurements and box. It does not certify the subject's anatomy.
"""

from dataclasses import dataclass
import numpy as np
from scipy.optimize import least_squares, linprog


@dataclass(frozen=True)
class Track:
    lens: object
    xy: np.ndarray
    pitch: float

    def __post_init__(self):
        if (
            np.shape(self.xy) != (2,)
            or not np.isfinite(self.xy).all()
            or not 0 < self.pitch < 10
        ):
            raise ValueError("Check feature and image scale")
        c = self.lens
        if not (
            c.focal > 0
            and c.inverse >= 0
            and np.isfinite([c.focal, c.inverse]).all()
            and np.shape(c.R) == (3, 3)
            and np.shape(c.center) == (2,)
            and np.shape(c.origin) == (3,)
            and np.allclose(c.R @ c.R.T, np.eye(3), atol=1.0e-5)
            and np.isfinite(c.center).all()
            and np.isfinite(c.origin).all()
        ):
            raise ValueError("Check fixed camera")

    def error(self, p):
        c = self.lens
        if ((p - c.origin) @ c.R[2]) * c.inverse >= 1.0:
            raise ValueError("Behind camera")
        return (c.project(p)[:2] - self.xy) * self.pitch

    def halfspaces(self, tolerance):
        if not 0 <= tolerance < np.inf:
            raise ValueError("Check tolerance")
        c = self.lens
        rows = []
        rhs = []
        for sign in (-1.0, 1.0):
            hi = (self.xy - c.center) * sign + tolerance / self.pitch
            N = (
                c.R[:2] * np.array([[1.0], [-1.0]]) * sign * c.focal
                + hi[:, None] * c.inverse * c.R[2]
            )
            rows.append(N)
            rhs.append(hi + N @ c.origin)
        return np.vstack(rows), np.concatenate(rhs)


def errors(tracks, p):
    return {k: e.error(p) for k, e in tracks.items()}


class Bundle:
    def __init__(self, tracks, start, *, radius=60.0):
        if (
            len(tracks) < 2
            or np.shape(start) != (3,)
            or not np.isfinite(start).all()
            or not 0.0 < radius < np.inf
        ):
            raise ValueError("Need several cameras and a finite search box")
        self.tracks = dict(tracks)
        self.start = np.asarray(start, dtype=float)
        self.radius = float(radius)
        for t in self.tracks.values():
            c = t.lens
            furthest = (self.start - c.origin) @ c.R[2] + np.abs(c.R[2]).sum() * radius
            if furthest * c.inverse >= 0.9999:
                raise ValueError("Box crosses the focal plane")

    def feasible(self, tolerance):
        rows, rhs = zip(*(t.halfspaces(tolerance) for t in self.tracks.values()))
        A = np.vstack(rows)
        b = np.concatenate(rhs) - A @ self.start
        res = linprog(
            np.zeros(3),
            A_ub=A,
            b_ub=b,
            bounds=(-self.radius, self.radius),
            method="highs",
        )
        if res.status == 2:
            return None
        if not res.success:
            raise RuntimeError(res.message)
        return self.start + res.x

    def residual(self, x):
        return np.stack(list(errors(self.tracks, x).values()))

    def fit(self):
        res = least_squares(
            lambda x: self.residual(x).ravel(),
            self.start,
            bounds=(self.start - self.radius, self.start + self.radius),
            ftol=1.0e-11,
            gtol=1.0e-11,
        )
        if not res.success:
            raise ValueError("Reprojection solve failed")
        return res.x

    def diagnose(self, *, precision=0.001, omit=True):
        if not 1.0e-6 <= precision <= 1.0:
            raise ValueError("Check numerical tolerance")
        fit = self.fit()
        before = self.residual(self.start)
        after = self.residual(fit)
        lo = 0.0
        hi = float(np.max(abs(after)))
        witness = fit
        while hi - lo > precision:
            mid = 0.5 * (lo + hi)
            ans = self.feasible(mid)
            if ans is None:
                lo = mid
            else:
                hi = mid
                witness = ans
        at = self.residual(witness)
        if np.max(abs(at)) > hi + 2.0e-6:
            raise RuntimeError("Feasibility mismatch")
        J = np.vstack(
            [t.lens.differential(fit[None])[0] * t.pitch for t in self.tracks.values()]
        )
        singular = np.linalg.svd(J, compute_uv=False)
        out = dict(
            prior=self.start.tolist(),
            radius=self.radius,
            rms_fit=fit.tolist(),
            witness=witness.tolist(),
            interval=[lo, hi],
            singular=singular.tolist(),
            views={},
        )
        for i, k in enumerate(self.tracks):
            entry = dict(
                before=before[i].tolist(),
                after=after[i].tolist(),
                balanced=at[i].tolist(),
            )
            if omit and len(self.tracks) >= 3:
                subset = {name: t for name, t in self.tracks.items() if name != k}
                other = Bundle(subset, self.start, radius=self.radius).diagnose(
                    precision=precision, omit=False
                )
                entry["without"] = dict(
                    interval=other["interval"], singular=other["singular"]
                )
                if other["singular"][-1] > 0.01:
                    entry["without"]["predicted_error"] = (
                        self.tracks[k].error(np.array(other["rms_fit"])).tolist()
                    )
            out["views"][k] = entry
        return out
