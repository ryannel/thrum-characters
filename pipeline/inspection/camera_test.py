"""Camera sensitivity from image tracks alone.

Translation, rotation, scale and free points have a gauge. Fix the first
orientation and its projected scale. The calling experiment supplies a
plausible focal length, nominal bearings and reference pixels for an origin.
Vary those assumptions. These optimizations are conditional witnesses, not
physical camera measurements.
"""

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from harness.stage import Lens
from inspection.ray_consistency import Bundle, Track
from inspection.view_conflict import summary


class CameraTest:
    """Raw pixel tracks linked by feature name and view. Distances are arbitrary."""

    def __init__(self, shapes, bearings, center, scale, focal):
        self.keys = tuple(shapes)
        self.shapes = {k: np.asarray(v, float) for k, v in shapes.items()}
        if (
            len(self.keys) < 3
            or set(self.keys) != set(bearings)
            or set(center) != set(self.keys)
        ):
            raise ValueError("Check camera set")
        self.base = np.array(
            [[*np.deg2rad(bearings[k]), scale, *center[k]] for k in self.keys], float
        )
        self.focal = float(focal)
        if (
            self.base.shape != (len(shapes), 6)
            or not np.isfinite(self.base).all()
            or not 0.1 < scale < 100
            or not 100 < self.focal < 1.0e9
            or any(
                v.shape != (2,) or not np.isfinite(v).all() or v.min() < 64
                for v in self.shapes.values()
            )
        ):
            raise ValueError("Check camera seed")
        if np.ptp(self.base[:, 0]) < 0.25:
            raise ValueError("Need distinct turn angles")
        self.scale = scale
        self.n = len(self.keys) * 6 - 4

    def lenses(self, c):
        if (
            c.shape != self.base.shape
            or not np.isfinite(c).all()
            or np.any(c[:, 3] <= 0)
        ):
            raise ValueError("Check camera values")
        rotations = Rotation.from_euler("YXZ", c[:, :3]).as_matrix()
        output = {}
        for i, k in enumerate(self.keys):
            midpoint = (self.shapes[k] - 1.0) * 0.5
            rate = c[i, 3]
            shift = (midpoint - c[i, 4:]) * [1, -1] / rate
            output[k] = Lens(
                self.shapes[k],
                rotations[i],
                np.r_[shift, 0.0] @ rotations[i],
                rate,
                midpoint,
                rate / self.focal,
            )
        return output

    def cameras(self, x):
        p = self.base.copy()
        p.reshape(-1)[4:] = x[: self.n]
        return self.lenses(p)

    def geometry(self, measurements):
        if set(measurements) != set(self.keys):
            raise ValueError("Check coverage")
        ids = tuple(sorted(set(t for m in measurements.values() for t in m)))
        if not ids:
            raise ValueError("Need tracks")
        obs = np.zeros((len(self.keys), len(ids), 2))
        valid = np.zeros(obs.shape[:2], bool)
        for i, k in enumerate(self.keys):
            for j, name in enumerate(ids):
                if name in measurements[k]:
                    xy = measurements[k][name]
                    if (
                        np.shape(xy) != (2,)
                        or not np.isfinite(xy).all()
                        or np.any(np.asarray(xy) < 0)
                        or np.any(np.asarray(xy) >= self.shapes[k])
                    ):
                        raise ValueError("Check available pixel")
                    obs[i, j] = xy
                    valid[i, j] = True
        if np.min(valid.sum(0)) < 2:
            raise ValueError("Each track needs a baseline")
        return ids, valid, obs

    def initial(self, observations, valid, cam):
        points = []
        for j in range(len(observations[0])):
            tracks = {
                k: Track(cam[k], observations[i, j], 1.0)
                for i, k in enumerate(self.keys)
                if valid[i, j]
            }
            b = Bundle(tracks, np.zeros(3), radius=160.0)
            points.append(b.fit())
        return np.asarray(points)

    def score(self, measurements, cam):
        ids, mask, obs = self.geometry(measurements)
        v = self.initial(obs, mask, cam)
        r = np.array([cam[k].project(v)[:, :2] for k in self.keys]) - obs
        return dict(
            total=summary(list(r[mask])),
            by_point={
                name: summary(list(r[mask[:, j], j])) for j, name in enumerate(ids)
            },
            by_view={k: summary(list(r[i, mask[i]])) for i, k in enumerate(self.keys)},
        )

    def calibrate(self, measurements, weights=None, regularity=2.0, threshold=6.0):
        """Refit tracks and cameras. Use separate measurements to call score."""
        ids, valid, obs = self.geometry(measurements)
        if (
            len(ids) < 8
            or min(valid.sum(1)) < 6
            or not 0 < regularity <= 100
            or not 0.1 <= threshold <= 100
        ):
            raise ValueError("Sparse calibration or invalid weights")
        if weights is None:
            weights = {}
        if set(weights) - set(ids) or any(not 0 < x <= 20 for x in weights.values()):
            raise ValueError("Check point weights")
        for i, yes in enumerate(valid):
            x = obs[i, yes]
            if np.linalg.svd(x - x.mean(0), compute_uv=False)[-1] < 5:
                raise ValueError("Degenerate image anchors")
        p = self.initial(obs, valid, self.lenses(self.base))
        n = self.n
        m = 2 * int(valid.sum())
        w = np.tile([weights.get(j, 1.0) for j in ids], (len(self.keys), 1))[valid]
        init = np.r_[self.base.ravel()[4:], p.ravel()]
        prior = np.tile(
            np.r_[np.deg2rad([12.0, 8.0, 3.0]), 0.6, 25, 25], len(self.keys)
        )[4:]
        gain = regularity * 5 / prior

        def fun(x):
            c = self.cameras(x)
            v = x[n:].reshape(-1, 3)
            res = np.array([c[k].project(v)[:, :2] for k in self.keys]) - obs
            return np.r_[(res[valid] * w[:, None]).ravel(), (x[:n] - init[:n]) * gain]

        def jac(x):
            c = self.cameras(x)
            v = x[n:].reshape(-1, 3)
            D = np.zeros((m + n, len(x)))
            i0 = 0
            for i, k in enumerate(self.keys):
                a = c[k]
                ix = np.flatnonzero(valid[i])
                cut = np.arange(i0, i0 + 2 * len(ix))
                cols = n + 3 * ix[:, None] + np.arange(3)
                D[cut[:, None], np.repeat(cols, 2, axis=0)] = a.differential(
                    v[ix]
                ).reshape(-1, 3)
                ref = a.project(v[ix])[:, :2]
                for j in range(max(6 * i - 4, 0), 6 * i + 2):
                    delta = 1.0e-6
                    new = x.copy()
                    new[j] += delta
                    q = self.cameras(new)[k].project(v[ix])[:, :2]
                    D[cut, j] = ((q - ref) / delta).ravel()
                i0 += len(cut)
            D[:m] *= np.repeat(w, 2)[:, None]
            D[m:, :n] = np.diag(gain)
            return D

        span = np.tile(
            np.r_[np.deg2rad([35, 28, 12]), self.scale * 0.33, 85, 85], len(self.keys)
        )[4:]
        limit = np.r_[span, np.full(p.size, 120.0)]
        val = least_squares(
            fun,
            init,
            jac=jac,
            bounds=(init - limit, init + limit),
            loss="soft_l1",
            f_scale=threshold,
            x_scale="jac",
            ftol=1.0e-7,
            max_nfev=120,
        )
        if not val.success:
            raise RuntimeError("Bundle did not converge")
        c = self.cameras(val.x)
        point = val.x[n:].reshape(-1, 3)
        if any(
            np.max((point - g.origin) @ g.R[2]) * g.inverse >= 0.95 for g in c.values()
        ):
            raise ValueError("Focal plane")
        vector = self.base.copy()
        vector.ravel()[4:] = val.x[:n]
        vector[:, :3] = np.degrees(vector[:, :3])
        return c, dict(
            evaluations=int(val.nfev),
            cost=float(val.cost),
            bounds=int((val.active_mask != 0).sum()),
            views={k: v.tolist() for k, v in zip(self.keys, vector, strict=True)},
        )
