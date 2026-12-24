"""Separate coherent image displacement from individual feature disagreement.

This is a falsification test. Fit free spatial points and then ask if errors
on OTHER points predict the residual at a withheld feature. A shared residual
can come from camera calibration, a moved part, or a biased detector. Never
install these offsets on an asset or use them to score the production fit.
"""

import numpy as np
from scipy.optimize import least_squares
from inspection.ray_consistency import Bundle, Track


def summary(residuals):
    if not residuals:
        return dict(n=0)
    d = np.linalg.norm(np.asarray(residuals), axis=1)
    return dict(
        n=len(d),
        rms=float(np.mean(d * d) ** 0.5),
        median=float(np.median(d)),
        p95=float(np.percentile(d, 95)),
        max=float(d.max()),
    )


class Constellation:
    """Locations and lens observations in native pixels with arbitrary baselines."""

    def __init__(self, lenses, measurements, start, radius=70.0):
        if not measurements or set(measurements) - set(lenses):
            raise ValueError("Check exposure names")
        self.start = np.asarray(start, float)
        self.radius = float(radius)
        self.views = tuple(measurements)
        self.cam = {k: lenses[k] for k in self.views}
        self.by_point = {}
        if not all(isinstance(k, str) and k for k in self.views):
            raise ValueError("Expected named views")
        for k, m in measurements.items():
            if not m:
                raise ValueError("Empty view")
            for j, xy in m.items():
                if not isinstance(j, str) or not j:
                    raise ValueError("Expected named points")
                self.by_point.setdefault(j, {})[k] = np.asarray(xy, float).copy()
        self.ids = tuple(sorted(self.by_point))
        for j in self.ids:
            if len(self.by_point[j]) < 2:
                raise ValueError("Need at least two observations per point")
            self.bundle(j)

    def bundle(self, j, offset=None, omit=None):
        t = {
            k: Track(self.cam[k], xy if offset is None else xy + offset[k], 1.0)
            for k, xy in self.by_point[j].items()
            if k != omit
        }
        return Bundle(t, self.start, radius=self.radius)

    def position(self, j, offset=None, omit=None):
        b = self.bundle(j, offset, omit)
        p = b.fit()
        J = np.vstack([self.cam[k].differential(p[None])[0] for k in b.tracks])
        s = np.linalg.svd(J, compute_uv=False)
        valid = bool(
            s[-1] > s[0] * 0.025
            and np.max(np.abs(p - self.start)) < 0.999 * self.radius
        )
        return p, valid

    def coherent(self, exclude=None, penalty=0.20):
        # The nuisance parameters are only a *test* of whether a shared
        # translation could explain the residuals. The small ridge selects
        # one of the nearly indistinguishable global gauges.
        if not 0.01 <= penalty <= 10:
            raise ValueError("Use a positive penalty")
        ids = [j for j in self.ids if j != exclude]
        n, m = len(ids), len(self.views)
        if n < 2:
            raise ValueError("Insufficient anchors")
        sel = np.array([[k in self.by_point[j] for j in ids] for k in self.views])
        if np.any(sel.sum(1) < 2):
            return None
        y = np.array(
            [[self.by_point[j].get(k, [0.0, 0.0]) for j in ids] for k in self.views]
        )
        coords = np.array([self.bundle(j).fit() for j in ids])
        offset_size = m * 2
        start = np.r_[np.zeros(offset_size), coords.ravel()]
        size = 2 * int(np.sum(sel))

        def unpack(x):
            return x[:offset_size].reshape(-1, 2), x[offset_size:].reshape(-1, 3)

        def fun(x):
            off, v = unpack(x)
            proj = np.array([self.cam[k].project(v)[:, :2] for k in self.views])
            return np.r_[
                (proj - off[:, None, :] - y)[sel].ravel(), penalty * off.ravel()
            ]

        def jac(x):
            _, v = unpack(x)
            op = np.zeros((size + offset_size, len(x)))
            i0 = 0
            for i, k in enumerate(self.views):
                idx = np.flatnonzero(sel[i])
                rows = np.arange(i0, i0 + 2 * len(idx))
                op[rows, i * 2 + rows % 2] = -1.0
                cols = offset_size + 3 * idx[:, None] + np.arange(3)
                op[rows[:, None], np.repeat(cols, 2, axis=0)] = (
                    self.cam[k].differential(v[idx]).reshape(-1, 3)
                )
                i0 += len(rows)
            op[size:, :offset_size] = penalty * np.eye(offset_size)
            return op

        center = np.r_[np.zeros(offset_size), np.tile(self.start, n)]
        bounds = np.r_[np.full(offset_size, np.inf), np.full(3 * n, self.radius)]
        res = least_squares(
            fun,
            start,
            bounds=(center - bounds, center + bounds),
            jac=jac,
            x_scale="jac",
        )
        if not res.success:
            raise RuntimeError("Shared-error test did not converge")
        off, p = unpack(res.x)
        if np.max(abs(p - self.start)) > 0.999 * self.radius:
            return None
        return dict(zip(self.views, off, strict=True))

    def test(self, penalty=0.20, floors=True):
        """Withhold every observation of the tested feature from offset learning.

        Also triangulate it from the *other* views before predicting the omitted
        image coordinate. Two-view features have no such prediction. A free-point
        residual and a withheld-image error must never be treated as equivalent.
        """
        measures = (
            "fixed",
            "coherent",
            "excluded_point",
            "predicted",
            "predicted_adjusted",
        )
        group = {k: [] for k in measures}
        fixed_paired = []
        fitted = self.coherent(penalty=penalty)
        report = {}
        for j in self.ids:
            b = self.bundle(j)
            off = self.coherent(j, penalty=penalty)
            t = self.by_point[j]
            rows = {k: {} for k in t}
            a, ok = self.position(j)
            entry = dict(views=rows, observable=ok, point=a.tolist())
            report[j] = entry
            if floors:
                entry["floor_px"] = b.diagnose(omit=False, precision=0.01)["interval"]
            if not ok:
                continue
            for label, offset in [
                ("fixed", None),
                ("coherent", fitted),
                ("excluded_point", off),
            ]:
                if label != "fixed" and offset is None:
                    continue
                p, valid = self.position(j, offset)
                if not valid:
                    continue
                for k, xy in t.items():
                    e = self.cam[k].project(p)[:2] - xy
                    if offset is not None:
                        e = e - offset[k]
                    rows[k][label] = e.tolist()
                    group[label].append(e)
                    if label == "excluded_point":
                        fixed_paired.append(rows[k]["fixed"])
            if len(t) < 3 or off is None:
                continue
            for k, xy in t.items():
                p, ok1 = self.position(j, omit=k)
                alt, ok2 = self.position(j, off, omit=k)
                if ok1 and ok2:
                    before = self.cam[k].project(p)[:2] - xy
                    after = self.cam[k].project(alt)[:2] - xy - off[k]
                    for label, x in [
                        ("predicted", before),
                        ("predicted_adjusted", after),
                    ]:
                        group[label].append(x)
                        rows[k][label] = x.tolist()
        return dict(
            units="px",
            penalty=penalty,
            points=report,
            means={k: summary(v) for k, v in group.items()},
            fixed_paired=summary(fixed_paired),
            shared=(
                None if fitted is None else {k: x.tolist() for k, x in fitted.items()}
            ),
        )
