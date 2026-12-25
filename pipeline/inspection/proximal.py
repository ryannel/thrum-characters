"""Interdental diagnostics in material coordinates and in a registered image.

A separating plane certifies nonintersection of two crowns. It says little
about the length of their facing surfaces or the light between them.
"""

from dataclasses import dataclass
import numpy as np


def norm(v):
    r = np.linalg.norm(v)
    if not np.isfinite(r) or r < 1e-8:
        raise ValueError("Degenerate direction")
    return v / r


def span(used, step):
    if used.ndim != 1 or used.dtype != bool or not 0 < step <= 1:
        raise ValueError("Check row support")
    d = np.diff(np.r_[False, used, False].astype(int))
    return float((np.flatnonzero(d < 0) - np.flatnonzero(d > 0)).max(initial=0) * step)


@dataclass(frozen=True)
class Facing:
    # First axis points labially, second from incisal edge toward gum,
    # third from the first to the second adjacent upper crown.
    axes: np.ndarray
    origin: np.ndarray
    clearance: float

    @classmethod
    def locate(cls, first, second, normal, up=(0, 1, 0)):
        a, b, n, v = [np.asarray(z, float) for z in (first, second, normal, up)]
        if (
            any(
                z.ndim != 2 or len(z) < 3 or z.shape[1] != 3 or not np.isfinite(z).all()
                for z in (a, b)
            )
            or n.shape != (3,)
            or v.shape != (3,)
        ):
            raise ValueError("Check crown geometry")
        n = norm(n)
        x = norm(np.cross(n, norm(v)))
        y = np.cross(x, n)
        axes = np.column_stack([x, y, n])
        high = max(a @ n)
        low = min(b @ n)
        if high > low + 1.0e-7:
            raise ValueError("Plane does not separate crowns")
        local = np.array(
            [
                min(max(a @ x), max(b @ x)),
                max(min(a @ y), min(b @ y)),
                0.5 * (high + low),
            ]
        )
        return cls(axes, axes @ local, float(low - high))

    def local(self, p):
        return (p - self.origin) @ self.axes

    def scan(self, p, t1, t2, *, step=0.05, phase=(0.0, 0.0)):
        # Cast matched opposite orthographic rays with signed origins
        # on the midplane. Raster uses maximal Z on pixel centres.
        from raster import raster

        p = np.asarray(p, float)
        if (
            p.ndim != 2
            or p.shape[1] != 3
            or not np.isfinite(p).all()
            or np.shape(phase) != (2,)
            or not np.all(np.abs(phase) <= 0.5)
            or not 0.01 <= step <= 0.25
        ):
            raise ValueError("Check sampling")
        q = self.local(p)
        spans = []
        for t in (t1, t2):
            if (
                t.ndim != 2
                or t.shape[1] != 3
                or not t.size
                or t.dtype.kind not in "ui"
                or t.min() < 0
                or t.max() >= len(q)
            ):
                raise ValueError("Check triangles")
            spans.append(q[np.unique(t), :2])
        lo = np.maximum(*[a.min(0) for a in spans])
        hi = np.minimum(*[a.max(0) for a in spans])
        if (hi <= lo).any() or ((hi - lo) / step > 2048).any():
            raise ValueError("No common crown window or too many rays")
        ref = (np.floor(lo / step) - 1 + np.asarray(phase)) * step
        w, h = np.ceil((hi - ref) / step).astype(int) + 2
        q[:, :2] = (q[:, :2] - ref) / step
        r = raster(q, t1, w, h)
        s = raster(q * [1, 1, -1], t2, w, h)
        use = (r[0] >= 0) & (s[0] >= 0)
        if not np.any(use):
            raise ValueError("No common rays")
        gaps = np.where(use, -r[2] - s[2], np.inf)
        if gaps.min() < self.clearance - 1e-4:
            raise ValueError("Inconsistent clearance")
        return Scan(gaps, step, ref, r[:2], s[:2])


@dataclass(frozen=True)
class Scan:
    gaps: np.ndarray
    step: float
    origin: np.ndarray
    first: tuple
    second: tuple

    def points(self, y, x):
        return self.origin + np.column_stack([x, y]) * self.step

    def summary(self, limits=(0.10, 0.20, 0.40)):
        q = self.gaps
        y, x = np.unravel_index(np.argmin(q), q.shape)
        item = dict(
            nearest=float(q[y, x]), location=self.points([y], [x])[0].tolist(), bands={}
        )
        for limit in limits:
            a = q <= limit
            item["bands"][f"{limit:.3f}"] = dict(
                height=span(a.any(1), self.step), area=float(a.sum() * self.step**2)
            )
        return item


def interval(ids, a, b):
    """Samples strictly between two unambiguous consecutive visible runs.

    Excluded if either is missing on that row, if one is split, if the
    order is reversed or if a third crown appears between them.
    """
    if (
        ids.ndim != 2
        or ids.dtype.kind not in "iu"
        or not ids.size
        or a == b
        or not a
        or not b
    ):
        raise ValueError("Check identities")

    def extent(label):
        m = ids == label
        start = m.argmax(1)
        end = ids.shape[1] - m[:, ::-1].argmax(1)
        n = m.sum(1)
        return start, end, (n > 0) & (n == end - start)

    _, start, u = extent(a)
    stop, _, v = extent(b)
    ok = u & v & (start <= stop)
    x = np.arange(ids.shape[1])[None, :]
    gap = (x >= start[:, None]) & (x < stop[:, None])
    ok &= ~np.any(gap & (ids != 0), axis=1)
    return gap & ok[:, None], ok


def projected(ids, parts, a, b, positive, excluded, step):
    if (
        any(z.shape != ids.shape for z in (parts, positive, excluded))
        or positive.dtype != bool
        or excluded.dtype != bool
        or np.any(positive & excluded)
        or not 0 < step <= 1
    ):
        raise ValueError("Check projected evidence")
    gap, support = interval(ids, a, b)
    width = gap.sum(1) * step
    area = step**2
    labels, count = np.unique(parts[gap], return_counts=True)
    stats = dict(
        rows=int(support.sum()),
        area=float(area * gap.sum()),
        positive=float(area * (positive & gap).sum()),
        excluded=float(area * (excluded & gap).sum()),
        part_area={str(i): float(n * area) for i, n in zip(labels, count, strict=True)},
    )
    if support.any():
        stats.update(
            median=float(np.median(width[support])),
            p90=float(np.quantile(width[support], 0.9)),
            joined_height=span(support & (width == 0), step),
        )
    return gap, support, stats
