"""Intervention residuals for simultaneous motion on a single, indexed skin."""

import numpy as np
from .kinetics import length, area, percentile


def local(p, rest_pivot, pivot, R):
    """Undo a rigid parent transport, never an alignment fitted to the skin."""
    p, a, b, r = [np.asarray(x, float) for x in (p, rest_pivot, pivot, R)]
    if (
        p.ndim != 2
        or p.shape[1] != 3
        or a.shape != (3,)
        or b.shape != (3,)
        or r.shape != (3, 3)
        or not np.isfinite(p + a + b).all()
        or not np.allclose(r @ r.T, np.eye(3), atol=2.0e-5)
        or np.linalg.det(r) <= 0
    ):
        raise ValueError("Check rigid transport")
    return (p - b) @ r + a


class Interaction:
    """Compare four states. Retain magnitude, direction and the worst location
    in every region. Interaction can be a deliberate pose-space corrective.
    It is not necessarily a failure or evidence of any muscle's activation.
    """

    def __init__(self, rest, tri, regions):
        p = np.asarray(rest, float)
        t = np.asarray(tri)
        n = len(p)
        if (
            p.shape != (n, 3)
            or t.ndim != 2
            or t.shape[1] != 3
            or not len(t)
            or t.dtype.kind not in "ui"
            or t.min() < 0
            or t.max() >= n
            or not np.isfinite(p).all()
            or len(regions) != n
        ):
            raise ValueError("Check correspondence")
        weight = np.bincount(
            t.ravel(), weights=(area(p, t) / 3.0).repeat(3), minlength=n
        )
        self.rest = p
        self.zones = {}
        z = np.asarray(regions)
        for k in np.unique(z):
            ix = np.flatnonzero((z == k) & (weight > 0))
            if len(ix):
                self.zones[str(k)] = (ix, weight[ix])

    def measure(self, primary, secondary, both):
        a, b, c = (np.asarray(x, float) for x in (primary, secondary, both))
        if not (
            a.shape == b.shape == c.shape == self.rest.shape
            and np.isfinite(a + b + c).all()
        ):
            raise ValueError("Check paired poses")
        source = a - self.rest
        actual = c - b
        effect = actual - source
        # The primary motion can travel unchanged through secondary
        # motion, even while the shape at rest moves considerably.
        incident = length(source)
        received = length(actual)
        error = length(effect)
        bias = length(b - self.rest)
        summary = {}
        for name, (ix, w) in self.zones.items():
            w = w / w.sum()
            u = incident[ix]
            v = received[ix]
            e = error[ix]
            dot = float(w @ np.sum(source[ix] * actual[ix], axis=1))
            mean_u = float(w @ (u * u))
            mean_v = float(w @ (v * v))
            j = e.argmax()
            summary[name] = dict(
                source=float(np.sqrt(mean_u)),
                response=float(np.sqrt(mean_v)),
                gain=dot / mean_u if mean_u > 0.03**2 else None,
                cosine=(
                    dot / np.sqrt(mean_u * mean_v)
                    if min(mean_u, mean_v) > 0.03**2
                    else None
                ),
                peak=float(e[j]),
                node=int(ix[j]),
                p95=percentile(e, w, 0.95),
                secondary=percentile(bias[ix], w, 0.95),
                rms=float(np.sqrt(w @ (e * e))),
                affected=float(w @ (e > 0.1)),
            )
        return summary, effect
