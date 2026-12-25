"""Decompose a measured change across interacting control families."""

from math import comb
import numpy as np


def blocks(weights, groups):
    """Enumerate all subsets in bit order, rejecting ambiguous assignments."""
    if not groups or len(groups) > 10 or any(not k for k in groups):
        raise ValueError("Check group count")
    result = [{} for _ in range(1 << len(groups))]
    for k, v in weights.items():
        if not np.isfinite(v):
            raise ValueError("Bad weight")
        if v == 0:
            continue
        hits = [
            i for i, prefixes in enumerate(groups.values()) if k.startswith(prefixes)
        ]
        if len(hits) != 1:
            raise ValueError(("Control needs exactly one group", k))
        for mask, row in enumerate(result):
            if mask & (1 << hits[0]):
                row[k] = float(v)
    return result


def attribute(samples):
    """Average a family's marginal effect over all activation orders.

    For each group, all subsets of the same size have equal probability of
    preceding it. Compute only on shared finite measurements.
    """
    x = np.asarray(samples, dtype=float)
    if (
        x.ndim < 1
        or not 2 <= len(x) <= 1024
        or len(x) & (len(x) - 1)
        or not x.size
        or not np.isfinite(x).all()
    ):
        raise ValueError("Need one finite reading per control subset")
    n = len(x).bit_length() - 1
    out = np.zeros((n,) + x.shape[1:], dtype=float)
    for i in range(n):
        flag = 1 << i
        for j in range(len(x)):
            if not j & flag:
                out[i] += (x[j | flag] - x[j]) / (n * comb(n - 1, j.bit_count()))
    if not np.allclose(out.sum(axis=0), x[-1] - x[0], rtol=1.0e-10, atol=1.0e-9):
        raise ValueError("Incomplete attribution")
    return out


def describe(samples, reference, units):
    a = np.asarray(samples, float)
    b = np.asarray(reference, float)
    if (
        a.ndim != 2
        or b.shape != (2, a.shape[1])
        or not np.isfinite(units)
        or units <= 0
        or not np.isfinite(b).all()
    ):
        raise ValueError("Mismatched paired measurements")
    terms = attribute(a) * units
    observed = (b[1] - b[0]) * units
    residual = (a - b[1]) * units
    target = terms.sum(0) - observed

    def rms(x):
        return float(np.sqrt(np.mean(np.square(x))))

    return dict(
        n=len(observed),
        observed=float(observed.mean()),
        motion=float(terms.sum(0).mean()),
        contributions=terms.mean(1).tolist(),
        magnitude=np.sqrt(np.mean(terms**2, 1)).tolist(),
        excursion_error=rms(target),
        pose_error=rms(residual[-1]),
        rest_error=rms((a[0] - b[0]) * units),
        residual=float(residual[-1].mean()),
        omitted=[rms(residual[-1 - (1 << i)]) for i in range(len(terms))],
    )
