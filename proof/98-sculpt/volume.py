"""Measure how much of a generated volume is useful on the connected rig."""

import argparse, time
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from scipy import sparse
from scipy.sparse.linalg import spsolve
from target import HOME, write
from prior import generated
from bind import load
from relief import preview, metrics, integrate, instrument, confidence
from harness.surface import dot, adjacency, body_quads, surface_spacing, unpinch, stats
from base import unit, ramp, normals, catmull


def align(v, f, ref, q):
    """Point to plane, one similarity. Retain the independent depth and proportions."""
    from studio import surface_normals

    centre = (ref.max(0) + ref.min(0)) / 2.0
    size = np.ptp(ref[:, 1]) / np.ptp(v[:, 1])
    loc = centre - 0.5 * (v.max(0) + v.min(0)) * size
    R = np.eye(3)
    sn = surface_normals(v, f)
    index = cKDTree(v)
    stencil, sub = catmull(len(ref), q)
    pts = stencil @ ref
    a, b, D = adjacency(sub, len(pts))
    N = normals(pts, sub)
    w = surface_spacing(D, pts)
    history = []
    for i in range(21):
        # Invert the small transform instead of rebuilding a large tree.
        dist, ids = index.query((pts - loc) @ R / size)
        p = v[ids] @ R.T * size + loc
        n = unit(N + 0.5 * (sn[ids] @ R.T))
        gap = dot(n, pts - p)
        radius = max(0.009, 0.042 - 0.003 * i)
        trust = w * ramp(0.10, 0.68, dot(n, N)) / (1.0 + (dist * size / radius) ** 2)
        A = np.column_stack([n, np.cross(p - centre, n), dot(p - centre, n)])
        lhs = A.T * trust
        reg = np.diag([1.0e-4] * 3 + [0.001] * 3 + [0.05])
        delta = np.linalg.solve(lhs @ A + reg, lhs @ gap)
        dR = Rotation.from_rotvec(delta[3:6]).as_matrix()
        loc = centre + (loc - centre) @ dR.T * (1 + delta[6]) + delta[:3]
        size *= 1 + delta[6]
        R = dR @ R
        history.append(round(float(np.average(abs(gap) * 1000, weights=w)), 3))
    return (
        v @ R.T * size + loc,
        sn @ R.T,
        dict(scale=size, offset=loc.tolist(), rotation=R.tolist(), mean_mm=history),
    )


def support(v, q, solid, sn, free):
    """Measure a signed normal offset from compatible nearby samples.

    Suppress the gap at a finger or armpit by rejecting tangential contacts.
    The noisy raw voxel facets never appear on the master.
    """
    n = normals(v, q)
    dist, ids = cKDTree(solid).query(v, k=32)
    along = dot(solid[ids] - v[:, None], n[:, None])
    tangent = np.maximum(dist**2 - along**2, 0.0) ** 0.5
    ok = ramp(0.15, 0.83, dot(sn[ids], n[:, None])) * ramp(0.010, 0.003, tangent)
    total = ok.sum(1)
    gap = (along * ok).sum(1) / np.maximum(total, 1.0e-6)
    sigma = np.sqrt(
        (ok * (along - gap[:, None]) ** 2).sum(1) / np.maximum(total, 1.0e-6)
    )
    confidence = (
        ramp(2, 12, total)
        * ramp(0.006, 0.0025, sigma)
        * ramp(0.030, 0.008, abs(gap))
        * free
    )
    a, b, D = adjacency(q, len(v))
    area = surface_spacing(D, v)
    l = 0.017
    anchor = confidence * area / l**2
    M = D.T @ D + sparse.diags(anchor + 0.014)
    broad = spsolve(M.tocsc(), anchor * gap)
    return broad, confidence, area


def run(size):
    start = time.monotonic()
    out = HOME / "solid" / ("body" + str(size))
    fit, x = load()
    s = fit.space
    sensors = instrument(fit, x)
    v = unpinch(fit.stance(x))
    q = body_quads()
    free = confidence(v, s.skin, s.bones)
    raw, f = generated("body", size)
    model, sn, info = align(raw, f, v, q)
    print("ICP", info["mean_mm"], flush=True)
    info["raw"] = metrics(model, f, sensors)
    hint, w, area = support(v, q, model, sn, free)
    info["area"] = float((w * area).sum() / area.sum())
    print("signed gap", stats(hint * 1000), "weighted area", info["area"])
    info["projection"] = metrics(v + hint[:, None] * normals(v, q), q, sensors)
    np.savez(out / "aligned.npz", v=model, f=f, hint=hint, w=w, area=area)
    for name, gain in [("guarded", 0.24), ("strong", 1.3)]:
        hybrid, log = integrate(
            v,
            q,
            free,
            sensors,
            6,
            dict(range_gain=0.28),
            prior=(hint, w * area * gain / (0.028**2)),
        )
        info[name] = metrics(hybrid, q, sensors)
        np.savez(out / (name + ".npz"), v=hybrid, q=q, free=free)
        preview(hybrid, q, out / (name + ".jpg"))
    info["seconds"] = round(time.monotonic() - start, 2)
    write(out / "result.json", info)
    print(info["seconds"], "s")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--size", type=int, default=512, choices=(512, 1024))
    run(cli.parse_args().size)
