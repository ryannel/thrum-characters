"""Directional freedom left by retained cameras, in the common rest frame."""

from scipy import sparse
import numpy as np
from raster import raster
from harness.view_lock import damage, update, backtrack
from harness.dental_surface import energy, Protected
from scipy.sparse.linalg import splu


def projectors(size, locks):
    P = np.broadcast_to(np.eye(3), (size, 3, 3)).copy()
    active = np.zeros(size, dtype=bool)
    for indices, axes in locks:
        if (
            np.any(indices >= size)
            or np.any(indices < 0)
            or not np.isfinite(axes).all()
            or axes.shape != (len(indices), 3)
        ):
            raise ValueError("Check rays")
        norms = np.linalg.norm(axes, axis=1)
        if np.any(norms < 1.0e-9):
            raise ValueError("Missing depth direction")
        q = axes / norms[:, None]
        first = ~active[indices]
        old = P[indices]
        ok = np.linalg.norm(old @ q[:, :, None] - q[:, :, None], axis=(1, 2)) < 1.0e-7
        P[indices[first]] = np.einsum("ni,nj->nij", q[first], q[first])
        P[indices[~ok]] = 0.0
        active[indices] = True
    return P


def rays(view, d, mode):
    a = view.arch
    p = view.geometry(d)
    s = view.shot
    c = s.camera
    if mode == "all":
        index = np.arange(len(p))
    else:
        hit, _, z = raster(s.plane.clip(c.project(p)), a.tri, *s.plane.size)
        visible = (hit >= 0) & (z > view.front)
        if mode == "edge":
            slots = np.where(visible, a.slots[hit], 0)
            edge = np.zeros_like(visible)
            for dim in [0, 1]:
                for sign in [-1, 1]:
                    edge |= slots != np.roll(slots, sign, axis=dim)
            visible &= edge
        elif mode != "seen":
            raise ValueError("Check ray policy")
        index = np.unique(a.tri[hit[visible]])
    J = c.differential(p[index])
    q = np.cross(J[:, 0], J[:, 1])
    q[a.moving[index]] = q[a.moving[index]] @ view.rot.T
    return index, q


def operator(P):
    n = len(P)
    return sparse.bsr_matrix(
        (P, np.arange(n), np.arange(n + 1)), shape=(3 * n, 3 * n)
    ).tocsr()


def silhouette(view, d):
    a = view.arch
    s = view.shot
    v = view.geometry(d)
    hit, _, z = raster(s.plane.clip(s.camera.project(v)), a.tri, *s.plane.size)
    vis = np.where((hit >= 0) & (z > view.front), a.slots[hit], 0)
    return hit, vis


def affected(view, x, d, bad):
    a = view.arch
    h0, v0 = silhouette(view, x)
    h1, v1 = silhouette(view, d)
    loc = np.zeros(v0.shape, bool)
    for k in bad:
        i, t = view.observed[k.rsplit("/", 1)[1]]

        def region(v):
            if i == 100:
                return v != 0
            if i == 105:
                return (v != 0) & (v < 10)
            if i == 106:
                return v > 10
            return v == i

        loc |= (region(v0) == t) & (region(v1) != t)
    faces = np.union1d(h0[loc], h1[loc])
    return np.unique(a.tri[faces[faces >= 0]])


def local_search(
    proposal,
    x,
    arch,
    view,
    fixed,
    protected,
    guard,
    states,
    limit,
    D,
    *,
    cycles=5,
    radius=4.2,
    standing=None
):
    """Hold only responsible patches. Confirm that the surface actually
    improved by reprojecting from all the preceding cameras.
    """
    from scipy.spatial import cKDTree
    from base import ramp

    start = view.evaluate(x)[0]
    best = start
    output = x
    portion = 0.0
    records = []
    for frac in [1.0, 0.53, 0.22, 0.07]:
        if frac < portion * 0.5:
            break
        freeze = np.zeros(len(x), bool)
        mask = np.ones(len(x))
        step = proposal * frac
        for j in range(cycles + 1):
            test = step * mask[:, None]
            peak = np.linalg.norm((D @ (x + test)).reshape(-1, 6), axis=1).max()
            if peak > limit + 1.0e-7:
                lo = 0.0
                hi = 1.0
                for _ in range(13):
                    mid = (lo + hi) * 0.5
                    if (
                        np.linalg.norm(
                            (D @ (x + mid * test)).reshape(-1, 6), axis=1
                        ).max()
                        > limit
                    ):
                        hi = mid
                    else:
                        lo = mid
                test *= lo
            candidate = x + test
            if np.linalg.norm(test) < 0.00001:
                break
            score = view.evaluate(candidate)[0]
            if j and score > best + 0.02:
                break
            active = freeze.copy()
            first = ""
            for prev in fixed:
                prefix = prev.key + "/"
                errors = damage(
                    {k: v for k, v in protected.items() if k.startswith(prefix)},
                    prev.evaluate(candidate)[1],
                )
                if errors:
                    ids = affected(prev, x, candidate, errors)
                    active[ids] = True
                    first = first or max(errors, key=errors.get)
            if not first and standing:
                for prev, ceiling in standing:
                    loss, errors = prev.evaluate(candidate)
                    if loss <= ceiling + 1.0e-10:
                        continue
                    fail = damage(
                        {k: v.value for k, v in prev.evaluate(x)[1].items()}, errors
                    )
                    active[affected(prev, x, candidate, fail)] = True
                    first = first or "preflight/" + prev.key
            if not first:
                for k, p in states.items():
                    q = p.copy()
                    q[arch.idx] += arch.motion(candidate, arch.placement(p))
                    z = guard.collisions(q)
                    if len(z):
                        active[
                            np.flatnonzero(np.isin(arch.idx, np.unique(guard.tri[z])))
                        ] = True
                        first = first or "collision/" + k
            records.append(
                dict(
                    step=frac,
                    cut=j,
                    loss=score,
                    violation=first,
                    frozen=int(active.sum()),
                )
            )
            if not first:
                if score < best - 1.0e-8:
                    best = score
                    portion = frac
                    output = candidate
                break
            if np.array_equal(freeze, active):
                break
            freeze = active
            r = cKDTree(arch.rest[freeze]).query(arch.rest)[0]
            mask = ramp(0.0, radius, r)
    return output, dict(start=start, end=best, accepted=portion, trials=records)


def cast(
    arch,
    poses,
    states,
    views,
    *,
    radius=3.8,
    regularity=0.135,
    limit=0.40,
    n=4,
    mode="edge",
    verbose=False,
    base=None,
    trim=False,
    preflight=False,
    common=0.0
):
    if not poses or not states:
        raise ValueError("Check poses and motion probes")
    if (
        len(set(v.key for v in views)) != len(views)
        or len(set(v.shot.bearing for v in views)) < 2
    ):
        raise ValueError("Need distinct registered views")
    if (
        not 1 <= n <= 15
        or not 0.0 < limit < 0.95
        or mode not in ("all", "first", "seen", "edge", "free")
        or not 0 <= common <= 3.0
        or (common and not preflight)
    ):
        raise ValueError("Check sequential settings")
    W, D, H = energy(arch, radius, regularity)
    W3 = sparse.kron(W, sparse.eye(3), format="csr")
    x = np.zeros_like(arch.rest) if base is None else base.copy()
    if (
        x.shape != arch.rest.shape
        or not np.isfinite(x).all()
        or np.linalg.norm((D @ x).reshape(-1, 6), axis=1).max() > limit + 1.0e-7
    ):
        raise ValueError("Check starting surface")
    history = []
    shapes = []
    protected = {}
    start_scores = [v.evaluate(x)[0] for v in views]
    if preflight and not trim:
        raise ValueError("Need local search")
    guard = Protected(arch, next(iter(poses.values())))
    target = sparse.kron(
        0.07 * sparse.eye(len(x)) + 0.75 * D.T @ D, sparse.eye(3), format="csr"
    )
    try:
        for k, p in states.items():
            q = p.copy()
            q[arch.idx] += arch.motion(x, arch.placement(p))
            if len(guard.collisions(q)):
                raise ValueError("Starting geometry intersects " + k)
        for t, view in enumerate(views):
            fixed = views[:t]
            standing = (
                list(zip(views[t + 1 :], start_scores[t + 1 :])) if preflight else []
            )
            opening = view.evaluate(x)[0]
            log = []
            old = (
                []
                if mode == "free"
                else [
                    rays(
                        z,
                        x,
                        (
                            "all"
                            if mode == "first" and i == 0
                            else "edge" if mode == "first" else mode
                        ),
                    )
                    for i, z in enumerate(fixed)
                ]
            )
            P = projectors(len(x), old)
            L = operator(P) @ W3
            L.eliminate_zeros()
            prior = (regularity * L.T @ target @ L + 0.65 * H).tocsc()
            for i in range(n):
                pair = view.target.rows(arch, view.pose, x)
                if pair is None:
                    break
                op, y = pair
                A = op @ L
                lhs = (A.T @ A + prior).tocsc()
                rhs = A.T @ (y - op @ x.ravel()) - regularity * (
                    L.T @ (target @ x.ravel())
                )
                if common:
                    for side, _ in standing:
                        other = side.target.rows(arch, side.pose, x)
                        if other is None:
                            continue
                        M, r = other
                        B = M @ L
                        lhs += common * B.T @ B
                        rhs += common * (B.T @ (r - M @ x.ravel()))
                step = (L @ splu(lhs).solve(rhs)).reshape(-1, 3)
                peak = float(
                    np.linalg.norm((D @ (x + step)).reshape(-1, 6), axis=1).max()
                )
                if peak > limit:
                    lo = 0.0
                    hi = 1.0
                    for j in range(14):
                        mid = 0.5 * (lo + hi)
                        if (
                            np.linalg.norm(
                                (D @ (x + mid * step)).reshape(-1, 6), axis=1
                            ).max()
                            > limit
                        ):
                            hi = mid
                        else:
                            lo = mid
                    step *= lo

                def allowed(d):
                    for previous in fixed:
                        prefix = previous.key + "/"
                        dmg = damage(
                            {
                                k: v
                                for k, v in protected.items()
                                if k.startswith(prefix)
                            },
                            previous.evaluate(d)[1],
                        )
                        if dmg:
                            return dmg
                    for k, p in states.items():
                        q = p.copy()
                        q[arch.idx] += arch.motion(d, arch.placement(p))
                        z = guard.collisions(q)
                        if len(z):
                            return {"collision/" + k: len(z)}
                    return {}

                if trim and (fixed or preflight):
                    q, row = local_search(
                        step,
                        x,
                        arch,
                        view,
                        fixed,
                        protected,
                        guard,
                        states,
                        limit,
                        D,
                        standing=standing,
                    )
                else:
                    q, row = backtrack(
                        x, x + step, lambda s: view.evaluate(s)[0], allowed
                    )
                log.append(row)
                if not row["accepted"]:
                    break
                x = q
            previous = {}
            costs = {}
            for r in views[: t + 1]:
                v, metrics = r.evaluate(x)
                previous.update(metrics)
                costs[r.key] = v
            conflicts = damage(protected, previous)
            if any(z.evaluate(x)[0] > c + 1.0e-10 for z, c in standing):
                raise AssertionError("Future view regressed")
            if conflicts:
                raise AssertionError("A protected measurement regressed")
            protected = update(protected, previous)
            row = dict(
                key=view.key,
                opening=opening,
                after=costs[view.key],
                costs=costs,
                metrics={k: v.value for k, v in previous.items()},
                ceilings=protected,
                losses=conflicts,
                updates=log,
                peak_mm=float(np.linalg.norm(x, axis=1).max()),
            )
            history.append(row)
            shapes.append(x)
            if verbose:
                print(
                    view.key,
                    round(opening, 4),
                    "to",
                    round(row["after"], 4),
                    "prior losses",
                    len(conflicts),
                    "steps",
                    [z["accepted"] for z in log],
                    "peak",
                    round(row["peak_mm"], 2),
                )
    finally:
        guard.close()
    return np.stack(shapes), history
