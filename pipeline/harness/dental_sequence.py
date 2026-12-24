"""Preserve registered contours as new angles inform a common surface."""

import numpy as np
from scipy import sparse
from raster import raster
from harness.dental_surface import energy, Protected, Target
from harness.view_lock import Error, proposal, backtrack, damage, update
from inspection.crown_address import name
from inspection.visibility import dice


class View:
    def __init__(self, arch, pose, record, outline, span, margin):
        s, g, ids, e = record
        self.key = s.action + "/" + s.bearing
        self.shot = s
        self.target = Target.gather(s, g, ids, e, outline=outline, span=span)
        if self.target is None:
            raise ValueError("No useful data for " + self.key)
        self.pose = pose
        self.arch = arch
        self.rot = arch.placement(pose.action)
        if not 0.0 <= margin <= 2.0:
            raise ValueError("Check margins")
        self.margin = margin
        clip = s.plane.clip(s.camera.project(pose.action))
        soft = pose.tri[~np.isin(pose.part, [5, 6, 8])]
        if len(soft):
            hit, _, depth = raster(clip, soft, *s.plane.size)
            self.front = np.where(hit >= 0, depth, -np.inf)
        else:
            self.front = np.full(s.plane.size[::-1], -np.inf)
        self.observed = {name(i): (i, r.likely) for i, r in ids.items()}
        for i, k in [(0, "enamel"), (5, "upper_teeth"), (6, "lower_teeth")]:
            if g[k].core.sum() * s.plane.step**2 >= 14.0 and g[k].split_dice >= 0.68:
                self.observed[k] = (100 + i, g[k].likely)
        if not self.observed:
            raise ValueError("No locks for " + self.key)
        self.base = pose.action[arch.idx]
        self.last = None
        self.calls = 0
        self.sampler = None

    def geometry(self, d):
        if self.sampler is not None:
            return self.sampler(self.shot.action, d)
        return self.base + self.arch.motion(d, self.rot)

    def render(self, d):
        v = self.geometry(d)
        s = self.shot
        hit, _, z = raster(
            s.plane.clip(s.camera.project(v)), self.arch.tri, *s.plane.size
        )
        return np.where((hit >= 0) & (z > self.front), self.arch.slots[hit], 0)

    def evaluate(self, d):
        if self.last is not None and np.array_equal(d, self.last[0]):
            return self.last[1]
        self.calls += 1
        vis = self.render(d)
        result = self.score(vis)
        self.last = d.copy(), result
        return result

    def score(self, vis):
        scores = {}
        curve = []
        for key, (i, m) in self.observed.items():
            if i == 100:
                mask = vis != 0
            elif i == 105:
                mask = (vis < 10) & (vis != 0)
            elif i == 106:
                mask = vis > 10
            else:
                mask = vis == i
            code = self.key + "/" + key
            error = 1.0 - dice(m, mask)
            scores[code] = Error(error, self.margin * (0.012 if i >= 100 else 0.024))
            weight = 1.0 if i < 100 else (2.0 if i == 100 else 1.4)
            curve.append((weight, error))
        a = np.array(curve)
        result = float(np.average(a[:, 1], weights=a[:, 0])), scores
        return result

    def rows(self, d, matrix):
        pair = self.target.rows(self.arch, self.pose, d)
        if pair is None:
            raise ValueError("No boundary support for " + self.key)
        op, y = pair
        return op @ matrix, y


def sequential(
    arch,
    poses,
    states,
    views,
    *,
    radius=3.8,
    regularity=0.135,
    limit=0.40,
    n=4,
    stiffness=3.0,
    strategy="hard",
    verbose=False
):
    if not (
        1 <= n <= 15
        and 0.0 < limit < 0.95
        and strategy in ("hard", "soft")
        and stiffness >= 0.0
    ):
        raise ValueError("Check sequential settings")
    if len(views) < 2 or len(set(v.key for v in views)) != len(views):
        raise ValueError("Need distinct cameras or actions")
    if not poses or not states:
        raise ValueError("Check poses and motion probes")
    W, D, H = energy(arch, radius, regularity)
    matrix = sparse.kron(W, sparse.eye(3), format="csr")
    x = np.zeros(H.shape[0])

    def delta(z):
        return W @ z.reshape(-1, 3)

    history = []
    shapes = []
    protected = {}
    guard = Protected(arch, next(iter(poses.values())))
    try:
        for k, p in states.items():
            if len(guard.collisions(p)):
                raise ValueError("Clip already intersects " + k)
        for t, view in enumerate(views):
            fixed = views[:t]
            d = delta(x)
            opening = view.evaluate(d)[0]
            log = []
            # Reuse preceding projection Jacobians within a stage. The
            # acceptance test below always rerenders the actual candidate.
            old = [z.rows(d, matrix) for z in fixed]
            for i in range(n):
                pair = view.rows(delta(x), matrix)

                def allowed(candidate):
                    d = delta(candidate)
                    if strategy == "hard":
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

                proposals = []
                for stiffness_at_step in (
                    [stiffness, stiffness * 12]
                    if fixed and strategy == "hard"
                    else [stiffness]
                ):
                    z = proposal(H, x, pair, old, stiffness=stiffness_at_step)
                    peak = float(
                        np.linalg.norm((D @ delta(z)).reshape(-1, 6), axis=1).max()
                    )
                    if peak > limit:
                        z *= limit / peak
                    q, report = backtrack(
                        x, z, lambda s: view.evaluate(delta(s))[0], allowed
                    )
                    report["stiffness"] = stiffness_at_step
                    proposals.append(report)
                    if report["accepted"]:
                        break
                log += proposals
                if not report["accepted"]:
                    break
                x = q
            d = delta(x)
            previous = {}
            costs = {}
            for r in views[: t + 1]:
                v, metrics = r.evaluate(d)
                previous.update(metrics)
                costs[r.key] = v
            conflicts = damage(protected, previous)
            if strategy == "hard" and conflicts:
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
                peak_mm=float(np.linalg.norm(d, axis=1).max()),
            )
            history.append(row)
            shapes.append(d)
            if verbose:
                print(
                    view.key,
                    round(opening, 4),
                    "to",
                    round(row["after"], 4),
                    "prior losses",
                    len(conflicts),
                    "steps",
                    [x["accepted"] for x in log],
                    "peak",
                    round(row["peak_mm"], 2),
                )
    finally:
        guard.close()
    return np.stack(shapes), history
