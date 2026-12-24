"""Bound finite stretch of corrective shapes directly on the skinned limit surface."""

import numpy as np
from scipy import sparse
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from base import unit, ramp
from harness.surface import adjacency, surface_spacing
from harness.elastic import all_halves, stretches, jacobian, penalty, limit_operator
from harness.correctives import descendant_weights


def slide(p, shift, weight, pivot, vector):
    """Skin the reference plus a shape displacement about a rigid pivot."""
    m = Rotation.from_rotvec(vector).as_matrix() - np.eye(3)
    skin = np.eye(3) + weight[:, None, None] * m
    out = np.einsum("nij,nj->ni", skin, p + shift - pivot) + pivot
    return out, skin


def ranges(x):
    low, high, *_ = stretches(x)
    return [
        round(float(low.min()), 4),
        round(float(high.max()), 4),
        int((low < 0.44).sum()),
        int((high > 1.65).sum()),
    ]


class Surface:
    def __init__(self, v, q, verts, quad, op, weights, names, parents):
        self.rest = v
        self.v = verts
        self.op = limit_operator(quad, len(verts)) @ op
        if self.op.shape != (len(verts), len(v)):
            raise ValueError("Check levels")
        self.q = quad
        self.t = all_halves(quad)
        self.w = weights
        self.names = names
        self.parents = parents
        self.rigid = weights[:, list(names).index("Head")] > 0.99
        a, b, self.d = adjacency(q, len(v))
        self.mass = surface_spacing(self.d, v)
        self.L = self.d.T @ self.d

    def solve(self, target, bones, strength, ceiling=1.38, floor=0.62, steps=80):
        w = descendant_weights(self.names, self.parents, self.w, target.joint)
        v = self.v
        d = target.changes
        pivot = bones[target.joint][0]
        tri = self.t
        mix = w[tri]
        use = (mix.max(1) > 0.0001) & (mix.min(1) < 0.9999)
        t = tri[use]
        if not len(t):
            return d, {}
        base = self.op @ d
        data, S = slide(v, base, w, pivot, target.vector)
        J, area = jacobian(v, t)
        l, h, *_ = stretches(J @ data)
        zones = (l < floor + 0.035) | (h > ceiling - 0.08)
        if not np.any(zones):
            return d, dict(early=True)
        seed = np.unique(t[zones])
        # Intrinsic proximity through the subdivision stencil prevents corrections from
        # bleeding into a nearby finger or cheek on the opposing side of a contact.
        seeds = np.unique(self.op[seed].indices)
        hit = np.zeros(len(d))
        hit[seeds] = 1.0
        for _ in range(3):
            hit = np.maximum(hit, (abs(self.L) @ hit > 0.01) * 1.0)
        width = np.sqrt(np.median(self.mass[seeds]))
        span = np.clip(width * 4.5, 0.015, 0.074)
        active = np.flatnonzero(hit > 0.0)
        dist = cKDTree(self.rest[seeds]).query(self.rest[active])[0]
        power = ramp(span, span * 0.42, dist)
        if target.joint.endswith("UpLeg"):
            # Two mirrored single-joint corrections can overcompress the same
            # central fold. Leave its midline to the shared pelvic motion.
            left, right = bones["LeftUpLeg"][0], bones["RightUpLeg"][0]
            axis = left - right
            u = (self.rest[active] - 0.5 * (left + right)) @ axis / (axis @ axis)
            power *= ramp(0.06, 0.27, abs(u))
        # The outer optimization must respect the same rigid tissue as the cage.
        rigid = self.op.T @ self.rigid.astype(float)
        power[rigid[active] > 0.02] = 0.0
        nearby = power > 0.02
        active = active[nearby]
        power = power[nearby]
        if not len(active):
            return d, dict(early=True)
        # Include the fixed neighbours across both boundaries of the editable zone.
        movable = np.asarray(self.op[:, active].sum(1)).ravel() > 0.001
        t = self.t[movable[self.t].any(1)]
        ids, t = np.unique(t, return_inverse=True)
        t = t.reshape(-1, 3)
        B = self.op[ids][:, active]
        P = base[ids]
        x = v[ids]
        J, area = jacobian(x, t)
        vars = len(active)
        D = self.d[:, active]
        L = self.L[:, active]
        anchor = 0.026 * self.mass[active] / width**2 + 0.001
        smooth = (
            sparse.diags(anchor / (power**2 + 0.003))
            + 0.092 * (D.T @ D)
            + 0.018 * (L.T @ L)
        )
        bank = []
        for fraction in (1.0, 0.55):
            vector = target.vector * fraction
            gain = np.clip(
                Rotation.from_rotvec(vector).as_quat()[:3] @ target.axis, 0, 1.18
            )
            X, T = slide(x, P * gain, w[ids], pivot, vector)
            M = J @ X
            normal = unit(np.cross(M[::2], M[1::2]))
            weights = area / width**2 * strength * (1.0 if fraction == 1.0 else 0.66)
            bank.append((gain, M, T, normal, weights))

        def evaluate(z, metrics=False):
            u = z.reshape(-1, 3)
            g = smooth @ u
            energy = 0.5 * np.sum(u * g)
            shift = B @ u * width
            grad = np.zeros_like(shift)
            stats = []
            for gain, M, T, normal, weights in bank:
                current = M + J @ (gain * np.einsum("nij,nj->ni", T, shift))
                if metrics:
                    stats.append(ranges(current))
                    continue
                value, inc = penalty(current, weights, normal, floor, ceiling)
                grad += np.einsum("nji,nj->ni", T, J.T @ inc) * gain
                energy += value
            if metrics:
                return stats
            g += B.T @ grad * width
            return energy, g.ravel()

        z0 = np.zeros(vars * 3)
        result = minimize(
            evaluate,
            z0,
            jac=True,
            method="L-BFGS-B",
            options=dict(maxiter=steps, ftol=1.0e-10, gtol=1.0e-7, maxcor=11),
        )
        new = d.copy()
        inc = result.x.reshape(-1, 3) * width
        new[active] += inc
        record = dict(
            vertices=vars,
            steps=int(result.nit),
            loss=float(result.fun),
            before=evaluate(z0, True),
            after=evaluate(result.x, True),
            peak_mm=float(np.linalg.norm(inc, axis=1).max() * 1000),
        )
        return new, record
