"""An additive volume audit on the same triangles across a performance.

Divide the exterior into material bands. At every seam, attach the same
moving fan to the adjacent regions with opposite winding. Reject open
boundaries, incomplete partitions and seams which meet in a T. The sum is
the signed volume of the original closed skin, to floating point precision.
The cuts are geometric choices, not segmentations of tissue layers.
"""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from .kinetics import sealed, along, SIDES, center


def bands(p, j):
    """Choose cuts between major joints on the neutral A stance."""
    x, y, z = p.T
    result = np.where(y > j["Spine"][0, 1], "torso", "pelvis")
    result = result.astype("U32")
    cut = j["Neck"].mean(0)[1]
    result[y > cut] = "head"
    for s, sign in zip(SIDES, (1, -1)):

        def part(k):
            return s.lower() + "_" + k

        side = sign * x > 0
        shoulder = j[s + "Arm"][0]
        elbow = j[s + "ForeArm"][0]
        hip = j[s + "UpLeg"][0]
        knee = j[s + "Leg"][0]
        ankle = j[s + "Foot"][0]
        arm = side & (x * sign > abs(shoulder[0]) * 0.79) & (y < shoulder[1])
        upper, r = along(p, j[s + "Arm"])
        lower, d = along(p, j[s + "ForeArm"])
        # Cut each arm on the distal side of the deltoid. The first
        # measurement combines girdle, chest and roots of both arms.
        arm &= (
            (x * sign > abs(shoulder[0]) * 0.99)
            & (upper > 0.39)
            & (
                (np.minimum(r, d) < 0.37 * np.linalg.norm(elbow - shoulder))
                | (x * sign > abs(elbow[0]))
            )
        )
        result[arm] = part("upper_arm")
        result[arm & (upper > 0.70)] = part("elbow")
        result[arm & (lower > 0.30)] = part("forearm")
        result[arm & (lower > 0.85)] = part("hand")
        # A horizontal mid-thigh cut across a single unjoined limb.
        leg = side & ~arm & (y < 0.64 * hip[1] + 0.36 * knee[1])
        result[leg] = part("thigh")
        result[leg & (y < 0.30 * hip[1] + 0.70 * knee[1])] = part("knee")
        result[leg & (y < 0.68 * knee[1] + 0.32 * ankle[1])] = part("calf")
        result[leg & (y < 0.20 * knee[1] + 0.80 * ankle[1])] = part("foot")
    return result


@dataclass
class Partition:
    tri: np.ndarray
    tag: np.ndarray
    caps: list
    names: list
    n: int

    @classmethod
    def from_mesh(cls, points, tri, regions):
        t = np.asarray(tri, dtype=np.int64)
        if (
            len(regions) != len(t)
            or not sealed(t)
            or np.any(t < 0)
            or t.max() >= len(points)
        ):
            raise ValueError("Volumes need a closed, consistently wound skin")
        names, tag = np.unique(np.asarray(regions), return_inverse=True)
        tag = tag.ravel()
        # Pair oriented halfedges and keep only directed boundaries.
        e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]], 0)
        idx = np.argsort(np.sort(e, axis=1) @ np.array([len(points), 1]))
        direction = idx.reshape(-1, 2)
        by = tag[direction % len(t)]
        adj = by[:, 0] != by[:, 1]
        edges = direction[adj]
        pairs = by[adj]
        edges = np.where((pairs[:, 0] < pairs[:, 1])[:, None], edges, edges[:, ::-1])
        pairs = np.sort(pairs, axis=1)
        caps = []
        for i, k in np.unique(pairs, axis=0):
            ab = e[edges[(pairs[:, 0] == i) & (pairs[:, 1] == k), 0]]
            if not np.array_equal(np.sort(ab[:, 0]), np.sort(ab[:, 1])):
                raise ValueError(f"Open cut between {names[i]} and {names[k]}")
            # Each interface may include several separate rings. Never
            # invent connecting tissue between left and right limbs.
            succ = dict(ab.tolist())
            if len(succ) != len(ab):
                raise ValueError(f"Non-manifold cut {names[i]} to {names[k]}")
            while succ:
                start = next(iter(succ))
                ring = [start]
                a = succ.pop(start)
                while a != start:
                    ring.append(a)
                    a = succ.pop(a)
                if len(ring) < 3:
                    raise ValueError("Degenerate cross section")
                caps.append((i, k, np.asarray(ring, dtype=int)))
        return cls(t, tag, caps, names.tolist(), len(points))

    def measure(self, points):
        if len(points) != self.n or not np.isfinite(points).all():
            raise ValueError("Check evaluated positions")
        v = np.asarray(points, dtype=np.float64)
        v = v - v[self.tri[:, 0]].mean(0)
        a, b, c = v[self.tri].transpose(1, 0, 2)
        raw = np.einsum("ij,ij->i", a, np.cross(b, c))
        values = np.bincount(self.tag, weights=raw, minlength=len(self.names))
        for i, k, ring in self.caps:
            a = v[ring]
            normal = np.cross(a, np.roll(a, -1, axis=0)).sum(0)
            fan = normal @ a.mean(0)
            values[i] -= fan
            values[k] += fan
        if not np.isclose(values.sum(), raw.sum(), atol=1.0e-6, rtol=1.0e-10):
            raise ArithmeticError("Inconsistent cap contribution")
        if np.any(values <= 0):
            raise ValueError("Check orientation and cuts")
        return dict(zip(self.names, (values / 6.0e6).tolist()))
