"""Bounded edits of the paired nasal entrances and blind returns.

All geometry in this module is in millimetres. The frontal and lateral trough
centres are uncertain observations. The inferred depth of the passage is an
anatomical prior and is evaluated separately.
"""

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
from base import triangles, unit
from nasal import RIM, WALL, CUP, outer, pair
from harness.surface import adjacency
from harness.fair import patch
from harness.pads import perimeter


def displacement(data, sign):
    """Triangulate the two image coordinates, downweighting profile drift."""
    if sign not in (-1, 1):
        raise ValueError("Check sign")
    seen = set()
    a, b, w = [], [], []
    for s in data:
        if s["sign"] != sign:
            continue
        if s["key"] in seen:
            raise ValueError("Repeated aperture")
        seen.add(s["key"])
        a.extend(s["r"][:2])
        b.extend(np.asarray(s["target"][:2]) * [sign, 1])
        w.extend(np.array([1.0, 1 - 0.7 * abs(s["r"][2, 0])]) * s["trust"])
    if "front" not in seen:
        raise ValueError("Missing frontal aperture")
    A = np.asarray(a)
    M = A.T * w
    x = np.linalg.solve(M @ A + 0.18 * np.eye(3), M @ b)
    return 3.0 * x / max(3.0, np.linalg.norm(x))


def axes(rim, sign):
    """Use a local inward normal blended with the anatomical return direction."""
    U, S, V = np.linalg.svd(rim - rim.mean(0), full_matrices=False)
    if S[1] < 0.2 or S[2] / S[1] > 0.8:
        raise ValueError("Missing vestibular section")
    axis = V[-1] * np.sign(V[-1, 1])
    return unit(0.62 * axis + 0.38 * np.array([-0.18 * sign, 0.80, -0.57]))


class Channels:
    def __init__(self, v, q, data):
        if not np.isfinite(v).all() or np.ptp(v[:, 1]) < 100.0:
            raise ValueError("Use millimetre geometry")
        core = np.zeros(len(v), bool)
        self.groups = {}
        shifts = {}
        for sign in (-1, 1):
            ids = [pair(r, sign) for r in (RIM, WALL, CUP, outer)]
            self.groups[sign] = ids
            core[np.concatenate(ids)] = True
            shifts[sign] = displacement(data, sign)
        self.shifts = shifts
        self.v = v
        self.idx, self.q = patch(q, core, 9)
        self.local = np.full(len(v), -1)
        self.local[self.idx] = np.arange(len(self.idx))
        a, b, D = adjacency(self.q, len(self.idx))
        weights = 1.0 / np.maximum(0.5, np.linalg.norm(D @ v[self.idx], axis=1))
        L = D.T @ sparse.diags(weights) @ D
        fixed = np.zeros(len(self.idx), bool)
        fixed[perimeter(self.q)] = True
        nasal = v[np.concatenate([ids[0] for ids in self.groups.values()])].mean(0)
        rel = v[self.idx] - nasal
        fixed |= (
            (rel[:, 1] < -11)
            | (rel[:, 2] < -21)
            | (abs(rel[:, 0]) > 27)
            | (rel[:, 1] > 18)
        )
        self.use = ~fixed | core[self.idx]
        self.anchor = core[self.idx].astype(float) * 6.0
        for ids in self.groups.values():
            self.anchor[self.local[ids[3]]] = 0.65
        self.operator = splu(
            (sparse.diags(self.anchor + 0.009) + 0.25 * L + 0.30 * (L.T @ L))[self.use][
                :, self.use
            ].tocsc()
        )
        self.f = triangles(self.q)

    def calculate(
        self,
        depth=4.0,
        shift=0.75,
        bow=0.62,
        flare=0.12,
        roll=0.1,
        chin=0.0,
        open_y=0.0,
        spread=0.5,
    ):
        """Two levels of control. Rim changes diffuse into adjacent tissue.
        The deep return never pulls the boundary or the filter into the lip.
        """
        target = np.zeros((len(self.idx), 3))
        deep = target.copy()
        for sign, groups in self.groups.items():
            rim, wall, cup, border = groups
            mouth = self.v[rim]
            center = mouth.mean(0)
            n = axes(mouth, sign)
            for i, ids in enumerate(groups):
                ix = self.local[ids]
                p = self.v[ids] - center
                radial = p - (p @ n)[:, None] * n
                x = p[:, 0] * sign
                a = p[:, 2]
                # Round the crown and recover some width along the rim.
                y = 1.0 - np.minimum((x / 3.65) ** 2, 1.4)
                dy = (
                    bow * (y + 0.17 * x)
                    + roll * a
                    + open_y * np.tanh((p[:, 1] + 0.15) / 1.4)
                )
                target[ix] = shift * self.shifts[sign] + np.array([0.0, chin, 0.0])
                target[ix] += radial * flare
                target[ix, 1] += dy
                if i == 3:
                    target[ix] *= 0.86
                if i > 0 and i < 3:
                    # Widen the return as it deepens. The cap remains closed.
                    deep[ix] = depth * (0.34 if i == 1 else 1.0) * n
                    deep[ix] += spread * (0.7 if i == 1 else 1.0) * radial / 3.0
        result = np.zeros_like(target)
        rhs = (target * self.anchor[:, None])[self.use]
        result[self.use] = self.operator.solve(rhs)
        return result + deep
