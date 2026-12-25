"""One shared skin response for all candidates. Uses rest edges and bone poses only."""

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
from scipy.spatial.transform import Rotation

from .rig import norm, unit, smooth
from .integrity import both_diagonals


def blend_quaternions(rig, transforms):
    # All tested rotations are within a hemisphere of the pelvis for each
    # connected blend region. Follow parent signs also for curled fingertips.
    rotations = Rotation.from_matrix(transforms[:, :, :3]).as_quat()
    for i, name in enumerate(rig.names):
        parent = rig.parents[name]
        if parent is not None and rotations[i].dot(rotations[rig.index(parent)]) < 0:
            rotations[i] *= -1
    return unit(rig.weights @ rotations)


def transported(quats, triangles):
    return Rotation.from_quat(quats[triangles].mean(1)).as_matrix()


def gradient_operator(rest, t):
    a, b, c = rest[t].transpose(1, 0, 2)
    u, v = b - a, c - a
    size = .5 * norm(np.cross(u, v))
    h = norm(u)
    g = np.sum(u * v, axis=1) / h ** 2
    gradient = np.zeros((len(t), 2, 3))
    gradient[:, 0] = np.array([-1., 1., 0.]) / h[:, None]
    gradient[:, 1] = np.column_stack((g - 1., -g, np.ones_like(g))) * (h / (2 * size))[:, None]
    incidence = sparse.csr_matrix((gradient.ravel(), np.repeat(t, 2, axis=0).ravel(),
                                   np.arange(0, 6 * len(t) + 1, 3)),
                                  shape=(len(t) * 2, len(rest)))
    return incidence, size


class EdgeResponse:
    """Integrate rotated edges against the LBS prediction at a fixed physical scale."""

    def __init__(self, rig):
        self.rig = rig
        rest = rig.source.v
        t = both_diagonals(rig.source)
        self.tri = t
        incidence, size = gradient_operator(rest, t)
        area = np.bincount(t.ravel(), weights=np.repeat(size / 3, 3), minlength=len(rest))
        self.incidence = incidence
        self.back = (incidence.T @ sparse.diags(np.repeat(size, 2))).tocsr()
        self.tangent = (incidence @ rest).reshape(-1, 2, 3)
        radius = np.array([.003 if n in ("Head", "Neck") or "ToeBase" in n or "Foot" in n else
                           .008 if "Hand" in n else
                           .017 if "ForeArm" in n else
                           .085 if "Arm" in n or "Shoulder" in n or n == "Spine2" else
                           .059 if n.endswith(("Leg", "LegBend", "LegTwist")) and "Up" not in n else
                           .062 for n in rig.names])
        pin = area / (rig.h * (rig.weights @ radius)) ** 2
        self.lu = splu((self.back @ incidence + sparse.diags(pin)).tocsc())
        self.active = smooth(.08, .20, rest[:, 1] / rig.h) * smooth(.86, .81, rest[:, 1] / rig.h)

    def evaluate(self, transforms):
        rig, v = self.rig, self.rig.source.v
        affine = (rig.weights @ transforms.reshape(-1, 12)).reshape(-1, 3, 4)
        prediction = np.einsum("nij,nj->ni", affine[:, :, :3], v) + affine[:, :, 3]
        q = blend_quaternions(rig, transforms)
        p = transported(q, self.tri)
        goal = np.einsum("nij,nkj->nki", p, self.tangent).reshape(-1, 3)
        residual = goal - self.incidence @ prediction
        delta = self.active[:, None] * self.lu.solve(self.back @ residual)
        # A soft second projection keeps the outside of deep bends from
        # stretching into a ridge. Work in the same rotated material frame
        # and use the same stencil for every template.
        for _ in range(4):
            field = self.incidence @ (prediction + delta)
            a, b = field[::2], field[1::2]
            aa, bb, ab = (a * a).sum(1), (b * b).sum(1), (a * b).sum(1)
            hi = np.sqrt(.5 * (aa + bb + np.hypot(aa - bb, 2 * ab)))
            lo = norm(np.cross(a, b)) / np.maximum(hi, 1.e-9)
            gain = .27 * np.maximum(smooth(1.62, 2.45, hi), smooth(.51, .23, lo))
            bias = gain.repeat(2)[:, None] * (goal - field)
            delta += self.active[:, None] * self.lu.solve(self.back @ bias)
        return prediction, delta, affine[:, :, :3]

    def deformed(self, transforms):
        prediction, delta, _ = self.evaluate(transforms)
        return prediction + delta

    def corrective(self, transforms):
        _, delta, linear = self.evaluate(transforms)
        return np.linalg.solve(linear, delta[..., None]).squeeze(-1)
