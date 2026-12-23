"""Generate corrective shapes from joint-local rotations, independent of animation time."""

from dataclasses import dataclass
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
from scipy.spatial.transform import Rotation
from harness.surface import adjacency, surface_spacing
from harness.contact import relax


def basis():
    # Canonical swings in the Y-up reference frame. Neither sample times nor
    # character-specific coordinates belong in a reusable driver.
    for sign, side in [(1, "Left"), (-1, "Right")]:
        yield (
            side + "Arm",
            [
                ("Forward", [-62.0, 0.0, 0.0]),
                ("Lift", [-41.0, -18.0 * sign, 51.0 * sign]),
            ],
        )
        yield side + "ForeArm", [("Bend", [-65.0, -12.0 * sign, 0.0])]
        yield side + "UpLeg", [("Flex", [-63.0, 0.0, 10.0 * sign])]
        yield side + "Leg", [("Bend", [86.0, 0.0, -13.0 * sign])]
        yield side + "Foot", [("Flex", [-32.0, 0.0, 6.0 * sign])]


def descendant_weights(names, parents, weights, joint):
    use = []
    for i, k in enumerate(names):
        while k and k != joint:
            k = parents[k]
        if k:
            use.append(i)
    return weights[:, use].sum(1)


@dataclass
class Corrective:
    joint: str
    name: str
    vector: np.ndarray
    axis: np.ndarray
    changes: np.ndarray
    contacts: list


class Frames:
    def __init__(self, v, q, radius):
        self.v = v
        self.q = q
        self.a, self.b, self.D = adjacency(q, len(v))
        self.edges = self.D @ v
        h = np.sqrt(surface_spacing(self.D, v))
        w = (
            np.clip(
                (0.5 * (h[self.a] + h[self.b]))
                / np.maximum(np.linalg.norm(self.edges, axis=1), 1.0e-6),
                0.42,
                3.0,
            )
            ** 1.35
        )
        self.P = self.D.T @ sparse.diags(w)
        pin = (h / radius) ** 2 + 0.012
        self.solve = splu((self.P @ self.D + sparse.diags(pin)).tocsc()).solve

    def target(self, pivot, weights, rotation, rigid=None):
        """Integrate continuously varying local frames before unposing the residual."""
        v = self.v
        d = Rotation.from_rotvec(rotation).as_matrix() - np.eye(3)
        skin = np.eye(3) + weights[:, None, None] * d
        posed = (v - pivot) + ((v - pivot) @ d.T) * weights[:, None] + pivot
        # Rotate the edge at its midpoint. This avoids shortening around large bends.
        frac = (weights[self.a] + weights[self.b]) * 0.5
        R = Rotation.from_rotvec(frac[:, None] * rotation).as_matrix()
        goal = np.einsum("nji,ni->nj", R, self.edges)
        target = posed + self.solve(self.P @ (goal - self.D @ posed))
        # Diffusion across the shoulder must not move thin features inside
        # the head. Preserve rigid tissue before as well as after contacts.
        if rigid is not None:
            target[rigid] = posed[rigid]
        target, log = relax(target, self.q, limit=5, protected=rigid)
        if rigid is not None:
            target[rigid] = posed[rigid]
        back = np.linalg.solve(skin, (target - posed)[:, :, None])[:, :, 0]
        return back, log


def generate(v, q, segments, space, weights, radius=0.061):
    system = Frames(v, q, radius)
    rigid = weights[:, list(space.bones[:-2]).index("Head")] > 0.99
    for name, motions in basis():
        fraction = descendant_weights(space.bones[:-2], space.parents, weights, name)
        rotations = Rotation.from_rotvec(np.deg2rad([v for _, v in motions]))
        dual = np.linalg.pinv(rotations.as_quat()[:, :3]).T
        for (kind, _), rotation, axis in zip(motions, rotations, dual):
            d, log = system.target(
                segments[name][0], fraction, rotation.as_rotvec(), rigid
            )
            d[np.linalg.norm(d, axis=1) < 0.000015] = 0.0
            yield Corrective(
                name,
                "Corrective " + name + " " + kind,
                rotation.as_rotvec(),
                axis,
                d,
                log,
            )
