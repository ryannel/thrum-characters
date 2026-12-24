"""Known multi-camera crown displacements and articulation with no photographs."""

from pathlib import Path
import sys
import unittest
from types import SimpleNamespace
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from harness.stage import Lens
from inspection.plane import Plane
from inspection.visibility import dice
from harness.dental_surface import Arch, Target, exposed, fit, Protected, correspondence
from harness.surface_response import gradient


def fixture():
    # 28 disconnected surfaces plus two nested gum walls.
    pos = []
    tri = []
    parts = []
    lower = []

    def add(center, r, mat, moves):
        v = (
            np.array([[a, b, c] for a in [-1, 1] for b in [-1, 1] for c in [-1, 1]]) * r
            + center
        )
        f = ConvexHull(v).simplices
        tri.extend(f + len(pos))
        pos.extend(v)
        parts.extend([mat] * len(f))
        lower.extend([moves] * len(v))

    for sign in (-1, 1):
        for i in range(-7, 7):
            x = (i + 0.5) * 5.8
            add(
                [x, sign * 4.45, -0.005 * x * x + (sign - 1) * 1.7],
                [2.5, 3.8, 1.5],
                5 if sign == 1 else 6,
                sign < 0,
            )
        add([0, sign * 9.0, -4.0 + (sign - 1) * 1.7], [40.0, 1.0, 1.0], 8, sign < 0)
    p = np.array(pos)
    poses = {}
    for k, phi in [("wide", 0.18), ("bite", 0.0)]:
        q = p.copy()
        q[lower] = (p[lower] - [0, 4, -40]) @ Rotation.from_rotvec(
            [phi, 0, 0]
        ).as_matrix().T + [0, 4, -40]
        poses[k] = SimpleNamespace(
            neutral=p, action=q, tri=np.array(tri), part=np.array(parts)
        )
    return Arch.from_open(poses["wide"]), poses


def camera(pose, angle):
    R = Rotation.from_euler("y", angle, degrees=True).as_matrix()
    lens = Lens(
        np.array([560, 230]), R, np.zeros(3), 6.2, np.array([279.5, 114.5]), 0.0009
    )
    return SimpleNamespace(
        action=pose,
        bearing=str(angle),
        camera=lens,
        plane=Plane(lens.center, 1 / 6.2, (560, 230), 1 / 6.2),
        residual=0.35,
        split="fit",
    )


def targets(arc, poses):
    d = np.zeros_like(arc.rest)
    p = arc.rest
    d[:, 1] = (
        0.9
        * np.exp(-0.5 * ((p[:, 0] - 6.0) / 7.0) ** 2)
        * np.clip(p[:, 1] / 6.0, 0.0, 1.0)
    )
    d[:, 2] = -0.55 * np.exp(-0.5 * ((p[:, 0] - 2.0) / 7.0) ** 2)
    result = []
    for k, angle in [("wide", 0.0), ("bite", 31.0), ("bite", -32.0)]:
        s = camera(k, angle)
        p = arc.deform(poses[k], d)
        face = exposed(s, arc, p[arc.idx])
        result.append(
            Target(
                s,
                np.full(face.slot.shape, 8.0),
                [(i, face.slot == i, 1.0) for i in [-2, -1, 1, 2, 3]],
                span=1.0,
            )
        )
    return d, result


class CrownSurface(unittest.TestCase):
    def test_trace_far_side_exclusion_preserves_rank_and_arch(self):
        for yaw in (-0.5, -0.24, 0.0, 0.24, 0.5):
            r = np.eye(3)
            r[2, 0] = yaw
            shot = SimpleNamespace(camera=SimpleNamespace(R=r))
            for side in (-3, -1, 1, 3):
                for i in [side, 20 + side]:
                    self.assertEqual(
                        Target.exclusion(shot, i, {"chroma": "check"}),
                        "far_side" if side * yaw < -0.40 else None,
                    )
                    self.assertEqual(
                        Target.exclusion(shot, i, {"chroma": "failed"}), "chroma"
                    )

    def setUp(self):
        self.arc, self.poses = fixture()

    def test_jaw_rigid(self):
        arc = self.arc
        p = self.poses["wide"]
        R = arc.placement(p.action)
        d = np.arange(arc.rest.size).reshape(arc.rest.shape) * 0.001
        np.testing.assert_allclose(
            arc.deform(p, d)[arc.idx] - p.action[arc.idx],
            arc.motion(d, R),
            atol=1.0e-10,
        )
        corrupt = p.action.copy()
        corrupt[-1, 1] += 0.3
        self.assertRaises(ValueError, arc.placement, corrupt)
        self.assertRaises(ValueError, Arch.from_open, self.poses["bite"])

    def test_recover(self):
        arc = self.arc
        truth, t = targets(arc, self.poses)
        states = {k: v.action for k, v in self.poses.items()}
        d, log = fit(
            arc, self.poses, t, states, regularity=0.14, radius=3.5, n=3, limit=0.45
        )

        def error(delta):
            vals = []
            for view in t:
                s = view.shot
                p = arc.deform(self.poses[s.action], delta)
                vis = exposed(s, arc, p[arc.idx])
                vals.extend([1 - dice(m, vis.slot == i) for i, m, w in view.patches])
            return np.mean(vals)

        self.assertLess(error(d), error(np.zeros_like(d)) * 0.72)
        self.assertLess(
            np.linalg.norm(
                (gradient(arc.rest, arc.tri) @ d).reshape(-1, 6), axis=1
            ).max(),
            0.451,
        )
        self.assertEqual(len(log), 3)
        self.assertRaises(ValueError, fit, arc, self.poses, t[:1], states, n=1)

    def test_guard_does_not_ignore_inter_arch_gums(self):
        arc = self.arc
        p = self.poses["bite"]
        guard = Protected(arc, p)
        try:
            self.assertEqual(len(guard.collisions(p.action)), 0)
            q = p.action.copy()
            q[-8:] += np.array([0.0, -15.0, -3.4])
            self.assertGreater(len(guard.collisions(q)), 0)
        finally:
            guard.close()

    def test_censored_contour_and_holdout(self):
        a, b = np.indices((50, 85))
        m = (a > 10) & (a < 36) & (b > 30) & (b < 54)
        self.assertIsNone(correspondence(m, m, m * 0.0, 0.16))
        s = camera("wide", 20)
        s.split = "reserved"
        self.assertRaises(ValueError, Target.gather, s, {}, {}, {})
