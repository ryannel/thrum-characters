"""Anatomy, camera conventions and silhouette tests without private observations."""

import sys
import unittest
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))
from harness.space import ASSETS, BODY
from harness.open_pose import OpenPose, OPEN
from harness.orbit import Camera, extended, rotate, project
from sculpt.evidence import orbit


class Projection(unittest.TestCase):
    def test_turntable_coordinates(self):
        for yaw, tilt in [(90, 0), (-90, 0), (32, 15), (-142, -39)]:
            cam = np.array([[0.02, 0.08, 1.1, yaw, tilt, 0, 0.0]])
            np.testing.assert_allclose(rotate(cam)[0], orbit(yaw, tilt), atol=1.0e-12)
            v = np.array([[[0, 0.85, 0], [0.1, 1.03, -0.05]]])
            xy, z = project(v, cam, 1.7)
            expected = (v[0] - [0, 0.85, 0]) @ orbit(yaw, tilt).T
            np.testing.assert_allclose(xy[0], expected[:, :2] * 1.1 + [0.02, 0.08])
            np.testing.assert_allclose(z[0], expected[:, 2])

    def test_contour_residual_sign_and_scale(self):
        mask = np.zeros((321, 240), bool)
        mask[40:281, 80:161] = True
        data = dict(mask=mask, pose=np.zeros((63, 3)), angle=[0.0, 0.0])
        c = Camera("front", data, 1.8)
        f = np.array([[0, 1, 2], [0, 2, 3]])
        v = np.array(
            [[-0.30, 0.0, 0.0], [0.30, 0.0, 0.0], [0.30, 1.8, 0.0], [-0.30, 1.8, 0.0]]
        )
        xy = np.array([[0, 0], [240, 321], [9.85, 30.56]])
        np.testing.assert_allclose(c.pixels(c.metric(xy)), xy)
        tri, bc, n, d, w = c.correspond(v, f, c.init, count=0)
        np.testing.assert_allclose(bc.sum(1), 1.0, atol=1.0e-6)
        self.assertLess(float(np.mean(abs(d))), c.pitch)
        v[:, 0] *= 1.1
        _, _, n, d, w = c.correspond(v, f, c.init, count=0)
        self.assertAlmostEqual(
            float(np.median(d[(n[:, 0] > 0.95) & (w > 0.8)])), 0.03, delta=c.pitch
        )


@unittest.skipUnless(
    (ASSETS / ".git").exists(), "Needs the pinned CC0 MPFB data checkout"
)
class OpenBody(unittest.TestCase):
    def test_hands_and_chain(self):
        for frame in ("male", "female"):
            space = extended(dict(frame=frame, years=33, height=1.76))
            x = np.zeros((2, space.n))
            x[1, space.names.index("Thigh depth")] = 0.2
            posture = np.tile(np.array(list(OPEN.values()))[:, 0], (2, 1))
            posture[1, 0] += 0.09
            pose = OpenPose(space, x, posture)
            samples = np.array([121, 237, 4003, 7999, 12001])
            batch = pose.vertices(samples)
            for i in range(len(x)):
                single = OpenPose(space, x[i : i + 1], posture[i : i + 1])
                v, seg = single.single()
                self.assertEqual(len(seg), 54)
                self.assertEqual(len(v), BODY)
                np.testing.assert_allclose(batch[i], v[samples], atol=1.0e-9)
                for side, sign in [("Left", 1), ("Right", -1)]:
                    wrist = seg[side + "Hand"][0]
                    thumb = seg[side + "HandThumb3"][1]
                    index = seg[side + "HandIndex3"][1]
                    little = seg[side + "HandPinky3"][1]
                    self.assertGreater((thumb[0] - wrist[0]) * sign, 0.05)
                    self.assertGreater((index[0] - little[0]) * sign, 0.06)
                    self.assertLess(index[1], wrist[1] - 0.12)
                    for a, b in (
                        ("Arm", "ForeArm"),
                        ("ForeArm", "Hand"),
                        ("UpLeg", "Leg"),
                        ("Leg", "Foot"),
                    ):
                        np.testing.assert_allclose(
                            seg[side + a][1], seg[side + b][0], atol=1.0e-8
                        )
                for r, t in single.matrices().values():
                    np.testing.assert_allclose(r.T @ r, np.eye(3), atol=1.0e-9)
