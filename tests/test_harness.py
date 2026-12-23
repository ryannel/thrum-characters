"""Anatomical and correspondence checks without private reference images."""

from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))
from base import skeleton
from harness.pose import Standing, POSTURE, CAMERA, project
from harness.space import ASSETS, BODY, BodySpace, base, joints, rig_data


class Anatomy(unittest.TestCase):
    def test_joints_and_skin(self):
        v = base()
        original, w = skeleton(v)
        mapped = joints(v)
        self.assertEqual(len(mapped), 54)
        for k, (head, tail, _) in original.items():
            np.testing.assert_allclose(mapped[k], [head, tail], atol=1e-8)
        _, _, _, skin, f = rig_data()
        self.assertEqual(len(f), 26756)
        self.assertEqual(f.max(), BODY - 1)
        np.testing.assert_allclose(skin.sum(1), 1)
        np.testing.assert_allclose(skin, w[:BODY] / w[:BODY].sum(1, keepdims=True))

    def test_camera_sign(self):
        points = np.array([[[0, 0.9, 0.13], [0, 0.9, 0]]])
        camera = np.array(list(CAMERA.values())).T[:1]
        xy, z = project(points, camera, -90, 1.8)
        self.assertLess(xy[0, 0, 0], xy[0, 1, 0])
        self.assertAlmostEqual(z[0, 0], 0)

    @unittest.skipUnless(
        (ASSETS / ".git").exists(), "Needs the pinned CC0 MPFB data checkout"
    )
    def test_shape_and_pose(self):
        space = BodySpace(dict(height=1.77, years=45, frame="male"))
        shape = np.zeros((2, space.n))
        shape[1, space.names.index("Shin length")] = 0.41
        directions = np.repeat(np.array(list(POSTURE.values())).T[:1], 2, axis=0)
        state = Standing(space, shape, directions)
        ids = [56, 1174, 320, 7914, 12133]
        for i in range(2):
            v = space.geometry(shape[i])
            self.assertAlmostEqual(np.ptp(v[:BODY, 1]), space.height)
            single = Standing(space, shape[i : i + 1], directions[i : i + 1])
            np.testing.assert_allclose(
                single.vertices()[0, ids], state.vertices(ids)[i], atol=1e-8
            )
            for k, (p, q) in joints(v).items():
                np.testing.assert_allclose(state.rest[k][i], p, atol=1e-8)
            for a, b in (
                ("LeftUpLeg", "LeftLeg"),
                ("RightLeg", "RightFoot"),
                ("LeftArm", "LeftForeArm"),
                ("RightForeArm", "RightHand"),
            ):
                self.assertAlmostEqual(
                    np.linalg.norm(state.centres[a][i] - state.centres[b][i]),
                    np.linalg.norm(state.rest[a][i] - state.rest[b][i]),
                )
        self.assertGreater(
            np.linalg.norm(state.rest["RightLeg"][0] - state.rest["RightLeg"][1]), 0.005
        )
