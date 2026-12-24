import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from inspection.dynamics import Motion, stretch, rigid_error


class MotionTests(unittest.TestCase):
    def setUp(self):
        self.rest = np.array([[0, 0, 0], [11.0, 0, 0], [2.0, 7.0, 0], [12.0, 8.0, 0]])
        self.tri = np.array([[0, 1, 2], [1, 3, 2]])
        self.groups = np.array(["right", "left"])

    def test_eye_motion_is_relative_to_the_prescribed_pivot(self):
        p = self.rest
        c = np.array([0.5, 2.0, -1])
        R = np.array([[0, -1.0, 0.0], [1, 0.0, 0.0], [0, 0.0, 1.0]])
        q = (p - c) @ R.T + c
        self.assertAlmostEqual(rigid_error(p, q, c, R), 0.0)
        self.assertAlmostEqual(rigid_error(p, q + [0.3, 0.4, 0.0], c, R), 0.5)
        self.assertGreater(rigid_error(p, q, c + 1, R), 1.0)
        with self.assertRaises(ValueError):
            rigid_error(p, q, c, -R)

    def test_strain_is_not_velocity(self):
        a, b = self.rest, self.tri
        p = a[:, [2, 0, 1]] + [50.0, -7, 1]
        np.testing.assert_allclose(stretch(a, p, b), 1.0)
        s = stretch(a, a * [0.63, 1.3, 1.0], b)
        np.testing.assert_allclose(s, [[0.63, 1.3, 0.819]] * 2)
        with self.assertRaises(ValueError):
            stretch(a, a, np.array([[0, 0, 0]]))

    def test_acceleration_frame_and_cadence(self):
        m = Motion(self.rest, self.tri, self.groups, 24.0)
        p = self.rest.copy()
        q = m.add(0, p)
        self.assertNotIn("speed", q["left"])
        p += 1.0
        s = m.add(1, p)
        self.assertAlmostEqual(s["left"]["max_speed"], 24 * np.sqrt(3))
        p += 1.0
        p[0, 0] += 4.0
        u = m.add(2, p)
        self.assertAlmostEqual(u["right"]["max_acceleration"], 4 * 24**2)
        self.assertAlmostEqual(u["left"]["max_acceleration"], 0)
        self.assertEqual(u["right"]["fastest_vertex"], 0)
        with self.assertRaises(ValueError):
            m.add(4, p)
        with self.assertRaises(ValueError):
            m.add(3, p[:-1])
