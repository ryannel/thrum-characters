"""Known failures of a planted, rigid or hinged surface."""

import sys
import unittest
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from inspection.mechanics import anchor, rotation, Regions, floor_contact


class Hinge(unittest.TestCase):
    def setUp(self):
        self.p = np.array([[0, 1, 1], [2, 1, 1], [0, 2, 1], [2, 2, 1]], float)
        self.t = np.array([[0, 1, 2], [1, 3, 2]])
        self.j = {
            "LeftUpLeg": np.array([[0, 10, 0], [0, 0, 0]]),
            "LeftLeg": np.array([[0, 0, 0], [0, -10, 0]]),
        }
        self.s = np.array(["left_knee_back"] * 2)
        self.rot = {k: np.eye(3) for k in self.j}

    def recorder(self):
        return Regions(self.p, self.t, self.s, self.j, 24)

    def test_deflection_and_global_motion(self):
        tracker = self.recorder()
        x = Rotation.from_euler("x", 80, degrees=True).as_matrix()
        y = Rotation.from_euler("x", 40, degrees=True).as_matrix()
        g = Rotation.from_rotvec([-0.37, 0.44, -0.7]).as_matrix()
        d = np.array([45.0, 12.0, 31.0])
        q = self.p @ y.T @ g.T + d
        j = {k: b @ g.T + d for k, b in self.j.items()}
        out, state, offset = tracker.add(1, q, j, {"LeftUpLeg": g, "LeftLeg": g @ x})
        a = out["left_knee_back"]
        self.assertAlmostEqual(a["slide"], 0.0)
        self.assertGreater(a["travel"], 40.0)
        np.testing.assert_allclose(state, 1.0)
        np.testing.assert_allclose(offset, 0.0, atol=1.0e-10)

    def test_shortening_one_axis_and_unseen_stretch(self):
        # The total area is exactly maintained despite both faults.
        a, state, _ = self.recorder().add(1, self.p * [0.4, 2.5, 1.0], self.j, self.rot)
        b = a["left_knee_back"]
        self.assertEqual(b["compressed"], 1.0)
        self.assertEqual(b["stretched"], 1.0)
        self.assertAlmostEqual(b["area"], 1.0)
        self.assertAlmostEqual(b["short"], 0.4)
        self.assertAlmostEqual(b["long"], 2.5)

    def test_signed_normal_acceleration_and_gap(self):
        tracker = self.recorder()
        for i, z in enumerate([0.0, -1.0, -4.0]):
            d, _, _ = tracker.add(i, self.p + [0, 0, z], self.j, self.rot)
        row = d["left_knee_back"]
        self.assertAlmostEqual(row["normal"], -4.0)
        self.assertAlmostEqual(row["slide"], 0.0)
        self.assertAlmostEqual(row["acceleration"], 2 * 24 * 24)
        with self.assertRaises(ValueError):
            tracker.add(4, self.p, self.j, self.rot)

    def test_refuse_reflection_ambiguous_hinge_and_unknown_region(self):
        bad = dict(self.rot, LeftLeg=np.diag([-1.0, 1.0, 1.0]))
        with self.assertRaises(ValueError):
            self.recorder().add(1, self.p, self.j, bad)
        with self.assertRaises(ValueError):
            rotation(np.eye(3), np.diag([-1.0, 1.0, -1.0]))
        with self.assertRaises(ValueError):
            anchor("left_other")


class Sole(unittest.TestCase):
    def test_drifting_and_lifted(self):
        foot = np.array([[-1, 0.0, -3], [1, 0.0, -3], [0, 0.0, 3], [0, 5.0, 0]])
        p = np.vstack([foot + [3.0, 0, 0], foot - [3.0, 0, 0]])
        t = np.array([[0, 1, 2], [1, 0, 3], [0, 2, 3], [1, 3, 2]])
        t = np.vstack([t, t + 4])
        names = np.repeat(["left_foot", "right_foot"], 4)
        base = floor_contact(p, p, t, names)
        self.assertGreater(base["support"], 0.0)
        q = p.copy()
        q[:4] += [2.0, 9.0, 0.0]
        data = floor_contact(p, q, t, names)
        self.assertEqual(data["feet"]["left"]["contact"], 0)
        self.assertAlmostEqual(data["feet"]["left"]["slip"], 2.0)
        self.assertLess(data["support"], 0.0)
        self.assertAlmostEqual(data["feet"]["right"]["slip"], 0.0)
        self.assertIsNone(floor_contact(p, p + [0, 7, 0], t, names)["support"])
        with self.assertRaises(ValueError):
            floor_contact(p, q, t, np.repeat("left_foot", len(t)))


class Seeking(unittest.TestCase):
    def test_partial_content(self):
        sys.path.insert(
            0, str(Path(__file__).resolve().parents[1] / "proof/101-alignment")
        )
        try:
            from history import byte_range
        finally:
            sys.path.pop(0)
        self.assertEqual(byte_range("bytes=1-3", 5), (1, 3))
        self.assertEqual(byte_range("bytes=-12", 5), (0, 4))
        self.assertEqual(byte_range("bytes=-1", 5), (4, 4))
        self.assertEqual(byte_range("bytes=3-", 5), (3, 4))
        self.assertEqual(byte_range("bytes=3-9", 5), (3, 4))
        self.assertIsNone(byte_range(None, 5))
        for bad in [
            "bytes=2-1",
            "bytes=5-6",
            "bytes=0-1,4-4",
            "bytes=-0",
            "bytes=-",
            "bytes=x-y",
            "foo",
        ]:
            with self.assertRaises(ValueError):
                byte_range(bad, 5)
